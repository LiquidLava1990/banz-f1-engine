// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_serve: the DeepSeek V4.1 1214 runner's request loop, card free so CPU tests drive
// it with a fake stepper. Supports protocol v1 (FIFO, one request at a time, max_slots == 1)
// and protocol v2 (continuous batching with enqueue/cancel and chunked prefill via BatchLoop).
// Parsing and frames reuse banz_glm53_p3_helpers.hpp; sampling reuses banz_topk_sampler.hpp.
// The 1214's effort lives in its rendered prompt, so the runner ignores reasoning_effort.
#pragma once

#include "banz_dsv41_batch_sched.hpp"
#include "banz_dsv41_kv_host.hpp"
#include "banz_dsv41_vision.hpp"
#include "banz_dsv41_mtp.hpp"
#include "banz_glm53_p3_helpers.hpp"
#include "banz_topk_sampler.hpp"
#include "banz/spec_goodput.hpp"
#include "banz/suffix_draft.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace banz::dsv41::serve {

namespace p3  = banz_glm53_p3;
namespace mtp = banz::dsv41::mtp;

constexpr int32_t  kEosId        = 1;      // <|end of sentence|>, config.json eos_token_id
constexpr int32_t  kThinkOpen     = 128821; // <think>
constexpr int32_t  kThinkClose    = 128822; // </think>
constexpr uint32_t kMaxPositions  = 512u;   // default top-k bound when the indexer is off
constexpr uint32_t kSampleTopK    = 64u;    // the sampler's candidate set (banz_topk)
constexpr const char* kModelName  = "deepseek_v4.1_flash_1214";

using Clock = std::chrono::steady_clock;

// One step of every rank: on the cards (the runner's crew) or a fake (the CPU test).
class Stepper {
public:
    virtual ~Stepper() = default;
    // A new sequence: fresh KV, compressor tails and n-gram history on every rank.
    virtual bool reset(std::string& err) = 0;
    // Token `token` at position `p`; with `want` the gathered FP32 logits of the whole vocab into `logits`.
    virtual bool step(int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string& err) = 0;
    // Per-slot reset hook (defaults to reset() for single-slot Steppers).
    virtual bool reset_slot(uint32_t slot_id, std::string& err) {
        (void)slot_id;
        return reset(err);
    }
    // Per-slot step hook (defaults to step() for single-slot Steppers).
    virtual bool step_slot(uint32_t slot_id, int32_t p, int32_t token, bool want, std::vector<float>& logits,
                           std::string& err) {
        (void)slot_id;
        return step(p, token, want, logits, err);
    }
    // The least free HBM of any rank; every terminal frame reports it (the server's admission reads it).
    virtual uint64_t free_hbm_bytes() const = 0;
};

struct TopkRow {
    std::array<banz_topk::TopkCandidate, kSampleTopK> cands{};
    uint32_t                                         count = 0u;
    bool                                             valid = false;
};

inline std::vector<int32_t> best_ids(const std::vector<float>& logits, size_t k);

struct BatchRow {
    uint32_t slot_id       = 0u;
    int32_t  position      = 0;
    int32_t  token         = 0;
    bool     want_logits   = false;
    bool     want_greedy   = false;
    bool     want_topk     = false;
    bool     want_tap      = true;
    int32_t  rope_position = -1;  // < 0: equals `position`; >= 0: tree logical depth position P + depth
    uint32_t tree_meta     = 0u;  // 0: linear causal; non-zero: ((node_idx & 7u) << 8u) | tree_mask8
    const uint16_t* embed  = nullptr; // optional BF16 [hidden] vision token override
};

struct RollbackReq {
    uint32_t                 slot_id   = 0u;
    std::span<const int32_t> tail{};
    uint64_t                 committed = 0u;
};

// Multi-row step interface consumed by BatchLoop (protocol v2).
class BatchStepper {
public:
    virtual ~BatchStepper() = default;
    virtual bool reset_slot(uint32_t slot_id, std::string& err) = 0;
    virtual bool step_batch(const std::vector<BatchRow>& rows,
                            uint32_t padded_bucket,
                            bool zero_overhead_sync,
                            std::vector<std::vector<float>>& logits_out,
                            std::string& err) = 0;
    // Multi-row step that also returns pre-reduced greedy argmax tokens (`greedy_out[i]`, -1 if not requested
    // or non-finite) for rows with `want_greedy == true`, avoiding full-vocab gather on TP ranks.
    virtual bool step_batch_greedy(const std::vector<BatchRow>& rows,
                                   uint32_t padded_bucket,
                                   bool zero_overhead_sync,
                                   std::vector<std::vector<float>>& logits_out,
                                   std::vector<int32_t>& greedy_out,
                                   std::string& err) {
        std::vector<BatchRow> req = rows;
        for (BatchRow& r : req) {
            if (r.want_greedy) r.want_logits = true;
        }
        if (!step_batch(req, padded_bucket, zero_overhead_sync, logits_out, err)) return false;
        greedy_out.assign(rows.size(), -1);
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_greedy) continue;
            if (i < logits_out.size() && !logits_out[i].empty()) {
                const auto it = std::max_element(logits_out[i].begin(), logits_out[i].end());
                if (std::isfinite(*it)) greedy_out[i] = int32_t(it - logits_out[i].begin());
            }
            if (!rows[i].want_logits && i < logits_out.size()) logits_out[i].clear();
        }
        return true;
    }
    // Multi-row step that also returns pre-reduced top-64 BF16 candidates (`topk_out[i]`) for rows with
    // `want_topk == true`, avoiding full-vocab gather across TP ranks for T > 0 sampled decode & MTP verify.
    virtual bool step_batch_reduced(const std::vector<BatchRow>& rows,
                                    uint32_t padded_bucket,
                                    bool zero_overhead_sync,
                                    std::vector<std::vector<float>>& logits_out,
                                    std::vector<int32_t>& greedy_out,
                                    std::vector<TopkRow>& topk_out,
                                    std::string& err) {
        std::vector<BatchRow> req = rows;
        for (BatchRow& r : req) {
            if (r.want_topk) r.want_logits = true;
        }
        if (!step_batch_greedy(req, padded_bucket, zero_overhead_sync, logits_out, greedy_out, err)) return false;
        topk_out.assign(rows.size(), TopkRow{});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_topk) continue;
            if (i < logits_out.size() && !logits_out[i].empty()) {
                const std::vector<float>& row = logits_out[i];
                if (std::isfinite(*std::max_element(row.begin(), row.end()))) {
                    const std::vector<int32_t> top = best_ids(row, kSampleTopK);
                    topk_out[i].count = static_cast<uint32_t>(std::min<size_t>(top.size(), kSampleTopK));
                    for (uint32_t j = 0u; j < topk_out[i].count; ++j) {
                        topk_out[i].cands[j] = {banz_topk::f32_to_bf16_rne(row[size_t(top[j])]), top[j]};
                    }
                    topk_out[i].valid = (topk_out[i].count > 0u);
                }
            }
            if (!rows[i].want_logits && i < logits_out.size()) logits_out[i].clear();
        }
        return true;
    }
    virtual uint64_t free_hbm_bytes() const = 0;
    // The deepest speculative verify a slot takes back (session::max_verify_depth); 0: no verify (the default).
    virtual uint32_t max_verify_depth() const { return 0u; }
    // Chat slot `slot_id` back at `committed` positions after a verify, `tail` its last kept tokens (the n-gram look
    // back, FedTail); a stepper with no verify refuses it.
    virtual bool rollback_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed, std::string& err) {
        (void)slot_id;
        (void)tail;
        (void)committed;
        return (err = "this stepper takes no speculative verify", false);
    }
    // Batched multi-slot rollback (defaults to serial rollback_slot for fake/unit-test steppers).
    virtual bool rollback_slots_batch(std::span<const RollbackReq> reqs, std::string& err) {
        for (const RollbackReq& r : reqs) {
            if (!rollback_slot(r.slot_id, r.tail, r.committed, err)) return false;
        }
        return true;
    }
    // Compacts winning speculative tree branch KV rows from physical slots [root_pos + src_node] into
    // contiguous slots [root_pos + dst_slot]. Never called when Branch A wins (already contiguous: zero copy).
    virtual bool compact_tree_kv(uint32_t slot_id, int32_t root_pos,
                                 std::span<const mtp::KvCompactMove> moves, std::string& err) {
        (void)slot_id;
        (void)root_pos;
        (void)moves;
        (void)err;
        return true;
    }
    // Shared KV pages (BANZ_UNIFIED_KV_POOL=1); with a slice a slot nothing is ever short. kv_pages_short: the pages
    // missing before a chat of `tokens` fits on any slot. kv_reserve: the slot keeps its first `keep` tokens' pages and
    // holds `tokens`. kv_release: the slot's KV is dead.
    virtual uint32_t kv_pages_short(uint32_t tokens) const {
        (void)tokens;
        return 0u;
    }
    virtual bool kv_reserve(uint32_t slot_id, uint32_t keep, uint32_t tokens, std::string& err) {
        (void)slot_id;
        (void)keep;
        (void)tokens;
        (void)err;
        return true;
    }
    virtual void kv_release(uint32_t slot_id) { (void)slot_id; }
    // Host RAM tier of the pages (BANZ_DSV41_HOST_KV_GIB), nullptr without one. Its copies ride on every order;
    // kv_host_pump moves them on when no step runs. kv_page: the card page behind page `p` of a slot.
    virtual kvhost::Store* kv_host() { return nullptr; }
    virtual bool kv_host_pump(std::string& err) {
        (void)err;
        return true;
    }
    virtual uint32_t kv_page(uint32_t slot_id, uint32_t p) const {
        (void)slot_id;
        return p;
    }
    // Maximum safe truncation depth (ring - window) for bit-exact in-HBM prefix reuse; 0 disables reuse.
    virtual uint32_t max_prefix_truncate_room() const { return 0u; }
    // Resumes an idle slot at `committed` positions for in-HBM prefix reuse; restores n-gram state and
    // optionally clears DSpark MTP state when `clear_mtp` is true (truncation).
    virtual bool resume_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed,
                             bool clear_mtp, std::string& err) {
        (void)clear_mtp;
        return rollback_slot(slot_id, tail, committed, err);
    }
    // Optional cross-tick lookahead hint for the next prefill chunk's Engram prefetch.
    virtual void set_next_prefill_hint(std::span<const BatchRow> next_rows, uint32_t next_bucket) {
        (void)next_rows;
        (void)next_bucket;
    }
};

// ---- DSpark / MTP speculative decode (BANZ_DSV41_NEXTN, greedy requests only, opt in) ----

// The tokens a slot fed last, at most kTailTokens (the engram n-gram look back, max_ngram - 1), and how many it fed.
inline constexpr size_t kTailTokens = 7u;

struct FedTail {
    std::vector<int32_t> tokens;  // the latest last
    uint64_t             fed = 0u;

    void push(int32_t token) {
        tokens.push_back(token);
        if (tokens.size() > kTailTokens) tokens.erase(tokens.begin());
        ++fed;
    }
    void reset(const std::vector<int32_t>& prompt) {
        const size_t keep = std::min(prompt.size(), kTailTokens);
        tokens.assign(prompt.end() - std::ptrdiff_t(keep), prompt.end());
        fed = prompt.size();
    }
};

// A sampled token with its probability under the sampler (greedy: the softmax of the whole vocab).
struct Pick {
    int32_t token   = -1;
    double  prob    = 1.0;
    double  logprob = 0.0;
};

// The `k` best ids of `logits`, best first, the lower id on ties.
// Fast AVX2 threshold-filtered min-heap scan (0 vocab-sized allocs, 100% bit-exact tie-breaking).
inline std::vector<int32_t> best_ids(const std::vector<float>& logits, size_t k) {
    const size_t n = logits.size();
    k = std::min(k, n);
    if (k == 0u) return {};
    if (k * 8u >= n) {
        std::vector<int32_t> ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(k), ids.end(), [&](int32_t a, int32_t b) {
            return logits[size_t(a)] > logits[size_t(b)] || (logits[size_t(a)] == logits[size_t(b)] && a < b);
        });
        ids.resize(k);
        return ids;
    }
    struct Cand {
        float   val;
        int32_t id;
    };
    const auto worse = [](const Cand& a, const Cand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    std::vector<Cand> heap;
    heap.reserve(k);
    const float* data = logits.data();
    size_t i = 0u;
    for (; i < n && heap.size() < k; ++i) {
        const float x = data[i];
        if (x != x) continue; // skip NaN (loses to every non-NaN in partial_sort)
        heap.push_back(Cand{x, static_cast<int32_t>(i)});
    }
    if (heap.size() < k) {
        // Pathological all-NaN tail: fall back to exact partial_sort.
        std::vector<int32_t> ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(k), ids.end(), [&](int32_t a, int32_t b) {
            return logits[size_t(a)] > logits[size_t(b)] || (logits[size_t(a)] == logits[size_t(b)] && a < b);
        });
        ids.resize(k);
        return ids;
    }
    std::make_heap(heap.begin(), heap.end(), worse);
    float min_val = heap.front().val;
#if defined(__AVX2__)
    __m256 vmin = _mm256_set1_ps(min_val);
    for (; i + 8u <= n; i += 8u) {
        const __m256 v = _mm256_loadu_ps(data + i);
        // Ordered >= (GE_OQ) skips x < min_val and NaN (~99.9% of vocab).
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, vmin, _CMP_GE_OQ));
        while (mask != 0) {
            const int bit = __builtin_ctz(static_cast<unsigned>(mask));
            mask &= (mask - 1);
            const size_t idx = i + static_cast<size_t>(bit);
            const float x = data[idx];
            const int32_t id = static_cast<int32_t>(idx);
            const Cand& worst = heap.front();
            if (x > worst.val || (x == worst.val && id < worst.id)) {
                std::pop_heap(heap.begin(), heap.end(), worse);
                heap.back() = Cand{x, id};
                std::push_heap(heap.begin(), heap.end(), worse);
                min_val = heap.front().val;
                vmin = _mm256_set1_ps(min_val);
            }
        }
    }
#endif
    for (; i < n; ++i) {
        const float x = data[i];
        if (!(x >= min_val)) continue;
        const int32_t id = static_cast<int32_t>(i);
        const Cand& worst = heap.front();
        if (x > worst.val || (x == worst.val && id < worst.id)) {
            std::pop_heap(heap.begin(), heap.end(), worse);
            heap.back() = Cand{x, id};
            std::push_heap(heap.begin(), heap.end(), worse);
            min_val = heap.front().val;
        }
    }
    std::sort(heap.begin(), heap.end(), worse);
    std::vector<int32_t> ids(k);
    for (size_t j = 0u; j < k; ++j) ids[j] = heap[j].id;
    return ids;
}

// Batched multi-slot draft / commit descriptors (w74A batched MTP + w74B lossless sampled MTP + W23B tree/conf-gate).
struct DraftReq {
    uint32_t                slot            = 0u;
    int32_t                 p               = 0;
    int32_t                 anchor          = 0;
    uint32_t                depth           = 0u;
    banz::spec::SampleShape shape{};
    banz::spec::DrawKey     key{};
    uint64_t                base_pos        = 0u;
    uint64_t                chat_id         = 0u;
    uint32_t                suffix_depth    = 0u;
    bool                    allow_tree      = false;
    uint32_t                max_tree_drafts = 0u;
    uint32_t                max_depth       = 0u;  // room-bounded cap (up to block_size=5) for conf-gate promotion
    uint32_t                draft_cap       = 0u;  // verify-bucket headroom cap for MtpDraft rows (0 => use depth)
};

struct DraftOut {
    std::vector<int32_t>                tokens{};
    std::vector<banz::spec::SparseDist> q_rows{};
    std::vector<float>                  cum_probs{};
    mtp::DraftTree                      tree{};
};

struct CommitReq {
    uint32_t                         slot        = 0u;
    int32_t                          p           = 0;
    uint32_t                         kept        = 0u;
    bool                             from_suffix = false;
    std::vector<mtp::KvCompactMove>  kv_copies{};
};

// Where drafts come from: the on-card DSpark stages (Wave 13) or a test's fake.
class DraftSource {
public:
    virtual ~DraftSource() = default;
    // Up to `depth` drafts following `anchor`, the token chat slot `slot` feeds at position `p`.
    virtual bool draft(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth, std::vector<int32_t>& out,
                       std::string& err) = 0;
    // A verify kept `kept` fed rows of slot `slot` from position `p` (the anchor's): their hidden tap rows commit.
    virtual bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string& err) = 0;

    // Batched multi-slot draft (defaults to serial `draft()` for unit tests / fake drafters).
    virtual bool draft_batch(const std::vector<DraftReq>& reqs, std::vector<DraftOut>& outs, std::string& err) {
        outs.assign(reqs.size(), DraftOut{});
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (reqs[i].depth == 0u) continue;
            if (!draft(reqs[i].slot, reqs[i].p, reqs[i].anchor, reqs[i].depth, outs[i].tokens, err)) return false;
        }
        return true;
    }

    // Batched multi-slot commit (defaults to serial `commit()` for unit tests / fake drafters).
    virtual bool commit_batch(const std::vector<CommitReq>& reqs, std::string& err) {
        for (const CommitReq& r : reqs) {
            if (!commit(r.slot, r.p, r.kept, err)) return false;
        }
        return true;
    }
};

struct SpecStats {
    uint64_t drafted            = 0u;
    uint64_t accepted           = 0u;
    uint64_t verifies           = 0u;
    uint64_t suffix_hits        = 0u;
    uint64_t suffix_drafted     = 0u;
    uint64_t suffix_accepted    = 0u;
    uint64_t tree_verifies      = 0u;
    uint64_t tree_branch_b_wins = 0u;
    uint64_t conf_pruned_rows   = 0u;
    uint64_t conf_promoted_rows = 0u;
};

inline std::string format_mtp_stats(const SpecStats& s) {
    std::string out = "[STATS] mtp accepted=" + std::to_string(s.accepted) +
                      " drafted=" + std::to_string(s.drafted) +
                      " verifies=" + std::to_string(s.verifies);
    if (s.suffix_hits > 0u || s.suffix_drafted > 0u) {
        out += " suffix_hits=" + std::to_string(s.suffix_hits) +
               " suffix_accepted=" + std::to_string(s.suffix_accepted) +
               " suffix_drafted=" + std::to_string(s.suffix_drafted);
    }
    if (s.tree_verifies > 0u) {
        out += " tree_verifies=" + std::to_string(s.tree_verifies) +
               " tree_branch_b_wins=" + std::to_string(s.tree_branch_b_wins);
    }
    if (s.conf_pruned_rows > 0u || s.conf_promoted_rows > 0u) {
        out += " conf_pruned=" + std::to_string(s.conf_pruned_rows) +
               " conf_promoted=" + std::to_string(s.conf_promoted_rows);
    }
    return out;
}

inline bool env_flag_enabled(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0 ||
        std::strcmp(v, "OFF") == 0) {
        return false;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0 ||
        std::strcmp(v, "ON") == 0) {
        return true;
    }
    return default_val;
}

// One slot's verify in a step: its anchor at `position`, the drafts after it (rows first_row .. first_row + drafts)
// and, once verified, how many drafts the target kept.
struct SpecLane {
    uint32_t                            slot             = 0u;
    int32_t                             position         = 0;
    int32_t                             anchor           = 0;
    std::vector<int32_t>                drafts{};
    size_t                              first_row        = 0u;
    uint32_t                            accepted         = 0u;
    std::vector<banz::spec::SparseDist> q_rows{};
    std::vector<Pick>                   sampled_picks{};
    uint64_t                            chat_id          = 0u;
    bool                                from_suffix      = false;
    mtp::DraftTree                      tree{};
    std::vector<uint32_t>               win_nodes{};
    std::vector<int32_t>                accepted_tokens{};
    std::vector<mtp::KvCompactMove>     kv_copies{};
    int32_t                             tree_bonus_token = -1;
};

// Helper: SamplingParams -> banz::spec::SampleShape.
inline banz::spec::SampleShape to_sample_shape(const p3::SamplingParams& sp) noexcept {
    banz::spec::SampleShape s{};
    s.temperature = sp.temperature;
    s.top_k       = sp.top_k;
    s.top_p       = sp.top_p;
    return s;
}

inline banz::spec::DrawKey make_draw_key(uint64_t req_id, const p3::SamplingParams& sp) noexcept {
    banz::spec::DrawKey k{};
    k.seed = sp.seed;
    k.lane = static_cast<uint32_t>(req_id ^ (req_id >> 32u));
    return k;
}

// The greedy and lossless-sampled verify of DSpark + cross-chat suffix drafts over a BatchStepper.
class SpecDecoder {
public:
    static constexpr size_t   kSuffixTailCap      = 24u;
    static constexpr uint32_t kSuffixMinDrafts    = 4u;
    static constexpr double   kSuffixMinExpected  = 3.2;
    static constexpr uint32_t kSuffixMaxDraft     = 7u;
    static constexpr size_t   kMaxSeen4Grams      = 262144u;
    static constexpr uint32_t kGoodputProbeEvery  = 32u;

    SpecDecoder(BatchStepper& stepper, DraftSource& draft, mtp::MtpConfig cfg)
        : stepper_(stepper),
          draft_(draft),
          cfg_(cfg),
          suffix_enabled_(env_flag_enabled("BANZ_DSV41_SUFFIX_DRAFT", true)),
          suffix_per_chat_(env_flag_enabled("BANZ_DSV41_SUFFIX_PER_CHAT", false)),
          suffix_min_drafts_(parse_suffix_min_drafts_env()),
          suffix_min_expected_(parse_suffix_min_expected_env()),
          goodput_enabled_(env_flag_enabled("BANZ_DSV41_GOODPUT_K", false)),
          decode_buckets_(parse_decode_buckets_env()),
          goodput_(banz::spec::GoodputConfig{
              std::max<uint32_t>(cfg.block_size, 1u), sched::kMaxSlots, 0.2, kGoodputProbeEvery}) {
        const auto pts = banz::spec::parse_step_curve(std::getenv("BANZ_SPEC_STEP_CURVE"));
        has_custom_step_curve_ = !pts.empty();
        goodput_.seed_curve(pts);
    }

    bool             on() const noexcept { return cfg_.mode != mtp::MtpMode::Off; }
    uint32_t         block_size() const noexcept { return cfg_.block_size; }
    const mtp::MtpConfig& config() const noexcept { return cfg_; }
    bool             tree_enabled() const noexcept { return cfg_.tree_enabled; }
    void             set_tree_enabled(bool en) noexcept { cfg_.tree_enabled = en; }
    bool             conf_gate_enabled() const noexcept { return cfg_.conf_gate; }
    void             set_conf_gate_enabled(bool en) noexcept { cfg_.conf_gate = en; }
    const SpecStats& stats() const noexcept { return stats_; }
    bool             suffix_enabled() const noexcept { return suffix_enabled_; }
    void             set_suffix_enabled(bool en) noexcept { suffix_enabled_ = en; }
    bool             goodput_enabled() const noexcept { return goodput_enabled_; }
    void             set_goodput_enabled(bool en) noexcept { goodput_enabled_ = en; }
    banz::spec::GoodputController&       goodput() noexcept { return goodput_; }
    const banz::spec::GoodputController& goodput() const noexcept { return goodput_; }

    uint32_t decode_bucket_for(uint32_t rows) const noexcept {
        for (const uint32_t b : decode_buckets_) {
            if (b >= rows) return b;
        }
        return rows;
    }

    // Feeds committed prompt or reply tokens of `chat_id` into the suffix trie, 4-gram continuation
    // index (filters out 2/3-gram false positives on prose), and bounded tail.
    void observe_chat(uint64_t chat_id, std::span<const int32_t> tokens) {
        if (!suffix_enabled_ || tokens.empty()) return;
        if (suffix_per_chat_) {
            chat_suffix_drafters_[chat_id].observe(chat_id, tokens);
        } else {
            suffix_drafter_.observe(chat_id, tokens);
        }
        std::vector<int32_t>&         tail  = chat_tails_[chat_id];
        std::unordered_set<uint64_t>& grams = suffix_per_chat_ ? chat_4grams_[chat_id] : seen_4grams_;
        std::array<int32_t, 4>        win{};
        size_t                        wlen = std::min<size_t>(tail.size(), 4u);
        for (size_t i = 0u; i < wlen; ++i) win[i] = tail[tail.size() - wlen + i];
        for (const int32_t tok : tokens) {
            if (wlen == 4u) {
                if (grams.size() >= kMaxSeen4Grams) grams.clear();
                grams.insert(hash4(win[0], win[1], win[2], win[3]));
                win[0] = win[1];
                win[1] = win[2];
                win[2] = win[3];
                win[3] = tok;
            } else {
                win[wlen++] = tok;
            }
        }
        if (tokens.size() >= kSuffixTailCap) {
            const size_t skip = tokens.size() - kSuffixTailCap;
            tail.assign(tokens.begin() + std::ptrdiff_t(skip), tokens.end());
        } else {
            tail.insert(tail.end(), tokens.begin(), tokens.end());
            if (tail.size() > kSuffixTailCap) {
                tail.erase(tail.begin(), tail.begin() + std::ptrdiff_t(tail.size() - kSuffixTailCap));
            }
        }
    }

    void observe_token(uint64_t chat_id, int32_t token) {
        if (!suffix_enabled_ || token < 0) return;
        const int32_t one[1] = {token};
        observe_chat(chat_id, one);
    }

    // Fast path for warm prefix-reuse hits: when using the shared cross-chat suffix trie
    // (`!suffix_per_chat_`), the cached prefix was already indexed on cold prefill, so only the
    // trailing `kSuffixTailCap` tokens need seeding to restore open suffix paths and boundary 4-grams.
    void observe_warm_prefix(uint64_t chat_id, std::span<const int32_t> tokens) {
        if (!suffix_enabled_ || tokens.empty()) return;
        const size_t cap = suffix_per_chat_ ? 256u : kSuffixTailCap;
        if (tokens.size() <= cap) {
            observe_chat(chat_id, tokens);
            return;
        }
        const size_t skip = tokens.size() - cap;
        observe_chat(chat_id, tokens.subspan(skip));
    }

    // Releases open suffix paths, tail cache, suffix gate, and acceptance tracker for a finished or cancelled chat.
    void forget_chat(uint64_t chat_id) {
        if (suffix_per_chat_) {
            chat_suffix_drafters_.erase(chat_id);
            chat_4grams_.erase(chat_id);
        } else {
            suffix_drafter_.forget(chat_id);
        }
        chat_tails_.erase(chat_id);
        suffix_gates_.erase(chat_id);
        trackers_.erase(chat_id);
        conf_priors_.erase(chat_id);
    }

    double slot_accept_rate(uint64_t chat_id, uint32_t slot = 0u) const noexcept {
        const auto it = trackers_.find(tracker_key(chat_id, slot));
        return it != trackers_.end() ? it->second.accept() : 0.5;
    }

    double slot_conf_prior(uint64_t chat_id, uint32_t slot = 0u) const noexcept {
        const uint64_t key = tracker_key(chat_id, slot);
        const auto     cit = conf_priors_.find(key);
        const double   acc = slot_accept_rate(chat_id, slot);
        if (cit == conf_priors_.end()) return acc;
        // A low-confidence slot pruned to k=1 can still have high 1-token accept rate; taking min with the
        // observed step-2 cumulative draft probability keeps low-confidence slots from hogging MtpDraft rows.
        return std::min(acc, cit->second);
    }

    void observe_step_time(uint32_t decode_lanes, uint32_t extra_verify_rows, double step_ms) noexcept {
        if (decode_lanes == 0u || !(step_ms > 0.0)) return;
        goodput_.observe_rows(decode_lanes, extra_verify_rows, step_ms);
    }

    // Chooses per-lane verify depths via GoodputController when BANZ_DSV41_GOODPUT_K=1, clamped to `caps` and
    // aligned to already-paid decode buckets (so step-function MtpDraft + bucket costs never throw away free
    // verify slots inside the same bucket on B=1 prose/code or multi-slot batches).
    std::vector<uint32_t> plan_depths(const std::vector<uint64_t>& chat_ids,
                                      const std::vector<uint32_t>& slots,
                                      const std::vector<uint32_t>& caps) noexcept {
        if (!goodput_enabled_ || caps.empty()) return caps;
        const size_t        n = caps.size();
        std::vector<double> accepts(n, 0.5);
        for (size_t i = 0u; i < n; ++i) {
            const uint64_t cid = i < chat_ids.size() ? chat_ids[i] : 0u;
            const uint32_t sid = i < slots.size() ? slots[i] : static_cast<uint32_t>(i);
            accepts[i]         = slot_accept_rate(cid, sid);
        }
        ++goodput_calls_;
        const bool            is_probe = (goodput_calls_ % kGoodputProbeEvery) == 0u;
        std::vector<uint32_t> ks       = goodput_.next_lane_ks(accepts);
        if (ks.size() != n) return caps;
        for (size_t i = 0u; i < n; ++i) {
            if (ks[i] > caps[i]) ks[i] = caps[i];
        }
        if (is_probe) return ks;
        if (n == 1u) {
            if (ks[0] > 0u && ks[0] < caps[0] &&
                decode_bucket_for(1u + caps[0]) == decode_bucket_for(1u + ks[0])) {
                ks[0] = caps[0];
            } else if (ks[0] == 0u && caps[0] > 0u && !has_custom_step_curve_) {
                const auto& ln = goodput_.line(1u);
                if (ln.known()) {
                    const double r0 = 1.0 / ln.predict(0.0);
                    const double rk = banz::spec::expected_tokens(accepts[0], caps[0]) /
                                      ln.predict(double(caps[0]));
                    if (rk > r0 * (1.0 + 1e-9)) ks[0] = caps[0];
                }
            }
            return ks;
        }
        uint32_t used_rows = static_cast<uint32_t>(n);
        for (const uint32_t k : ks) used_rows += k;
        const uint32_t target_bucket = decode_bucket_for(used_rows);
        if (target_bucket > used_rows) {
            std::vector<uint32_t> active_caps(n, 0u);
            for (size_t i = 0u; i < n; ++i) {
                if (ks[i] > 0u) active_caps[i] = caps[i];
            }
            while (used_rows < target_bucket) {
                const size_t pick = banz::spec::likeliest_lane(ks, accepts, active_caps);
                if (pick >= n) break;
                ++ks[pick];
                ++used_rows;
            }
        }
        return ks;
    }

    // Drafts for a request (greedy or lossless sampled when penalties are off) among `active` decoding slots.
    uint32_t depth(uint32_t active, uint32_t room, const p3::SamplingParams& sp) const {
        if (!on() || sp.has_penalties()) return 0u;
        static const uint32_t max_slots = []() -> uint32_t {
            const char* v = std::getenv("BANZ_DSV41_MTP_MAX_SLOTS");
            if (v == nullptr || v[0] == '\0') return 0u;
            char* end = nullptr;
            const unsigned long n = std::strtoul(v, &end, 10);
            return (end != v && *end == '\0') ? static_cast<uint32_t>(n) : 0u;
        }();
        if (max_slots > 0u && active > max_slots) return 0u;
        return std::min({mtp::choose_draft_depth(cfg_, active), stepper_.max_verify_depth(), room});
    }

    // `lane`'s drafts (at most `depth`) and its rows appended to `rows`: the anchor, then every draft, all wanting
    // logits at consecutive positions. Checks cross-chat SuffixDrafter before invoking neural MTP.
    bool propose(SpecLane& lane, uint32_t depth, std::vector<BatchRow>& rows, std::string& err) {
        lane.drafts.clear();
        lane.q_rows.clear();
        lane.sampled_picks.clear();
        lane.from_suffix = false;
        if (depth > 0u) {
            if (try_suffix_draft(lane.chat_id, lane.anchor, depth, nullptr, 0u, lane.drafts, lane.q_rows)) {
                lane.from_suffix = true;
                stats_.suffix_hits += 1u;
            } else if (!draft_.draft(lane.slot, lane.position, lane.anchor, depth, lane.drafts, err)) {
                return false;
            }
        }
        if (lane.drafts.size() > depth) lane.drafts.resize(depth);
        lane.first_row = rows.size();
        rows.push_back(BatchRow{lane.slot, lane.position, lane.anchor, true});
        for (size_t i = 0; i < lane.drafts.size(); ++i) {
            rows.push_back(BatchRow{lane.slot, lane.position + int32_t(i + 1u), lane.drafts[i], true});
        }
        return true;
    }

    // Batched multi-slot propose: checks SuffixDrafter per lane first, runs neural DraftSource::draft_batch
    // only for lanes without a high-confidence suffix hit, applies confidence-gated budget redistribution
    // when BANZ_DSV41_MTP_CONF_GATE=1 on multi-slot batches (B >= 4), and emits tree verify rows when
    // BANZ_DSV41_MTP_TREE=1 produces a branched single-user tree.
    bool propose_batch(std::vector<SpecLane>& lanes, const std::vector<size_t>& draft_indices,
                       const std::vector<DraftReq>& reqs, std::vector<BatchRow>& rows, std::string& err,
                       uint32_t target_bucket = 0u) {
        std::vector<DraftOut> outs(reqs.size());
        std::vector<uint8_t>  from_suffix(reqs.size(), 0u);
        std::vector<size_t>   neural_req_pos;
        std::vector<DraftReq> neural_reqs;
        neural_req_pos.reserve(reqs.size());
        neural_reqs.reserve(reqs.size());
        for (size_t i = 0u; i < reqs.size(); ++i) {
            const DraftReq&            r       = reqs[i];
            const banz::spec::DrawKey* key_ptr = r.shape.greedy() ? nullptr : &r.key;
            const uint32_t             scap    = (r.suffix_depth > r.depth) ? r.suffix_depth : r.depth;
            if (r.depth > 0u &&
                try_suffix_draft(r.chat_id, r.anchor, scap, key_ptr, r.base_pos, outs[i].tokens, outs[i].q_rows)) {
                from_suffix[i] = 1u;
                stats_.suffix_hits += 1u;
            } else {
                neural_req_pos.push_back(i);
                neural_reqs.push_back(r);
            }
        }
        if (!neural_reqs.empty()) {
            std::vector<DraftOut> neural_outs;
            if (!draft_.draft_batch(neural_reqs, neural_outs, err)) return false;
            if (neural_outs.size() != neural_reqs.size()) {
                return (err = "draft_batch returned mismatched output count", false);
            }
            for (size_t k = 0u; k < neural_reqs.size(); ++k) {
                outs[neural_req_pos[k]] = std::move(neural_outs[k]);
            }
        }
        // Update per-slot confidence priors from observed cumulative probabilities.
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (outs[i].cum_probs.empty()) continue;
            const uint64_t tk = tracker_key(reqs[i].chat_id, reqs[i].slot);
            const size_t   mi = std::min<size_t>(outs[i].cum_probs.size() - 1u, 1u);
            const double   cp = std::clamp(static_cast<double>(outs[i].cum_probs[mi]), 0.0, 1.0);
            auto           it = conf_priors_.find(tk);
            conf_priors_[tk]  = (it == conf_priors_.end()) ? cp : (0.65 * it->second + 0.35 * cp);
        }
        // Confidence-gated adaptive budget redistribution for multi-slot batches (B >= 4).
        std::vector<uint32_t> gated_caps;
        if (cfg_.conf_gate && reqs.size() >= 4u) {
            uint32_t eff_bucket = target_bucket;
            if (eff_bucket == 0u) {
                uint32_t base_rows = static_cast<uint32_t>(lanes.size());
                for (const DraftReq& r : reqs) base_rows += r.depth;
                eff_bucket = decode_bucket_for(base_rows);
            }
            const uint32_t non_draft_lanes =
                lanes.size() > reqs.size() ? static_cast<uint32_t>(lanes.size() - reqs.size()) : 0u;
            const uint32_t draft_bucket = eff_bucket > non_draft_lanes ? (eff_bucket - non_draft_lanes) : 0u;
            std::vector<mtp::SlotConfBudgetInput> binputs(reqs.size());
            for (size_t i = 0u; i < reqs.size(); ++i) {
                const uint32_t cap_hi = (reqs[i].max_depth > 0u) ? reqs[i].max_depth : reqs[i].depth;
                const uint32_t walked = static_cast<uint32_t>(outs[i].tokens.size());
                binputs[i].base_depth = std::min(reqs[i].depth, walked);
                binputs[i].max_depth  = std::min(cap_hi, walked);
                binputs[i].cum_probs  = outs[i].cum_probs;
            }
            gated_caps = mtp::redistribute_conf_gated_depths(binputs, draft_bucket, cfg_.conf_min_p, cfg_.conf_high_p);
            for (size_t i = 0u; i < reqs.size(); ++i) {
                if (gated_caps[i] < binputs[i].base_depth) {
                    stats_.conf_pruned_rows += (binputs[i].base_depth - gated_caps[i]);
                } else if (gated_caps[i] > binputs[i].base_depth) {
                    stats_.conf_promoted_rows += (gated_caps[i] - binputs[i].base_depth);
                }
            }
        }
        std::vector<int32_t> lane_to_req(lanes.size(), -1);
        for (size_t i = 0u; i < draft_indices.size(); ++i) {
            lane_to_req[draft_indices[i]] = static_cast<int32_t>(i);
        }
        for (size_t li = 0u; li < lanes.size(); ++li) {
            SpecLane& lane = lanes[li];
            lane.drafts.clear();
            lane.q_rows.clear();
            lane.sampled_picks.clear();
            lane.tree = mtp::DraftTree{};
            lane.win_nodes.clear();
            lane.accepted_tokens.clear();
            lane.kv_copies.clear();
            lane.tree_bonus_token = -1;
            lane.from_suffix      = false;
            const int32_t ri      = lane_to_req[li];
            if (ri >= 0) {
                const size_t   ridx      = static_cast<size_t>(ri);
                DraftOut&      o         = outs[ridx];
                const bool     sfx       = (from_suffix[ridx] != 0u);
                const bool     is_greedy = reqs[ridx].shape.greedy();
                lane.from_suffix         = sfx;
                lane.first_row           = rows.size();
                if (!sfx && o.tree.branched()) {
                    lane.tree = std::move(o.tree);
                    const uint32_t nn = lane.tree.num_nodes();
                    lane.drafts.reserve(nn > 0u ? nn - 1u : 0u);
                    for (uint32_t j = 1u; j < nn; ++j) lane.drafts.push_back(lane.tree.nodes[j].token);
                    for (uint32_t j = 0u; j < nn; ++j) {
                        const mtp::TreeNode& nd = lane.tree.nodes[j];
                        const uint32_t       tm = j < lane.tree.meta_words.size()
                                                      ? lane.tree.meta_words[j]
                                                      : mtp::pack_tree_meta(j, nd.tree_mask);
                        rows.push_back(BatchRow{lane.slot, lane.position + int32_t(j), nd.token, false, is_greedy,
                                                !is_greedy, true, lane.position + int32_t(nd.depth), tm});
                    }
                    continue;
                }
                uint32_t cap = (sfx && reqs[ridx].suffix_depth > reqs[ridx].depth) ? reqs[ridx].suffix_depth
                                                                                   : reqs[ridx].depth;
                if (!gated_caps.empty() && ridx < gated_caps.size()) cap = gated_caps[ridx];
                if (o.tokens.size() > cap) {
                    o.tokens.resize(cap);
                    if (o.q_rows.size() > cap) o.q_rows.resize(cap);
                }
                lane.drafts = std::move(o.tokens);
                lane.q_rows = std::move(o.q_rows);
                rows.push_back(BatchRow{lane.slot, lane.position, lane.anchor, false, is_greedy, !is_greedy});
                for (size_t j = 0u; j < lane.drafts.size(); ++j) {
                    rows.push_back(BatchRow{lane.slot, lane.position + int32_t(j + 1u), lane.drafts[j],
                                            false, is_greedy, !is_greedy});
                }
            }
        }
        return true;
    }

    // The drafts the target keeps (lane.accepted) from the lane's rows of `logits` (a whole vocab a row).
    bool accept(SpecLane& lane, const std::vector<std::vector<float>>& logits, std::string& err) {
        const size_t rows = lane.drafts.size() + 1u;
        if (lane.first_row + rows > logits.size() || logits[lane.first_row].empty()) {
            return (err = "verify of slot " + std::to_string(lane.slot) + ": rows past the step's logits", false);
        }
        const size_t vocab = logits[lane.first_row].size();
        for (size_t i = 0; i < rows; ++i) {
            if (logits[lane.first_row + i].size() != vocab) return (err = "verify rows of unequal vocab", false);
        }
        if (lane.tree.branched()) {
            const mtp::TreeVerifyResult tv =
                mtp::verify_draft_tree_greedy_rows(lane.tree, logits, lane.first_row, uint32_t(vocab));
            if (tv.bonus_token < 0) {
                return (err = "tree verify of slot " + std::to_string(lane.slot) + ": non-finite logits", false);
            }
            apply_tree_verify_result(lane, tv);
            return true;
        }
        const mtp::VerifyResult v = mtp::verify_draft_greedy_rows(lane.drafts, logits, lane.first_row, uint32_t(vocab));
        if (v.bonus_token < 0) return (err = "verify of slot " + std::to_string(lane.slot) + ": non-finite logits", false);
        lane.accepted = v.num_accepted;
        record_accept(lane, v.num_accepted);
        return true;
    }

    // Zero-gather greedy verify using per-rank pre-reduced argmax token IDs.
    bool accept_greedy(SpecLane& lane, const std::vector<int32_t>& greedy_tokens, std::string& err) {
        const size_t rows = lane.drafts.size() + 1u;
        if (lane.first_row + rows > greedy_tokens.size()) {
            return (err = "verify of slot " + std::to_string(lane.slot) + ": rows past the step's greedy tokens", false);
        }
        if (lane.tree.branched()) {
            const std::span<const int32_t> slice(greedy_tokens.data() + lane.first_row, rows);
            const mtp::TreeVerifyResult    tv = mtp::verify_draft_tree_greedy_tokens(lane.tree, slice);
            if (tv.bonus_token < 0) {
                return (err = "tree verify of slot " + std::to_string(lane.slot) + ": non-finite logits", false);
            }
            apply_tree_verify_result(lane, tv);
            return true;
        }
        uint32_t accepted = 0u;
        while (accepted < lane.drafts.size()) {
            const int32_t tok = greedy_tokens[lane.first_row + accepted];
            if (tok < 0) return (err = "verify of slot " + std::to_string(lane.slot) + ": non-finite logits", false);
            if (tok != lane.drafts[accepted]) break;
            ++accepted;
        }
        if (greedy_tokens[lane.first_row + accepted] < 0) {
            return (err = "verify of slot " + std::to_string(lane.slot) + ": non-finite logits", false);
        }
        lane.accepted = accepted;
        record_accept(lane, accepted);
        return true;
    }

    // Lossless rejection-sampled verify for temperature > 0 matching sample()'s exact top-64 BF16 distribution.
    bool accept_sampled(SpecLane& lane, const std::vector<std::vector<float>>& logits,
                        const p3::SamplingParams& sp, const banz::spec::DrawKey& key, uint64_t base_pos,
                        std::string& err) {
        const size_t rows = lane.drafts.size() + 1u;
        if (lane.first_row + rows > logits.size() || logits[lane.first_row].empty()) {
            return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": rows past the step's logits",
                    false);
        }
        banz_topk::TopkSamplingParams tp{};
        tp.temperature = sp.temperature;
        tp.top_k       = sp.top_k;
        tp.top_p       = sp.top_p;
        tp.min_p       = sp.min_p;
        tp.seed        = sp.seed;

        std::vector<banz::spec::SparseDist> p_rows(rows);
        std::array<banz_topk::TopkCandidate, kSampleTopK> cands{};
        std::array<int32_t, kSampleTopK> dist_ids{};
        std::array<double, kSampleTopK>  dist_probs{};
        for (size_t r = 0u; r < rows; ++r) {
            const std::vector<float>& row = logits[lane.first_row + r];
            if (row.empty() || !std::isfinite(*std::max_element(row.begin(), row.end()))) {
                return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": non-finite logits", false);
            }
            const std::vector<int32_t> top = best_ids(row, kSampleTopK);
            for (size_t j = 0u; j < top.size(); ++j) {
                cands[j] = {banz_topk::f32_to_bf16_rne(row[size_t(top[j])]), top[j]};
            }
            const uint32_t n = banz_topk::topk64_distribution(cands.data(), uint32_t(top.size()), tp,
                                                              dist_ids.data(), dist_probs.data());
            if (n == 0u) {
                return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": empty target distribution",
                        false);
            }
            p_rows[r].ids.assign(dist_ids.begin(), dist_ids.begin() + std::ptrdiff_t(n));
            p_rows[r].probs.assign(dist_probs.begin(), dist_probs.begin() + std::ptrdiff_t(n));
        }
        auto make_pick = [](int32_t tok, const banz::spec::SparseDist& p) noexcept {
            const double pr = p.prob_of(tok);
            const double lp = pr > 0.0 ? std::log(pr) : -std::numeric_limits<double>::infinity();
            return Pick{tok, pr, lp};
        };
        if (lane.tree.branched()) {
            const mtp::TreeVerifyResult tv = mtp::verify_draft_tree_sampled(lane.tree, p_rows, key, base_pos);
            if (tv.bonus_token < 0) {
                return (err = "sampled tree verify of slot " + std::to_string(lane.slot) + ": failed", false);
            }
            lane.sampled_picks.clear();
            lane.sampled_picks.reserve(size_t(tv.num_accepted) + 1u);
            for (uint32_t i = 0u; i < tv.num_accepted; ++i) {
                lane.sampled_picks.push_back(make_pick(tv.accepted_tokens[i], p_rows[tv.win_nodes[i]]));
            }
            lane.sampled_picks.push_back(make_pick(tv.bonus_token, p_rows[tv.win_nodes[tv.num_accepted]]));
            apply_tree_verify_result(lane, tv);
            return true;
        }
        const std::span<const banz::spec::SparseDist> q_span =
            (lane.q_rows.size() == lane.drafts.size()) ? std::span<const banz::spec::SparseDist>(lane.q_rows)
                                                       : std::span<const banz::spec::SparseDist>{};
        const banz::spec::ChainResult res = banz::spec::verify_chain(p_rows, q_span, lane.drafts, key, base_pos);
        if (res.next < 0) {
            return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": verify_chain failed", false);
        }
        lane.accepted = res.kept;
        lane.sampled_picks.clear();
        lane.sampled_picks.reserve(size_t(res.kept) + 1u);
        for (uint32_t i = 0u; i < res.kept; ++i) {
            lane.sampled_picks.push_back(make_pick(lane.drafts[i], p_rows[i]));
        }
        lane.sampled_picks.push_back(make_pick(res.next, p_rows[res.kept]));
        record_accept(lane, res.kept);
        return true;
    }

    // Zero-gather lossless rejection-sampled verify using per-rank pre-reduced top-64 BF16 candidates.
    bool accept_sampled_topk(SpecLane& lane, const std::vector<TopkRow>& topk_rows,
                             const p3::SamplingParams& sp, const banz::spec::DrawKey& key, uint64_t base_pos,
                             std::string& err) {
        const size_t rows = lane.drafts.size() + 1u;
        if (lane.first_row + rows > topk_rows.size()) {
            return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": rows past the step's topk rows",
                    false);
        }
        banz_topk::TopkSamplingParams tp{};
        tp.temperature = sp.temperature;
        tp.top_k       = sp.top_k;
        tp.top_p       = sp.top_p;
        tp.min_p       = sp.min_p;
        tp.seed        = sp.seed;

        std::vector<banz::spec::SparseDist> p_rows(rows);
        std::array<int32_t, kSampleTopK> dist_ids{};
        std::array<double, kSampleTopK>  dist_probs{};
        for (size_t r = 0u; r < rows; ++r) {
            const TopkRow& tr = topk_rows[lane.first_row + r];
            if (!tr.valid || tr.count == 0u) {
                return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": non-finite logits", false);
            }
            const uint32_t n = banz_topk::topk64_distribution(tr.cands.data(), tr.count, tp,
                                                              dist_ids.data(), dist_probs.data());
            if (n == 0u) {
                return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": empty target distribution",
                        false);
            }
            p_rows[r].ids.assign(dist_ids.begin(), dist_ids.begin() + std::ptrdiff_t(n));
            p_rows[r].probs.assign(dist_probs.begin(), dist_probs.begin() + std::ptrdiff_t(n));
        }
        auto make_pick = [](int32_t tok, const banz::spec::SparseDist& p) noexcept {
            const double pr = p.prob_of(tok);
            const double lp = pr > 0.0 ? std::log(pr) : -std::numeric_limits<double>::infinity();
            return Pick{tok, pr, lp};
        };
        if (lane.tree.branched()) {
            const mtp::TreeVerifyResult tv = mtp::verify_draft_tree_sampled(lane.tree, p_rows, key, base_pos);
            if (tv.bonus_token < 0) {
                return (err = "sampled tree verify of slot " + std::to_string(lane.slot) + ": failed", false);
            }
            lane.sampled_picks.clear();
            lane.sampled_picks.reserve(size_t(tv.num_accepted) + 1u);
            for (uint32_t i = 0u; i < tv.num_accepted; ++i) {
                lane.sampled_picks.push_back(make_pick(tv.accepted_tokens[i], p_rows[tv.win_nodes[i]]));
            }
            lane.sampled_picks.push_back(make_pick(tv.bonus_token, p_rows[tv.win_nodes[tv.num_accepted]]));
            apply_tree_verify_result(lane, tv);
            return true;
        }
        const std::span<const banz::spec::SparseDist> q_span =
            (lane.q_rows.size() == lane.drafts.size()) ? std::span<const banz::spec::SparseDist>(lane.q_rows)
                                                       : std::span<const banz::spec::SparseDist>{};
        const banz::spec::ChainResult res = banz::spec::verify_chain(p_rows, q_span, lane.drafts, key, base_pos);
        if (res.next < 0) {
            return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": verify_chain failed", false);
        }
        lane.accepted = res.kept;
        lane.sampled_picks.clear();
        lane.sampled_picks.reserve(size_t(res.kept) + 1u);
        for (uint32_t i = 0u; i < res.kept; ++i) {
            lane.sampled_picks.push_back(make_pick(lane.drafts[i], p_rows[i]));
        }
        lane.sampled_picks.push_back(make_pick(res.next, p_rows[res.kept]));
        record_accept(lane, res.kept);
        return true;
    }

    // After the lane's tokens were emitted and `tail` holds its kept fed tokens: compacts non-contiguous winning
    // tree KV rows (zero copy when Branch A wins), takes back rejected rows, then commits kept rows to the drafter.
    bool settle(const SpecLane& lane, const FedTail& tail, std::string& err) {
        if (!lane.kv_copies.empty() && !stepper_.compact_tree_kv(lane.slot, lane.position, lane.kv_copies, err)) {
            return false;
        }
        const bool rejected = lane.accepted < lane.drafts.size();
        if (rejected && !stepper_.rollback_slot(lane.slot, tail.tokens, tail.fed, err)) return false;
        if (!lane.kv_copies.empty()) {
            const std::vector<CommitReq> creqs = {
                CommitReq{lane.slot, lane.position, lane.accepted + 1u, lane.from_suffix, lane.kv_copies}};
            return draft_.commit_batch(creqs, err);
        }
        return draft_.commit(lane.slot, lane.position, lane.accepted + 1u, err);
    }

    // Batched multi-slot settle: compacts any Branch-B tree KV rows, rolls back rejected slots in ONE
    // rollback_slots_batch call, and runs ONE commit_batch.
    bool settle_batch(const std::vector<std::pair<const SpecLane*, const FedTail*>>& settled, std::string& err) {
        if (settled.empty()) return true;
        std::vector<RollbackReq> rreqs;
        std::vector<CommitReq>   creqs;
        rreqs.reserve(settled.size());
        creqs.reserve(settled.size());
        for (const auto& [lane, tail] : settled) {
            if (!lane->kv_copies.empty() &&
                !stepper_.compact_tree_kv(lane->slot, lane->position, lane->kv_copies, err)) {
                return false;
            }
            const bool rejected = lane->accepted < lane->drafts.size();
            if (rejected) {
                rreqs.push_back(RollbackReq{lane->slot, tail->tokens, tail->fed});
            }
            creqs.push_back(
                CommitReq{lane->slot, lane->position, lane->accepted + 1u, lane->from_suffix, lane->kv_copies});
        }
        if (!rreqs.empty() && !stepper_.rollback_slots_batch(rreqs, err)) return false;
        return draft_.commit_batch(creqs, err);
    }

    // One slot's verify step (protocol v1): propose, step_batch, accept, `tail` advanced over the kept tokens, settle.
    // `logits` gets every row's logits.
    bool verify(SpecLane& lane, uint32_t depth, FedTail& tail, std::vector<std::vector<float>>& logits,
                std::string& err) {
        std::vector<BatchRow> rows;
        const uint32_t cfg_tree_d = cfg_.tree_max_rows > 1u ? (cfg_.tree_max_rows - 1u) : 0u;
        if (cfg_.tree_enabled && cfg_tree_d >= 2u && depth >= 2u && stepper_.max_verify_depth() >= 2u) {
            std::vector<SpecLane> lanes{lane};
            DraftReq              dr{};
            dr.slot            = lane.slot;
            dr.p               = lane.position;
            dr.anchor          = lane.anchor;
            dr.depth           = depth;
            dr.chat_id         = lane.chat_id;
            dr.allow_tree      = true;
            dr.max_tree_drafts = std::min<uint32_t>({cfg_tree_d, mtp::kMaxTreeDrafts, stepper_.max_verify_depth()});
            dr.max_depth       = depth;
            dr.draft_cap       = depth;
            if (!propose_batch(lanes, {0u}, {dr}, rows, err)) return false;
            lane = std::move(lanes[0]);
            for (BatchRow& r : rows) {
                r.want_logits = true;
                r.want_greedy = false;
                r.want_topk   = false;
            }
            const uint32_t bkt = lane.tree.branched() ? decode_bucket_for(uint32_t(rows.size())) : 0u;
            if (!stepper_.step_batch(rows, bkt, false, logits, err) || !accept(lane, logits, err)) return false;
        } else {
            if (!propose(lane, depth, rows, err) || !stepper_.step_batch(rows, 0u, false, logits, err) ||
                !accept(lane, logits, err)) {
                return false;
            }
        }
        tail.push(lane.anchor);
        for (uint32_t i = 0; i < lane.accepted; ++i) {
            tail.push(lane.tree.branched() ? lane.accepted_tokens[i] : lane.drafts[i]);
        }
        return settle(lane, tail, err);
    }

    // One slot's sampled verify step (protocol v1, temperature > 0).
    bool verify_sampled(SpecLane& lane, uint32_t depth, const p3::SamplingParams& sp,
                        const banz::spec::DrawKey& key, uint64_t base_pos, FedTail& tail,
                        std::vector<std::vector<float>>& logits, std::string& err) {
        std::vector<SpecLane> lanes{lane};
        std::vector<BatchRow> brows;
        DraftReq              dr{};
        dr.slot            = lane.slot;
        dr.p               = lane.position;
        dr.anchor          = lane.anchor;
        dr.depth           = depth;
        dr.shape           = to_sample_shape(sp);
        dr.key             = key;
        dr.base_pos        = base_pos;
        dr.chat_id         = lane.chat_id;
        const uint32_t cfg_tree_d = cfg_.tree_max_rows > 1u ? (cfg_.tree_max_rows - 1u) : 0u;
        dr.allow_tree      = (cfg_.tree_enabled && cfg_tree_d >= 2u && depth >= 2u && stepper_.max_verify_depth() >= 2u);
        dr.max_tree_drafts = dr.allow_tree
                                 ? std::min<uint32_t>({cfg_tree_d, mtp::kMaxTreeDrafts, stepper_.max_verify_depth()})
                                 : 0u;
        dr.max_depth       = depth;
        dr.draft_cap       = depth;
        if (!propose_batch(lanes, {0u}, {dr}, brows, err)) return false;
        for (BatchRow& r : brows) {
            r.want_logits = true;
            r.want_greedy = false;
            r.want_topk   = false;
        }
        const uint32_t bkt = lanes[0].tree.branched() ? decode_bucket_for(uint32_t(brows.size())) : 0u;
        if (!stepper_.step_batch(brows, bkt, false, logits, err)) return false;
        lane = std::move(lanes[0]);
        if (lane.drafts.empty()) {
            tail.push(lane.anchor);
            return true;
        }
        if (!accept_sampled(lane, logits, sp, key, base_pos, err)) return false;
        tail.push(lane.anchor);
        for (uint32_t i = 0; i < lane.accepted; ++i) {
            tail.push(lane.tree.branched() ? lane.accepted_tokens[i] : lane.drafts[i]);
        }
        return settle(lane, tail, err);
    }

private:
    struct SuffixGate {
        uint32_t cooldown      = 0u;
        uint32_t streak_misses = 0u;
    };

    static uint32_t parse_suffix_min_drafts_env() noexcept {
        const char* raw = std::getenv("BANZ_DSV41_SUFFIX_MIN_DRAFTS");
        if (raw == nullptr || raw[0] == '\0') return kSuffixMinDrafts;
        char*               end = nullptr;
        const unsigned long v   = std::strtoul(raw, &end, 10);
        if (end == raw || *end != '\0' || v < 1ul || v > kSuffixMaxDraft) return kSuffixMinDrafts;
        return static_cast<uint32_t>(v);
    }

    static double parse_suffix_min_expected_env() noexcept {
        const char* raw = std::getenv("BANZ_DSV41_SUFFIX_MIN_EXPECTED");
        if (raw == nullptr || raw[0] == '\0') return kSuffixMinExpected;
        char*        end = nullptr;
        const double v   = std::strtod(raw, &end);
        if (end == raw || *end != '\0' || !std::isfinite(v) || v <= 0.0) return kSuffixMinExpected;
        return v;
    }

    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        auto mix = [&](uint32_t v) noexcept {
            h ^= static_cast<uint64_t>(v) + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
        };
        mix(static_cast<uint32_t>(a));
        mix(static_cast<uint32_t>(b));
        mix(static_cast<uint32_t>(c));
        mix(static_cast<uint32_t>(d));
        return h;
    }

    static std::vector<uint32_t> parse_decode_buckets_env() {
        const char* raw = std::getenv("BANZ_DSV41_BUCKETS");
        std::vector<uint32_t> out;
        if (raw != nullptr && raw[0] != '\0') {
            const char* cur = raw;
            while (*cur != '\0') {
                while (*cur == ' ' || *cur == '\t' || *cur == ',') ++cur;
                if (*cur == '\0') break;
                char* end = nullptr;
                const unsigned long v = std::strtoul(cur, &end, 10);
                if (end == cur) {
                    ++cur;
                    continue;
                }
                if (v > 0ul && v <= 2048ul) out.push_back(static_cast<uint32_t>(v));
                cur = end;
            }
        }
        if (out.empty()) out = {1u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u};
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    static uint64_t tracker_key(uint64_t chat_id, uint32_t slot) noexcept {
        return chat_id != 0u ? chat_id : (static_cast<uint64_t>(slot) | (1ull << 63u));
    }

    void apply_tree_verify_result(SpecLane& lane, const mtp::TreeVerifyResult& tv) noexcept {
        lane.accepted         = tv.num_accepted;
        lane.win_nodes        = tv.win_nodes;
        lane.accepted_tokens  = tv.accepted_tokens;
        lane.kv_copies        = tv.kv_copies;
        lane.tree_bonus_token = tv.bonus_token;
        stats_.tree_verifies += 1u;
        if (tv.needs_kv_copy) stats_.tree_branch_b_wins += 1u;
        record_accept(lane, tv.num_accepted);
    }

    void record_accept(const SpecLane& lane, uint32_t accepted) noexcept {
        stats_.drafted += lane.drafts.size();
        stats_.accepted += accepted;
        stats_.verifies += 1u;
        if (lane.from_suffix) {
            stats_.suffix_drafted += lane.drafts.size();
            stats_.suffix_accepted += accepted;
            SuffixGate& g = suffix_gates_[lane.chat_id];
            if (accepted < 2u) {
                ++g.streak_misses;
                const uint32_t shift = std::min<uint32_t>(g.streak_misses - 1u, 3u);
                g.cooldown           = std::min<uint32_t>(32u, 4u << shift);
            } else {
                g.streak_misses = 0u;
                g.cooldown      = 0u;
            }
        }
        if (!lane.drafts.empty() && (!lane.from_suffix || accepted >= 2u)) {
            trackers_[tracker_key(lane.chat_id, lane.slot)].observe(
                static_cast<uint32_t>(lane.drafts.size()), accepted);
        }
    }

    bool try_suffix_draft(uint64_t chat_id, int32_t anchor, uint32_t cap, const banz::spec::DrawKey* key,
                          uint64_t base_pos, std::vector<int32_t>& drafts_out,
                          std::vector<banz::spec::SparseDist>& q_out) {
        if (!suffix_enabled_ || cap < 2u) return false;
        const uint32_t eff_min_drafts = std::min(suffix_min_drafts_, cap);
        const double   eff_min_expected =
            (cap < suffix_min_drafts_) ? std::min(suffix_min_expected_, static_cast<double>(cap) - 0.1)
                                       : suffix_min_expected_;
        if (const auto git = suffix_gates_.find(chat_id); git != suffix_gates_.end() && git->second.cooldown > 0u) {
            --git->second.cooldown;
            return false;
        }
        const auto it = chat_tails_.find(chat_id);
        if (it == chat_tails_.end() || it->second.empty()) return false;
        std::vector<int32_t>     tmp_tail;
        std::span<const int32_t> tail_span(it->second);
        if (it->second.back() != anchor) {
            tmp_tail = it->second;
            tmp_tail.push_back(anchor);
            if (tmp_tail.size() > kSuffixTailCap) {
                tmp_tail.erase(tmp_tail.begin(), tmp_tail.begin() + std::ptrdiff_t(tmp_tail.size() - kSuffixTailCap));
            }
            tail_span = tmp_tail;
        }
        const banz::spec::SuffixDrafter* drafter_ptr = &suffix_drafter_;
        const std::unordered_set<uint64_t>* grams_ptr = &seen_4grams_;
        if (suffix_per_chat_) {
            const auto dit = chat_suffix_drafters_.find(chat_id);
            if (dit == chat_suffix_drafters_.end()) return false;
            drafter_ptr = &dit->second;
            const auto g4it = chat_4grams_.find(chat_id);
            grams_ptr       = (g4it != chat_4grams_.end()) ? &g4it->second : nullptr;
        }
        // Require a >= 4-token suffix continuation match whenever the chat tail has >= 4 tokens so common
        // 2/3-token prose bigrams never falsely hijack the 3-layer neural DSpark drafter.
        if (tail_span.size() >= 4u) {
            if (grams_ptr == nullptr) return false;
            const size_t n = tail_span.size();
            if (!grams_ptr->contains(hash4(tail_span[n - 4u], tail_span[n - 3u], tail_span[n - 2u],
                                           tail_span[n - 1u]))) {
                return false;
            }
        }
        banz::spec::SuffixProposal prop = drafter_ptr->propose(tail_span, key, base_pos);
        if (prop.drafts.size() < eff_min_drafts || prop.expected_kept < eff_min_expected) return false;
        if (prop.drafts.size() > cap) {
            prop.drafts.resize(cap);
            if (prop.q_rows.size() > cap) prop.q_rows.resize(cap);
        }
        drafts_out = std::move(prop.drafts);
        q_out      = std::move(prop.q_rows);
        return true;
    }

    BatchStepper&                                              stepper_;
    DraftSource&                                               draft_;
    mtp::MtpConfig                                             cfg_;
    SpecStats                                                  stats_{};
    bool                                                       suffix_enabled_        = true;
    bool                                                       suffix_per_chat_       = false;
    uint32_t                                                   suffix_min_drafts_     = kSuffixMinDrafts;
    double                                                     suffix_min_expected_   = kSuffixMinExpected;
    bool                                                       goodput_enabled_       = false;
    bool                                                       has_custom_step_curve_ = false;
    uint64_t                                                   goodput_calls_         = 0u;
    std::vector<uint32_t>                                      decode_buckets_;
    banz::spec::SuffixDrafter                                  suffix_drafter_{};
    std::unordered_set<uint64_t>                               seen_4grams_;
    std::unordered_map<uint64_t, banz::spec::SuffixDrafter>    chat_suffix_drafters_;
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> chat_4grams_;
    std::unordered_map<uint64_t, SuffixGate>                   suffix_gates_;
    std::unordered_map<uint64_t, std::vector<int32_t>>         chat_tails_;
    std::unordered_map<uint64_t, banz::spec::AcceptanceTracker> trackers_;
    std::unordered_map<uint64_t, double>                       conf_priors_;
    banz::spec::GoodputController                              goodput_;
};

// Sequential adapter over a single-row Stepper until the multi-row driver step is wired.
class SerialBatchStepper final : public BatchStepper {
public:
    explicit SerialBatchStepper(Stepper& inner) : inner_(inner) {}

    bool reset_slot(uint32_t slot_id, std::string& err) override { return inner_.reset_slot(slot_id, err); }

    bool step_batch(const std::vector<BatchRow>& rows,
                    uint32_t padded_bucket,
                    bool zero_overhead_sync,
                    std::vector<std::vector<float>>& logits_out,
                    std::string& err) override {
        (void)padded_bucket;
        (void)zero_overhead_sync;
        logits_out.resize(rows.size());
        // TODO: batched driver call once m>1 step is wired
        for (size_t i = 0u; i < rows.size(); ++i) {
            const BatchRow& r = rows[i];
            if (!r.want_logits) logits_out[i].clear();
            if (!inner_.step_slot(r.slot_id, r.position, r.token, r.want_logits, logits_out[i], err)) return false;
        }
        return true;
    }

    uint64_t free_hbm_bytes() const override { return inner_.free_hbm_bytes(); }

private:
    Stepper& inner_;
};

// The frame writer: one JSONL line a call through `sink`, whole lines only (the stdin thread answers pings while the
// request loop streams).
class Wire {
public:
    using Sink = std::function<void(const std::string&)>;
    explicit Wire(Sink sink) : sink_(std::move(sink)) {}
    void put(const std::string& line) {
        const std::lock_guard<std::mutex> lock(mu_);
        sink_(line);
    }

private:
    Sink       sink_;
    std::mutex mu_;
};

// Opt-in flag enabling server-managed v2 radix prefix checkpoints (`prefix_checkpoints: true`).
// Default OFF until silicon-verified so existing deployments see zero behavior change.
inline bool radix_checkpoints_env_enabled() noexcept {
    return env_flag_enabled("BANZ_DSV41_RADIX_CHECKPOINTS", false);
}

// The runner's ready line: exact protocol v1 frame when `max_slots == 1 && !proto_v2`,
// otherwise protocol v2 announcing `max_slots` and continuous-batching capabilities.
inline std::string format_ready(uint32_t tp,
                                uint32_t max_slots = 1u,
                                bool proto_v2 = false,
                                std::optional<bool> prefix_checkpoints = std::nullopt) {
    const uint32_t slots = sched::clamp_slots(max_slots);
    const bool     v2    = proto_v2 || slots > 1u;
    std::string    out   = std::string("{\"event\":\"ready\",\"model\":\"") + kModelName +
                      "\",\"tp\":" + std::to_string(tp) + ",\"protocol_version\":" + (v2 ? "2" : "1") +
                      ",\"max_slots\":" + std::to_string(slots);
    if (v2) {
        const char* cb = slots > 1u ? "true" : "false";
        const bool  ck = (slots > 1u) && prefix_checkpoints.value_or(radix_checkpoints_env_enabled());
        out += std::string(",\"continuous_batching\":") + cb +
               ",\"chunked_prefill\":true,\"prefix_checkpoints\":" + (ck ? "true" : "false") +
               ",\"queued_progress\":" + cb;
    }
    out += "}";
    return out;
}

// Extracts an optional top-level `parent_checkpoint_id` (u64 or numeric string; null => absent).
// Returns false only when the field is present with a malformed value (sets `err`).
inline bool parse_parent_checkpoint_id(std::string_view raw,
                                       uint64_t& out_id,
                                       bool& has_parent,
                                       std::string& err) {
    out_id     = 0ULL;
    has_parent = false;
    if (raw.find("\"parent_checkpoint_id\"") == std::string_view::npos) return true;
    p3::detail::JsonCursor cur(raw);
    if (!cur.consume('{')) return true;
    if (cur.consume('}')) return true;
    for (;;) {
        std::string k;
        if (!cur.parse_string(k) || !cur.consume(':')) return true;
        if (k == "parent_checkpoint_id") {
            if (!cur.parse_null()) {
                const char pk = cur.peek();
                if (pk == '\"') {
                    std::string cs;
                    if (!cur.parse_string(cs) || cs.empty() || cs.size() > 20u ||
                        !std::isdigit(static_cast<unsigned char>(cs[0]))) {
                        err = "Invalid 'parent_checkpoint_id' string";
                        return false;
                    }
                    char* ep = nullptr;
                    errno    = 0;
                    const unsigned long long v = std::strtoull(cs.c_str(), &ep, 10);
                    if (errno == ERANGE || ep == nullptr || *ep != '\0') {
                        err = "Invalid or overflowing 'parent_checkpoint_id' string";
                        return false;
                    }
                    out_id     = static_cast<uint64_t>(v);
                    has_parent = true;
                } else if (cur.parse_u64(out_id)) {
                    has_parent = true;
                } else {
                    err = "Invalid 'parent_checkpoint_id' uint64";
                    return false;
                }
            }
        } else {
            if (!cur.skip_value()) return true;
        }
        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return true;
    }
}

// `raw` with every reasoning_effort string value as null. The 1214's effort lives in its rendered prompt and its
// server sends names GLM's parser refuses (low, off); null is that parser's own "keep the current effort".
inline std::string without_effort(std::string_view raw) {
    const std::string key = "\"reasoning_effort\"";
    std::string       line(raw);
    for (size_t k = line.find(key); k != std::string::npos; k = line.find(key, k + key.size())) {
        size_t v = line.find_first_not_of(" \t", k + key.size());
        if (v == std::string::npos || line[v] != ':') continue;
        v                = line.find_first_not_of(" \t", v + 1);
        const size_t end = v == std::string::npos || line[v] != '"' ? std::string::npos : line.find('"', v + 1);
        if (end == std::string::npos || line.find('\\', v + 1) < end) continue;
        line.replace(v, end - v + 1, "null");
    }
    return line;
}

// Zero-allocation fast extractor for a top-level non-empty unsigned integer `prompt_ids` array.
// Returns true and sets `[arr_open, arr_close]` (`'['` and `']'` byte indices) only on clean,
// valid, non-duplicated top-level arrays; returns false on any edge case so the caller falls
// back cleanly to `p3::parse_stdio_jsonl_line`.
inline bool extract_fast_prompt_ids(std::string_view raw,
                                    std::vector<int32_t>& out_ids,
                                    size_t& arr_open,
                                    size_t& arr_close) {
    const size_t n = raw.size();
    auto skip_ws = [&](size_t& p) noexcept {
        while (p < n && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\r' || raw[p] == '\n')) ++p;
    };
    auto skip_string = [&](size_t& p) noexcept -> bool {
        if (p >= n || raw[p] != '\"') return false;
        ++p;
        while (p < n) {
            const char c = raw[p++];
            if (c == '\"') return true;
            if (c == '\\') {
                if (p >= n) return false;
                ++p;
            }
        }
        return false;
    };
    auto skip_json_value = [&](size_t& p) noexcept -> bool {
        skip_ws(p);
        if (p >= n) return false;
        const char c = raw[p];
        if (c == '\"') return skip_string(p);
        if (c == '{' || c == '[') {
            int depth = 0;
            while (p < n) {
                const char ch = raw[p];
                if (ch == '\"') {
                    if (!skip_string(p)) return false;
                    continue;
                }
                if (ch == '{' || ch == '[') {
                    ++depth;
                } else if (ch == '}' || ch == ']') {
                    --depth;
                    if (depth == 0) {
                        ++p;
                        return true;
                    }
                    if (depth < 0) return false;
                }
                ++p;
            }
            return false;
        }
        while (p < n && raw[p] != ',' && raw[p] != '}' && raw[p] != ' ' &&
               raw[p] != '\t' && raw[p] != '\r' && raw[p] != '\n') {
            ++p;
        }
        return true;
    };

    size_t pos = 0u;
    skip_ws(pos);
    if (pos >= n || raw[pos] != '{') return false;
    ++pos;
    for (;;) {
        skip_ws(pos);
        if (pos >= n || raw[pos] == '}') return false;
        if (raw[pos] != '\"') return false;
        const size_t k_start = pos + 1u;
        if (!skip_string(pos)) return false;
        const size_t k_end = pos - 1u;
        const std::string_view key = raw.substr(k_start, k_end - k_start);
        skip_ws(pos);
        if (pos >= n || raw[pos] != ':') return false;
        ++pos;
        skip_ws(pos);
        if (key == "prompt_ids") {
            if (pos >= n || raw[pos] != '[') return false;
            arr_open = pos++;
            skip_ws(pos);
            if (pos >= n || raw[pos] == ']') return false;
            out_ids.clear();
            const size_t est = std::min<size_t>((n - pos) / 5u + 16u, 262144u);
            out_ids.reserve(est);
            for (;;) {
                skip_ws(pos);
                if (pos >= n) return false;
                const unsigned char first = static_cast<unsigned char>(raw[pos]);
                if (first < '0' || first > '9') return false;
                uint64_t val = static_cast<uint64_t>(first - '0');
                ++pos;
                while (pos < n) {
                    const unsigned char ch = static_cast<unsigned char>(raw[pos]);
                    if (ch < '0' || ch > '9') break;
                    val = val * 10ULL + static_cast<uint64_t>(ch - '0');
                    if (val >= static_cast<uint64_t>(p3::kGlm53VocabGlobal)) return false;
                    ++pos;
                }
                if (val >= static_cast<uint64_t>(p3::kGlm53VocabGlobal)) return false;
                out_ids.push_back(static_cast<int32_t>(val));
                skip_ws(pos);
                if (pos >= n) return false;
                if (raw[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (raw[pos] == ']') {
                    arr_close = pos;
                    break;
                }
                return false;
            }
            if (out_ids.empty()) return false;
            if (raw.find("\"prompt_ids\"", arr_close + 1u) != std::string_view::npos) return false;
            return true;
        }
        if (!skip_json_value(pos)) return false;
        skip_ws(pos);
        if (pos >= n) return false;
        if (raw[pos] == ',') {
            ++pos;
            continue;
        }
        return false;
    }
}

// Commands from the server: pings answered at once, cancels and evictions recorded in bounded
// queues, generate (and enqueue when allow_v2 is true) queued in order, shutdown or EOF closing it.
class Inbox {
public:
    struct PendingEvict {
        bool     is_idle       = false;
        bool     offload_ddr   = false;
        bool     has_cmd_seq   = false;
        uint64_t cmd_seq       = 0ULL;
        uint64_t checkpoint_id = 0ULL;
        int32_t  slot_affinity = -1;
    };

    explicit Inbox(Wire& wire,
                   bool allow_v2 = false,
                   std::optional<bool> allow_radix_checkpoints = std::nullopt)
        : wire_(wire),
          allow_v2_(allow_v2),
          allow_checkpoints_(allow_v2 && allow_radix_checkpoints.value_or(radix_checkpoints_env_enabled())) {}

    bool checkpoints_enabled() const noexcept { return allow_checkpoints_; }

    void line(std::string_view raw) {
        if (raw.find_first_not_of(" \t\r\n") == std::string_view::npos) return;
        std::vector<int32_t> fast_ids;
        size_t               arr_open  = 0u;
        size_t               arr_close = 0u;
        const bool           used_fast =
            (raw.size() >= 128u) && extract_fast_prompt_ids(raw, fast_ids, arr_open, arr_close);

        std::string      scratch;
        std::string_view parse_src = raw;
        if (used_fast) {
            scratch.reserve((arr_open + 2u) + (raw.size() - arr_close));
            scratch.append(raw.data(), arr_open + 1u);
            scratch.push_back('0');
            scratch.append(raw.data() + arr_close, raw.size() - arr_close);
            if (scratch.find("\"reasoning_effort\"") != std::string::npos) {
                scratch = without_effort(scratch);
            }
            parse_src = scratch;
        } else if (raw.find("\"reasoning_effort\"") != std::string_view::npos) {
            scratch   = without_effort(raw);
            parse_src = scratch;
        }

        p3::StdioCmd cmd{};
        std::string  err;
        if (!p3::parse_stdio_jsonl_line(parse_src, cmd, &err)) {
            if (cmd.id != 0ULL) {
                wire_.put(p3::format_error_jsonl(cmd.id, err, cmd.gen.is_v2_enqueue));
            } else {
                wire_.put(p3::format_cmd_error_jsonl(err, cmd.cmd_seq, cmd.has_cmd_seq, false));
            }
            return;
        }
        if (used_fast && (cmd.kind == p3::StdioCmdKind::Generate || cmd.kind == p3::StdioCmdKind::Enqueue)) {
            cmd.gen.prompt_ids = std::move(fast_ids);
        }
        uint64_t    parent_ck    = 0ULL;
        bool        has_parent   = false;
        std::string vision_stage;
        if (cmd.kind == p3::StdioCmdKind::Generate || cmd.kind == p3::StdioCmdKind::Enqueue) {
            std::string perr;
            if (!parse_parent_checkpoint_id(parse_src, parent_ck, has_parent, perr)) {
                wire_.put(p3::format_error_jsonl(cmd.id, perr, cmd.gen.is_v2_enqueue));
                return;
            }
            if (!banz::dsv41::vision_cpu::stage_path_from_request(parse_src, &vision_stage, &perr)) {
                wire_.put(p3::format_error_jsonl(cmd.id, perr, cmd.gen.is_v2_enqueue));
                return;
            }
        }
        take(cmd, parent_ck, has_parent, std::move(vision_stage));
    }

    void close() {
        const std::lock_guard<std::mutex> lock(mu_);
        closed_.store(true);
        cv_.notify_all();
    }

    bool closed() const noexcept { return closed_.load(); }

    // The next request in order; false once closed (requests still queued then are dropped).
    bool next(p3::StdioGenerateReq& out) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return closed_.load() || !queue_.empty(); });
        if (closed_.load()) return false;
        out = std::move(queue_.front().req);
        queue_.pop_front();
        return true;
    }

    bool try_next(p3::StdioGenerateReq& out,
                  uint64_t* parent_checkpoint_id = nullptr,
                  bool* has_parent_checkpoint = nullptr,
                  std::string* vision_stage = nullptr) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (closed_.load() || queue_.empty()) return false;
        out = std::move(queue_.front().req);
        if (parent_checkpoint_id != nullptr) *parent_checkpoint_id = queue_.front().parent_checkpoint_id;
        if (has_parent_checkpoint != nullptr) *has_parent_checkpoint = queue_.front().has_parent_checkpoint;
        if (vision_stage != nullptr) *vision_stage = std::move(queue_.front().vision_stage);
        queue_.pop_front();
        return true;
    }

    // Blocks only when `has_active` is false; returns false once closed.
    bool wait_activity(bool has_active) {
        if (has_active) return !closed_.load();
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] {
            return closed_.load() || !queue_.empty() || !cancel_events_.empty() || !evict_events_.empty();
        });
        return !closed_.load();
    }

    bool cancelled(uint64_t id) const {
        if (closed_.load()) return true;
        const std::lock_guard<std::mutex> lock(mu_);
        return cancels_.contains(id);
    }

    std::vector<uint64_t> drain_cancels() {
        const std::lock_guard<std::mutex> lock(mu_);
        std::vector<uint64_t>             out(cancel_events_.begin(), cancel_events_.end());
        cancel_events_.clear();
        return out;
    }

    std::vector<PendingEvict> drain_evicts() {
        const std::lock_guard<std::mutex> lock(mu_);
        std::vector<PendingEvict>         out(evict_events_.begin(), evict_events_.end());
        evict_events_.clear();
        return out;
    }

    void clear_cancel(uint64_t id) {
        const std::lock_guard<std::mutex> lock(mu_);
        cancels_.erase(id);
    }

private:
    struct QueuedItem {
        p3::StdioGenerateReq req{};
        uint64_t             parent_checkpoint_id  = 0ULL;
        bool                 has_parent_checkpoint = false;
        std::string          vision_stage;
    };

    void take(p3::StdioCmd& cmd, uint64_t parent_checkpoint_id, bool has_parent_checkpoint,
              std::string vision_stage = {}) {
        using K = p3::StdioCmdKind;
        if (cmd.kind == K::Ping) return wire_.put(p3::format_pong_jsonl(cmd.seq));
        if (cmd.kind == K::Shutdown) return close();
        if (cmd.kind == K::Cancel) {
            const std::lock_guard<std::mutex> lock(mu_);
            cancels_.insert(cmd.id);
            cancel_events_.push_back(cmd.id);
            cv_.notify_all();
            return;
        }
        if (cmd.kind == K::EvictSlot || cmd.kind == K::EvictIdleSlot) {
            if (!allow_checkpoints_) {
                return wire_.put(p3::format_cmd_error_jsonl("prefix checkpoints not enabled", cmd.cmd_seq, cmd.has_cmd_seq));
            }
            PendingEvict pe{};
            pe.is_idle       = (cmd.kind == K::EvictIdleSlot);
            pe.offload_ddr   = cmd.offload_to_ddr;
            pe.has_cmd_seq   = cmd.has_cmd_seq;
            pe.cmd_seq       = cmd.cmd_seq;
            pe.checkpoint_id = cmd.checkpoint_id;
            pe.slot_affinity = cmd.slot_affinity;
            const std::lock_guard<std::mutex> lock(mu_);
            evict_events_.push_back(pe);
            cv_.notify_all();
            return;
        }
        if (cmd.kind == K::Enqueue && !allow_v2_) {
            return wire_.put(p3::format_cmd_error_jsonl("the 1214 runner serves protocol v1", cmd.cmd_seq, cmd.has_cmd_seq));
        }
        if (cmd.kind != K::Generate && cmd.kind != K::Enqueue) {
            const char* msg = allow_v2_ ? "unsupported command" : "the 1214 runner serves protocol v1";
            return wire_.put(p3::format_cmd_error_jsonl(msg, cmd.cmd_seq, cmd.has_cmd_seq));
        }
        const std::lock_guard<std::mutex> lock(mu_);
        queue_.push_back(QueuedItem{std::move(cmd.gen), parent_checkpoint_id, has_parent_checkpoint,
                                    std::move(vision_stage)});
        cv_.notify_all();
    }

    Wire&                     wire_;
    bool                      allow_v2_          = false;
    bool                      allow_checkpoints_ = false;
    mutable std::mutex        mu_;
    std::condition_variable   cv_;
    std::deque<QueuedItem>    queue_;
    p3::BoundedCancelSet      cancels_{4096u};
    std::deque<uint64_t>      cancel_events_;
    std::deque<PendingEvict>  evict_events_;
    std::atomic<bool>         closed_{false};
};

// Greedy: the first maximum (model.py argmax). Runner does not emit per-token logprobs, so skip the 129K exp() loop.
inline Pick greedy(const std::vector<float>& logits) {
    if (logits.empty()) return Pick{};
    const auto it = std::max_element(logits.begin(), logits.end());
    if (!std::isfinite(*it)) return Pick{};
    return Pick{int32_t(it - logits.begin()), 1.0, 0.0};
}

// The request's sampler at decode step `step`: greedy at temperature 0, else banz_topk's seeded draw over the 64
// best (BF16 logits). A token of -1 means non-finite logits.
inline Pick sample(const std::vector<float>& logits, const p3::SamplingParams& sp, uint64_t step) {
    if (logits.empty()) return Pick{};
    if (!(sp.temperature > 1e-6f)) return greedy(logits);
    if (!std::isfinite(*std::max_element(logits.begin(), logits.end()))) return Pick{};
    std::vector<banz_topk::TopkCandidate> cands;
    for (const int32_t id : best_ids(logits, kSampleTopK)) {
        cands.push_back({banz_topk::f32_to_bf16_rne(logits[size_t(id)]), id});
    }
    banz_topk::TopkSamplingParams tp;
    tp.temperature = sp.temperature;
    tp.top_k       = sp.top_k;
    tp.top_p       = sp.top_p;
    tp.min_p       = sp.min_p;
    tp.seed        = sp.seed;
    const banz_topk::TopkSampleOutcome o = banz_topk::sample_from_topk64(cands.data(), uint32_t(cands.size()), tp, step);
    return o.token_id < 0 || o.score_nan ? Pick{} : Pick{o.token_id, o.prob, o.logprob};
}

// Zero-gather sampled pick from pre-reduced top-64 BF16 candidates (bit-exact with sample()).
inline Pick sample_from_topk(const TopkRow& tr, const p3::SamplingParams& sp, uint64_t step) {
    if (!tr.valid || tr.count == 0u) return Pick{};
    banz_topk::TopkSamplingParams tp;
    tp.temperature = sp.temperature;
    tp.top_k       = sp.top_k;
    tp.top_p       = sp.top_p;
    tp.min_p       = sp.min_p;
    tp.seed        = sp.seed;
    const banz_topk::TopkSampleOutcome o = banz_topk::sample_from_topk64(tr.cands.data(), tr.count, tp, step);
    return o.token_id < 0 || o.score_nan ? Pick{} : Pick{o.token_id, o.prob, o.logprob};
}

// Why a request cannot run (empty when it can).
inline std::string refusal(const p3::StdioGenerateReq& req, uint32_t max_positions, size_t vocab) {
    if (req.prompt_ids.empty()) return "empty prompt";
    if (req.max_tokens == 0u) return "max_tokens 0";
    if (req.prompt_ids.size() >= max_positions) {
        std::string msg = "prompt of " + std::to_string(req.prompt_ids.size()) +
                          " tokens: the 1214 runner serves prompts below " + std::to_string(max_positions) + " tokens";
        if (max_positions <= kMaxPositions) msg += " until the indexer lands (P9)";
        return msg;
    }
    for (const int32_t id : req.prompt_ids) {
        if (id < 0 || size_t(id) >= vocab) return "token id " + std::to_string(id) + " outside the vocab";
    }
    return {};
}

inline double elapsed_ms(Clock::time_point from, Clock::time_point to) noexcept {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

struct RequestTiming {
    uint64_t id         = 0u;
    double   prefill_ms = 0.0;
    double   decode_ms  = 0.0;
    double   step_ms    = 0.0;
};

// Updates TTFT on the first generated token and running decode rate on subsequent tokens.
inline void record_token_timing(p3::StdioStats& stats, Clock::time_point start) {
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (stats.output_tokens++ == 0u) {
        stats.ttft_ms = ms;
        return;
    }
    const double decode_ms = ms - stats.ttft_ms;
    stats.step_ms          = decode_ms / double(stats.output_tokens - 1u);
    stats.decode_tok_s     = stats.step_ms > 0.0 ? 1000.0 / stats.step_ms : 0.0;
}

// Protocol v1 loop: one request to its terminal frame. serve() returns false only when the stepper failed.
class Loop {
public:
    Loop(Stepper& stepper, Wire& wire, const Inbox& inbox, size_t vocab, uint32_t max_positions = kMaxPositions)
        : stepper_(stepper), wire_(wire), inbox_(inbox), vocab_(vocab), max_positions_(max_positions) {}

    bool                 has_timing() const noexcept { return has_timing_; }
    const RequestTiming& last_timing() const noexcept { return last_timing_; }
    // DSpark verify for greedy requests (nullptr: off, the decode exactly as before).
    void                 set_speculation(SpecDecoder* spec) noexcept { spec_ = spec; }

    bool serve(const p3::StdioGenerateReq& req) {
        has_timing_           = false;
        last_timing_          = RequestTiming{};
        prefill_done_         = false;
        const std::string why = refusal(req, max_positions_, vocab_);
        if (!why.empty()) {
            wire_.put(p3::format_error_jsonl(req.id, why));
            return true;
        }
        start_                = Clock::now();
        stats_                = p3::StdioStats{};
        stats_.prompt_tokens  = req.prompt_ids.size();
        stats_.free_hbm_bytes = stepper_.free_hbm_bytes();
        stats_.free_hbm_gib   = double(stats_.free_hbm_bytes) / double(1ull << 30);
        std::vector<float> logits;
        std::string        err;
        const Outcome      o = prefill(req, logits, err);
        if (o == Outcome::Failed) return fail(req, err);
        if (o == Outcome::Cancelled) return finish(req, std::nullopt, false, "cancelled");
        prefill_end_  = Clock::now();
        prefill_done_ = true;
        return decode(req, logits);
    }

private:
    enum class Outcome : uint8_t { Done, Cancelled, Failed };

    Outcome prefill(const p3::StdioGenerateReq& req, std::vector<float>& logits, std::string& err) {
        if (!stepper_.reset(err)) return Outcome::Failed;
        const size_t n = req.prompt_ids.size();
        for (size_t i = 0; i < n; ++i) {
            if (inbox_.cancelled(req.id)) return Outcome::Cancelled;
            if (!stepper_.step(int32_t(i), req.prompt_ids[i], i + 1 == n, logits, err)) return Outcome::Failed;
            wire_.put(p3::format_progress_jsonl(req.id, i + 1));
        }
        return Outcome::Done;
    }

    enum class Next : uint8_t { Go, Done, Failed };

    static Next ended(bool ok) noexcept { return ok ? Next::Done : Next::Failed; }

    // Sampled token `k` of the row at position `p`: the request ended (stop, length, cancelled, a non-finite row) or
    // the token's frame sent.
    Next emit(const p3::StdioGenerateReq& req, const Pick& k, int32_t p, bool& thinking) {
        if (k.token < 0) return ended(fail(req, "non-finite logits at position " + std::to_string(p)));
        if (spec_ != nullptr && spec_->on() && k.token != kEosId) spec_->observe_token(req.id, k.token);
        record_token_timing(stats_, start_);
        const bool was = thinking;
        thinking       = k.token == kThinkOpen || (thinking && k.token != kThinkClose);
        if (k.token == kEosId) return ended(finish(req, std::nullopt, was, "stop"));
        if (stats_.output_tokens >= req.max_tokens || uint32_t(p) + 1u >= max_positions_) {
            return ended(finish(req, k.token, was, "length"));
        }
        if (inbox_.cancelled(req.id)) return ended(finish(req, std::nullopt, was, "cancelled"));
        wire_.put(p3::format_token_jsonl(req.id, k.token, "", was, k.prob, k.logprob, false));
        return Next::Go;
    }

    bool decode(const p3::StdioGenerateReq& req, std::vector<float>& logits) {
        if (spec_ != nullptr && spec_->on()) return decode_spec(req, logits);
        bool    thinking = req.prompt_ids.back() == kThinkOpen;
        int32_t p        = int32_t(req.prompt_ids.size()) - 1;
        for (;;) {
            const Pick k = sample(logits, req.sampling, stats_.output_tokens);
            const Next n = emit(req, k, p, thinking);
            if (n != Next::Go) return n == Next::Done;
            std::string err;
            if (!stepper_.step(++p, k.token, true, logits, err)) return fail(req, err);
        }
    }

    // Greedy decode with DSpark verify: each pick of `picks` came from the row at `row` + i; the last one is the
    // anchor fed next, at `row` + picks.
    bool decode_spec(const p3::StdioGenerateReq& req, std::vector<float>& logits) {
        bool              thinking = req.prompt_ids.back() == kThinkOpen;
        int32_t           row      = int32_t(req.prompt_ids.size()) - 1;
        FedTail           tail;
        std::vector<Pick> picks{sample(logits, req.sampling, stats_.output_tokens)};
        tail.reset(req.prompt_ids);
        spec_->observe_chat(req.id, req.prompt_ids);
        struct ChatGuard {
            SpecDecoder* s;
            uint64_t     id;
            ~ChatGuard() {
                if (s != nullptr) s->forget_chat(id);
            }
        } chat_guard{spec_, req.id};
        for (;;) {
            for (size_t i = 0; i < picks.size(); ++i) {
                const Next n = emit(req, picks[i], row + int32_t(i), thinking);
                if (n != Next::Go) return n == Next::Done;
            }
            row += int32_t(picks.size());
            std::string err;
            if (!advance(req, row, tail, logits, picks, err)) return fail(req, err);
        }
    }

    // The anchor (picks.back()) fed at `q`, with drafts when there is room: `picks` gets the target's picks of every
    // kept row.
    bool advance(const p3::StdioGenerateReq& req, int32_t q, FedTail& tail, std::vector<float>& logits,
                 std::vector<Pick>& picks, std::string& err) {
        const int32_t anchor = picks.back().token;
        uint32_t      depth  = spec_->depth(1u, draft_room(req, q), req.sampling);
        if (depth > 0u && spec_->goodput_enabled()) {
            depth = spec_->plan_depths({req.id}, {0u}, {depth})[0];
        }
        picks.clear();
        const auto step_t0 = Clock::now();
        if (depth == 0u) {
            if (!stepper_.step(q, anchor, true, logits, err)) return false;
            spec_->observe_step_time(1u, 0u, elapsed_ms(step_t0, Clock::now()));
            tail.push(anchor);
            picks.push_back(sample(logits, req.sampling, stats_.output_tokens));
            return true;
        }
        SpecLane lane{};
        lane.slot     = 0u;
        lane.position = q;
        lane.anchor   = anchor;
        lane.chat_id  = req.id;
        std::vector<std::vector<float>> rows;
        if (req.sampling.temperature > 1e-6f) {
            const banz::spec::DrawKey key = make_draw_key(req.id, req.sampling);
            if (!spec_->verify_sampled(lane, depth, req.sampling, key, stats_.output_tokens, tail, rows, err)) {
                return false;
            }
            spec_->observe_step_time(1u, static_cast<uint32_t>(lane.drafts.size()), elapsed_ms(step_t0, Clock::now()));
            if (lane.drafts.empty()) {
                picks.push_back(sample(rows[0], req.sampling, stats_.output_tokens));
            } else {
                picks = std::move(lane.sampled_picks);
            }
            return true;
        }
        if (!spec_->verify(lane, depth, tail, rows, err)) return false;
        spec_->observe_step_time(1u, static_cast<uint32_t>(lane.drafts.size()), elapsed_ms(step_t0, Clock::now()));
        for (uint32_t i = 0; i <= lane.accepted; ++i) {
            const uint32_t row_off = (lane.tree.branched() && i < lane.win_nodes.size()) ? lane.win_nodes[i] : i;
            picks.push_back(sample(rows[row_off], req.sampling, stats_.output_tokens + i));
        }
        return true;
    }

    // Drafts that fit after an anchor fed at `q`: every draft row below max_positions, and the verify's tokens (its
    // kept drafts and the target's next pick) within max_tokens.
    uint32_t draft_room(const p3::StdioGenerateReq& req, int32_t q) const {
        const uint64_t left  = req.max_tokens > stats_.output_tokens ? req.max_tokens - stats_.output_tokens : 0u;
        const uint64_t ahead = max_positions_ > uint32_t(q) + 1u ? max_positions_ - uint32_t(q) - 1u : 0u;
        return uint32_t(std::min<uint64_t>(left > 0u ? left - 1u : 0u, ahead));  // ahead < max_positions_
    }

    bool finish(const p3::StdioGenerateReq& req, std::optional<int32_t> tok, bool thinking, const std::string& why) {
        const auto   now = Clock::now();
        const double pms = prefill_done_ ? elapsed_ms(start_, prefill_end_) : elapsed_ms(start_, now);
        const double dms = prefill_done_ ? elapsed_ms(prefill_end_, now) : 0.0;
        last_timing_     = RequestTiming{req.id, pms, dms, stats_.step_ms};
        has_timing_      = true;
        wire_.put(p3::format_terminal_jsonl(req.id, tok, thinking, why, stats_));
        return true;
    }

    bool fail(const p3::StdioGenerateReq& req, const std::string& err) {
        wire_.put(p3::format_error_jsonl(req.id, "the 1214 runner's step failed: " + err));
        return false;
    }

    Stepper&          stepper_;
    Wire&             wire_;
    const Inbox&      inbox_;
    size_t            vocab_;
    uint32_t          max_positions_;
    Clock::time_point start_{};
    Clock::time_point prefill_end_{};
    bool              prefill_done_ = false;
    bool              has_timing_   = false;
    RequestTiming     last_timing_{};
    p3::StdioStats    stats_{};
    SpecDecoder*      spec_ = nullptr;
};

// Opt-in concurrent short-tail warm-prefix batch prefill configuration:
// - BANZ_SHORT_TAIL_BATCH_PREFILL ("0" default fail-closed OFF; "1" enables)
// - BANZ_SHORT_TAIL_MAX_TOKENS    (default 256, clamped [8 .. 1024])
// - BANZ_SHORT_TAIL_COALESCE_US   (default 500, clamped [0 .. 5000])
struct ShortTailBatchConfig {
    static constexpr uint32_t kDefaultMaxTokens  = 256u;
    static constexpr uint32_t kMinMaxTokens      = 8u;
    static constexpr uint32_t kMaxMaxTokens      = 1024u;
    static constexpr uint32_t kDefaultCoalesceUs = 500u;
    static constexpr uint32_t kMaxCoalesceUs     = 5000u;

    bool     enabled         = false;
    uint32_t max_tail_tokens = kDefaultMaxTokens;
    uint32_t coalesce_us     = kDefaultCoalesceUs;

    void normalize() noexcept {
        max_tail_tokens = std::clamp<uint32_t>(max_tail_tokens, kMinMaxTokens, kMaxMaxTokens);
        coalesce_us     = std::min<uint32_t>(coalesce_us, kMaxCoalesceUs);
    }

    static ShortTailBatchConfig from_env() noexcept {
        ShortTailBatchConfig cfg{};
        cfg.enabled         = env_flag_enabled("BANZ_SHORT_TAIL_BATCH_PREFILL", false);
        cfg.max_tail_tokens = parse_u32_env("BANZ_SHORT_TAIL_MAX_TOKENS", kDefaultMaxTokens);
        cfg.coalesce_us     = parse_u32_env("BANZ_SHORT_TAIL_COALESCE_US", kDefaultCoalesceUs);
        cfg.normalize();
        return cfg;
    }

private:
    static uint32_t parse_u32_env(const char* name, uint32_t fallback) noexcept {
        const char* raw = std::getenv(name);
        if (raw == nullptr || raw[0] == '\0') return fallback;
        char*               end = nullptr;
        const unsigned long v   = std::strtoul(raw, &end, 10);
        if (end == raw || *end != '\0') return fallback;
        return static_cast<uint32_t>(v);
    }
};

// Protocol v2 continuous batching loop: interleaves decode and chunked prefill across up to 32 slots.
class BatchLoop {
public:
    BatchLoop(BatchStepper& stepper, Wire& wire, Inbox& inbox, size_t vocab, sched::SchedConfig cfg)
        : stepper_(stepper),
          wire_(wire),
          inbox_(inbox),
          vocab_(vocab),
          sched_(cfg),
          active_(sched_.max_slots()),
          slot_tokens_(sched_.max_slots()),
          slot_needs_resume_(sched_.max_slots(), false),
          slot_resume_clear_mtp_(sched_.max_slots(), false),
          slot_cached_prompt_len_(sched_.max_slots(), 0u),
          slot_prompt_end_logits_(sched_.max_slots()),
          slot_device_len_(sched_.max_slots(), 0u),
          slot_ck_(sched_.max_slots()),
          slot_idle_seq_(sched_.max_slots(), 0ULL),
          radix_checkpoints_(inbox.checkpoints_enabled()),
          last_hb_(Clock::now()) {}

    void     set_queued_heartbeat_ms(uint32_t ms) noexcept { hb_interval_ms_ = ms; }
    void     set_prefill_batch_size(uint32_t max_rows) noexcept { prefill_batch_size_ = max_rows; }
    uint32_t prefill_batch_size() const noexcept { return prefill_batch_size_; }
    void     set_max_batch_rows(uint32_t max_rows) noexcept { max_batch_rows_ = max_rows; }
    uint32_t max_batch_rows() const noexcept { return max_batch_rows_; }
    void     set_short_tail_batch_config(ShortTailBatchConfig cfg) noexcept {
        cfg.normalize();
        short_tail_cfg_ = cfg;
    }
    void     set_vision(banz::dsv41::vision_cpu::Dsv41VisionTower* v) noexcept { vision_ = v; }
    const ShortTailBatchConfig& short_tail_batch_config() const noexcept { return short_tail_cfg_; }
    uint64_t                    short_tail_coalesced_steps() const noexcept { return short_tail_coalesced_steps_; }
    uint64_t                    short_tail_coalesced_slots() const noexcept { return short_tail_coalesced_slots_; }
    void     set_radix_checkpoints(bool en) noexcept { radix_checkpoints_ = en; }
    bool     radix_checkpoints_enabled() const noexcept { return radix_checkpoints_; }
    void     set_min_checkpoint_tokens(uint32_t n) noexcept { min_checkpoint_tokens_ = std::max<uint32_t>(n, 2u); }
    uint64_t prefix_reuse_hits() const noexcept { return prefix_reuse_hits_; }
    uint64_t prefix_reuse_tokens() const noexcept { return prefix_reuse_tokens_; }
    uint64_t slot_checkpoint_id(uint32_t sid) const noexcept {
        return sid < slot_ck_.size() ? slot_ck_[sid].checkpoint_id : 0ULL;
    }
    void set_on_complete(std::function<void()> cb) { on_complete_ = std::move(cb); }
    // DSpark verify for greedy decode slots (nullptr: off, every step exactly as before).
    void set_speculation(SpecDecoder* spec) noexcept { spec_ = spec; }
    void set_on_timing(std::function<void(const RequestTiming&)> cb) { on_timing_ = std::move(cb); }

    bool run() {
        while (inbox_.wait_activity(!sched_.empty() || !pending_.empty() || !restoring_.empty() ||
                                    (host_ != nullptr && host_->pending()))) {
            if (!tick()) return false;
        }
        return true;
    }

    // Executes one scheduler iteration (evict/cancel handling, admission, one interleaved batch step).
    bool tick() {
        process_evicts();
        process_cancels();
        if (!admit_pending()) return false;
        uint32_t reserved_dec = 0u;
        if (max_batch_rows_ > 0u) {
            uint32_t active_dec = 0u;
            for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
                const sched::SlotInfo& s = sched_.slot(sid);
                if (s.state == sched::SlotState::kDecode && !s.cancelled && !s.eos_pending) ++active_dec;
            }
            if (active_dec > 0u) {
                const uint32_t pf_gate = mtp_prefill_gate();
                const bool has_prefill = sched_.count_state(sched::SlotState::kPrefill) > 0u;
                const bool gate_likely = (pf_gate > 0u && has_prefill);
                for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
                    const sched::SlotInfo& s = sched_.slot(sid);
                    if (s.state != sched::SlotState::kDecode || s.cancelled || s.eos_pending) continue;
                    const int32_t pos = s.last_pos + 1;
                    const uint32_t depth = (spec_ == nullptr || gate_likely)
                                               ? 0u
                                               : spec_->depth(active_dec, draft_room(sid, pos),
                                                              active_[sid].req.sampling);
                    reserved_dec += 1u + depth;
                }
            }
        }
        sched::StepPlan plan = sched_.plan_step(reserved_dec, max_batch_rows_);
        if (short_tail_cfg_.enabled && plan.active_prefill_count > 0u) {
            pack_short_tail_prefills(plan);
        }
        last_plan_ = plan;
        if (plan.empty()) {
            std::string host_err;
            if (host_ != nullptr && host_->pending() && !stepper_.kv_host_pump(host_err)) return fail_all(host_err);
            emit_queued_heartbeats(false);
            return true;
        }
        std::string err;
        if (!reset_new_prefills(plan, err)) return fail_all(err);
        const bool measure_decode_step = (spec_ != nullptr && plan.prefills.empty() && !plan.decodes.empty());
        const auto decode_t0           = measure_decode_step ? Clock::now() : Clock::time_point{};
        std::vector<BatchRow>           rows;
        std::vector<size_t>             pf_logit_idx;
        if (!build_rows(plan, rows, pf_logit_idx, err)) return fail_all(err);
        next_pf_hint_rows_.clear();
        if (plan.prefills.size() == 1u && !plan.prefills[0].is_final_chunk &&
            (prefill_batch_size_ == 0u || plan.scheduled_prefill_tokens <= prefill_batch_size_)) {
            const sched::ScheduledPrefill& pf = plan.prefills[0];
            const ActiveReq&               ar = active_[pf.slot_id];
            const uint32_t next_start = pf.start_offset + pf.chunk_len;
            const uint32_t plen       = static_cast<uint32_t>(ar.req.prompt_ids.size());
            if (next_start < plen) {
                uint32_t next_len = std::min<uint32_t>(pf.chunk_len, plen - next_start);
                if (max_batch_rows_ > 0u) next_len = std::min<uint32_t>(next_len, max_batch_rows_);
                if (next_len >= 4u) {
                    next_pf_hint_rows_.reserve(next_len);
                    for (uint32_t k = 0u; k < next_len; ++k) {
                        const uint32_t off = next_start + k;
                        BatchRow hr{pf.slot_id, int32_t(off), ar.req.prompt_ids[off], false, false, false, false};
                        hr.embed = ar.vision.find(off);
                        next_pf_hint_rows_.push_back(hr);
                    }
                }
            }
        }
        stepper_.set_next_prefill_hint(next_pf_hint_rows_, 0u);
        std::vector<std::vector<float>> logits;
        std::vector<int32_t>            greedy_tokens;
        std::vector<TopkRow>            topk_rows;
        if (!dispatch_batch(plan, rows, logits, greedy_tokens, topk_rows, err)) return fail_all(err);
        if (measure_decode_step && !lanes_.empty()) {
            uint32_t extra_rows = 0u;
            for (const SpecLane& l : lanes_) extra_rows += static_cast<uint32_t>(l.drafts.size());
            spec_->observe_step_time(static_cast<uint32_t>(lanes_.size()), extra_rows,
                                     elapsed_ms(decode_t0, Clock::now()));
        }
        if (!apply_decode_outputs(rows, logits, greedy_tokens, topk_rows)) return false;
        if (!apply_prefill_outputs(plan, rows, logits, greedy_tokens, pf_logit_idx)) return false;
        for (uint32_t sid = 0u; host_ != nullptr && sid < sched_.max_slots(); ++sid) {
            if (sched_.slot(sid).state != sched::SlotState::kFree) save_chat(sid, false);
        }
        emit_queued_heartbeats(false);
        ++steps_;
        return true;
    }

    const sched::BatchScheduler& scheduler() const noexcept { return sched_; }
    const sched::StepPlan&       last_plan() const noexcept { return last_plan_; }
    size_t                       pending_count() const noexcept { return pending_.size() + restoring_.size(); }
    uint64_t                     steps() const noexcept { return steps_; }
    uint64_t                     completed() const noexcept { return completed_; }

private:
    struct ActiveReq {
        p3::StdioGenerateReq req{};
        p3::StdioStats       stats{};
        Clock::time_point    start{};
        Clock::time_point    prefill_end{};
        bool                 prefill_done                = false;
        bool                 thinking                    = false;
        int32_t              pending_token               = -1;
        bool                 v2_frame                    = false;
        uint64_t                               explicit_save_checkpoint_id = 0ULL;
        FedTail                                tail{};  // kept only with speculation on
        banz::dsv41::vision_cpu::OverrideRows  vision{};
        std::vector<int32_t>                   match_ids{};
    };

    struct PendingReq {
        p3::StdioGenerateReq req{};
        uint64_t             parent_checkpoint_id  = 0ULL;
        bool                 has_parent_checkpoint = false;
        std::string          vision_stage;
        banz::dsv41::vision_cpu::OverrideRows vision{};  // prepare_ids
        std::vector<int32_t>                  match_ids{};
    };

    // A request whose chat is on its way back from host RAM into `slot`, its first `tokens` tokens.
    struct Restoring {
        PendingReq pending{};
        uint32_t   slot      = 0u;
        uint32_t   tokens    = 0u;
        bool       cancelled = false;
    };

    struct SlotCheckpoint {
        uint64_t checkpoint_id    = 0ULL;
        uint32_t prompt_tokens    = 0u;
        uint64_t checkpoint_bytes = 0ULL;
        uint64_t last_used_seq    = 0ULL;
    };

    void clear_slot_prefix_state(uint32_t sid) {
        slot_tokens_[sid].clear();
        slot_needs_resume_[sid]      = false;
        slot_resume_clear_mtp_[sid]  = false;
        slot_cached_prompt_len_[sid] = 0u;
        slot_prompt_end_logits_[sid].clear();
        slot_device_len_[sid]        = 0u;
        slot_ck_[sid]                = SlotCheckpoint{};
        if (host_ != nullptr) host_->release(sid, 0u);
        stepper_.kv_release(sid);
    }

    // The tokens request `req` may put on the card: its prompt, its whole reply and one verify block, inside the
    // context limit. All of it is reserved at admission, so a running chat never waits for a page.
    uint32_t kv_room(const p3::StdioGenerateReq& req) const noexcept {
        constexpr uint64_t kVerifyRoom = 16u;
        const uint64_t     want        = uint64_t(req.prompt_ids.size()) + uint64_t(req.max_tokens) + kVerifyRoom;
        return static_cast<uint32_t>(std::min<uint64_t>(want, sched_.max_positions()));
    }

    // The idle chat to drop next: the least recently used, one whose tokens start `prompt` last; -1 when none is idle.
    int32_t idle_victim(const std::vector<int32_t>& prompt) const noexcept {
        constexpr uint32_t        kSharedPrefix = 64u;
        int32_t                   best          = -1;
        std::pair<bool, uint64_t> best_key{};
        for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
            if (!slot_open(i) || slot_tokens_[i].empty()) continue;
            const std::pair<bool, uint64_t> key{common_prefix_len(slot_tokens_[i], prompt) >= kSharedPrefix,
                                                slot_idle_seq_[i]};
            if (best >= 0 && !(key < best_key)) continue;
            best     = static_cast<int32_t>(i);
            best_key = key;
        }
        return best;
    }

    // Room for `req` whatever slot it lands on; idle chats give their pages back until it fits. False while running
    // chats hold the rest: the request waits for one to finish.
    bool make_kv_room(const p3::StdioGenerateReq& req) {
        const uint32_t need = kv_room(req);
        while (stepper_.kv_pages_short(need) > 0u) {
            const int32_t victim = idle_victim(req.prompt_ids);
            if (victim < 0) return false;
            evict_slot_checkpoint_internal(static_cast<uint32_t>(victim), "lru");
            clear_slot_prefix_state(static_cast<uint32_t>(victim));
        }
        return true;
    }

    // A finished chat keeps the pages its tokens fill for its next turn and gives back the rest of its reply room.
    void trim_kv(uint32_t sid) {
        const uint32_t len = std::max(slot_device_len_[sid], static_cast<uint32_t>(slot_tokens_[sid].size()));
        std::string    why;
        if (!stepper_.kv_reserve(sid, len, len, why)) clear_slot_prefix_state(sid);
        slot_idle_seq_[sid] = ++idle_seq_;
        save_chat(sid, true);
    }

    // True when slot `i` may take another chat now: free, not being restored, and read by no copy to host RAM.
    bool slot_open(uint32_t i) const noexcept {
        return sched_.slot(i).state == sched::SlotState::kFree && !slot_restoring_[i] &&
               (host_ == nullptr || !host_->busy(i));
    }
    uint32_t open_slots() const noexcept {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < sched_.max_slots(); ++i) n += slot_open(i) ? 1u : 0u;
        return n;
    }

    // Queues what the host tier lacks of slot `sid`'s chat: its full pages and, once it `ended`, the windows it can resume
    // from: its own end, and its prompt's end for a client that sends the next turn without the reply's reasoning. A
    // rejected draft may have fed rows past the chat's end into the rings.
    void save_chat(uint32_t sid, bool ended) {
        constexpr uint32_t          kRejectedRows = 16u;
        const std::vector<int32_t>& ids           = slot_tokens_[sid];
        if (host_ == nullptr || ids.empty()) return;
        host_->save_pages(sid, ids, [this, sid](uint32_t p) { return stepper_.kv_page(sid, p); });
        if (!ended) return;
        const uint32_t fed = static_cast<uint32_t>(ids.size()) + kRejectedRows;
        host_->save_window(sid, static_cast<uint32_t>(ids.size()), fed);
        host_->save_window(sid, slot_cached_prompt_len_[sid], fed);
    }

    // The longest prefix of `ids` an idle chat still holds on the card.
    uint32_t card_prefix(const std::vector<int32_t>& ids) const noexcept {
        constexpr uint32_t kMinPrefix = 64u;
        uint32_t           best       = 0u;
        for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
            uint32_t lcp = 0u, trunc = 0u;
            bool     exact = false;
            if (try_match_slot(i, ids, stepper_.max_prefix_truncate_room(), kMinPrefix, lcp, trunc, exact)) {
                best = std::max(best, lcp);
            }
        }
        return best;
    }

    // Takes `pr` when host RAM holds at least two pages more of its chat than the card does: the pages come back into a
    // free slot while running chats keep stepping, and finish_restores admits it. False: admit it now.
    bool start_restore(PendingReq& pr) {
        constexpr uint32_t kMinGain = 2u * kvhost::kPageTokens;
        if (host_ == nullptr) return false;
        if (!prepare_ids(pr)) return true;  // answered: its images do not encode
        const uint32_t             plen = static_cast<uint32_t>(pr.match_ids.size());
        const kvhost::Store::Match m    = host_->find(pr.match_ids, plen > 0u ? plen - 1u : 0u);
        if (m.tokens < card_prefix(pr.match_ids) + kMinGain) return false;
        const int32_t picked = pick_cold_slot_affinity(pr.req.slot_affinity);
        if (picked < 0) return false;
        const uint32_t sid = static_cast<uint32_t>(picked);
        evict_slot_checkpoint_internal(sid, "lru");
        clear_slot_prefix_state(sid);
        std::string why;
        if (!stepper_.kv_reserve(sid, 0u, kv_room(pr.req), why) || !stepper_.reset_slot(sid, why)) {
            std::fprintf(stderr, "[WARN] host KV restore of request %llu: %s\n",
                         static_cast<unsigned long long>(pr.req.id), why.c_str());
            return false;
        }
        host_->restore(sid, m, [this, sid](uint32_t p) { return stepper_.kv_page(sid, p); });
        slot_restoring_[sid] = true;
        restoring_.push_back(Restoring{std::move(pr), sid, m.tokens, false});
        return true;
    }

    // Admits every request whose chat is back on the card: its slot now looks like an idle chat's, so the ordinary
    // prefix match resumes it there. A cancelled one gives its pages back.
    bool finish_restores() {
        for (size_t i = 0u; i < restoring_.size();) {
            if (!host_->restored(restoring_[i].slot)) {
                ++i;
                continue;
            }
            Restoring at = std::move(restoring_[i]);
            restoring_.erase(restoring_.begin() + std::ptrdiff_t(i));
            slot_restoring_[at.slot] = false;
            if (at.cancelled) {
                clear_slot_prefix_state(at.slot);
                continue;
            }
            const std::vector<int32_t>& ids = at.pending.match_ids;
            slot_tokens_[at.slot].assign(ids.begin(), ids.begin() + std::ptrdiff_t(at.tokens));
            slot_device_len_[at.slot] = at.tokens;
            slot_idle_seq_[at.slot]   = ++idle_seq_;
            std::fprintf(stderr, "[KV_HOST] slot=%u restored=%u/%zu\n", at.slot, at.tokens, ids.size());
            if (!admit_one(std::move(at.pending))) return false;
        }
        return true;
    }

    bool cancel_restoring(uint64_t id) {
        for (Restoring& at : restoring_) {
            if (at.cancelled || at.pending.req.id != id) continue;
            p3::StdioStats st{};
            st.prompt_tokens = at.pending.req.prompt_ids.size();
            emit_cancel(id, at.pending.req.is_v2_enqueue, false, st);
            at.cancelled = true;  // copies into its pages may still run: finish_restores frees them after
            return true;
        }
        return false;
    }

    // Takes slot `sid`'s chat off the card when host RAM can bring all of it back; the host bytes it holds, else 0.
    uint64_t offload_chat(uint32_t sid) {
        if (host_ == nullptr || !slot_open(sid)) return 0u;
        const uint64_t bytes = host_->kept_bytes(sid, static_cast<uint32_t>(slot_tokens_[sid].size()));
        if (bytes == 0u) return 0u;
        evicted_ck_tombstones_.insert(slot_ck_[sid].checkpoint_id);
        clear_slot_prefix_state(sid);
        return bytes;
    }

    void evict_slot_checkpoint_internal(uint32_t sid, const char* reason) {
        const uint64_t old_ck = slot_ck_[sid].checkpoint_id;
        slot_ck_[sid]         = SlotCheckpoint{};
        if (old_ck == 0ULL) return;
        evicted_ck_tombstones_.insert(old_ck);
        const std::string frame = p3::format_checkpoint_evicted_jsonl({old_ck}, reason);
        if (!frame.empty()) wire_.put(frame);
    }

    bool checkpoint_id_in_use(uint64_t ck_id) const noexcept {
        if (ck_id == 0ULL) return false;
        for (const SlotCheckpoint& sc : slot_ck_) {
            if (sc.checkpoint_id == ck_id) return true;
        }
        return false;
    }

    void process_evicts() {
        for (const Inbox::PendingEvict& pe : inbox_.drain_evicts()) {
            if (!radix_checkpoints_) {
                wire_.put(p3::format_cmd_error_jsonl(
                    "prefix checkpoints not enabled", pe.cmd_seq, pe.has_cmd_seq, false));
                continue;
            }
            if (pe.checkpoint_id == 0ULL) {
                wire_.put(p3::format_cmd_error_jsonl(
                    "invalid checkpoint_id 0 (refusing wildcard eviction)",
                    pe.cmd_seq, pe.has_cmd_seq, false));
                continue;
            }
            int32_t found_sid = -1;
            for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
                if (slot_ck_[sid].checkpoint_id == pe.checkpoint_id) {
                    found_sid = static_cast<int32_t>(sid);
                    break;
                }
            }
            if (found_sid >= 0) {
                const uint32_t sid = static_cast<uint32_t>(found_sid);
                if (pe.is_idle && pe.offload_ddr) {
                    const uint64_t bytes = offload_chat(sid);
                    wire_.put(bytes > 0u
                                  ? p3::format_slot_offloaded_jsonl(pe.checkpoint_id, bytes, pe.cmd_seq, pe.has_cmd_seq)
                                  : p3::format_cmd_error_jsonl("checkpoint_id " + std::to_string(pe.checkpoint_id) +
                                                                   " stays on the card: host RAM does not hold all of it",
                                                               pe.cmd_seq, pe.has_cmd_seq, false));
                } else {
                    if (sched_.slot(sid).state == sched::SlotState::kFree) {
                        clear_slot_prefix_state(sid);
                    } else {
                        slot_ck_[sid] = SlotCheckpoint{};
                    }
                    evicted_ck_tombstones_.erase(pe.checkpoint_id);
                    wire_.put(p3::format_slot_evicted_jsonl(pe.checkpoint_id, pe.cmd_seq, pe.has_cmd_seq));
                }
            } else if (evicted_ck_tombstones_.contains(pe.checkpoint_id)) {
                evicted_ck_tombstones_.erase(pe.checkpoint_id);
                wire_.put(p3::format_slot_evicted_jsonl(pe.checkpoint_id, pe.cmd_seq, pe.has_cmd_seq));
            } else {
                wire_.put(p3::format_cmd_error_jsonl(
                    "unknown checkpoint_id " + std::to_string(pe.checkpoint_id),
                    pe.cmd_seq, pe.has_cmd_seq, false));
            }
        }
    }

    void emit_cancel(uint64_t id, bool v2, bool thinking, const p3::StdioStats& st) {
        if (v2) {
            wire_.put(p3::format_cancelled_jsonl(id, st.checkpoint_id));
        } else {
            wire_.put(p3::format_terminal_jsonl(id, std::nullopt, thinking, "cancelled", st, "", false));
        }
    }

    void process_cancels() {
        for (const uint64_t id : inbox_.drain_cancels()) {
            if (cancel_pending(id) || cancel_restoring(id) || cancel_active(id)) inbox_.clear_cancel(id);
        }
    }

    bool cancel_pending(uint64_t id) {
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
            if (it->req.id != id) continue;
            p3::StdioStats st{};
            st.prompt_tokens = it->req.prompt_ids.size();
            emit_cancel(it->req.id, it->req.is_v2_enqueue, false, st);
            pending_.erase(it);
            return true;
        }
        return false;
    }

    bool cancel_active(uint64_t id) {
        uint32_t sid = 0u;
        if (!sched_.cancel(id, &sid)) return false;
        const ActiveReq& ar = active_[sid];
        emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
        if (spec_ != nullptr) spec_->forget_chat(ar.req.id);
        clear_slot_prefix_state(sid);
        active_[sid] = ActiveReq{};
        sched_.release(sid);
        return true;
    }

    bool admit_pending() {
        if (!finish_restores()) return false;
        p3::StdioGenerateReq incoming;
        uint64_t             parent_ck  = 0ULL;
        bool                 has_parent = false;
        std::string          vis_stage;
        bool                 had_incoming = false;
        while (inbox_.try_next(incoming, &parent_ck, &has_parent, &vis_stage)) {
            pending_.push_back(PendingReq{std::move(incoming), parent_ck, has_parent, std::move(vis_stage), {}, {}});
            vis_stage.clear();
            had_incoming = true;
        }
        bool blocked_new = false;
        while (!pending_.empty()) {
            p3::StdioGenerateReq& r = pending_.front().req;
            if (inbox_.cancelled(r.id)) {
                p3::StdioStats st{};
                st.prompt_tokens = r.prompt_ids.size();
                emit_cancel(r.id, r.is_v2_enqueue, false, st);
                inbox_.clear_cancel(r.id);
                pending_.pop_front();
                continue;
            }
            const std::string why = refusal(r, sched_.max_positions(), vocab_);
            if (!why.empty()) {
                wire_.put(p3::format_error_jsonl(r.id, why, r.is_v2_enqueue));
                pending_.pop_front();
                continue;
            }
            if (open_slots() == 0u || !make_kv_room(r)) {
                blocked_new = had_incoming;
                break;
            }
            PendingReq moved = std::move(pending_.front());
            pending_.pop_front();
            if (start_restore(moved)) continue;
            if (!admit_one(std::move(moved))) return false;
        }
        if (blocked_new) emit_queued_heartbeats(true);
        return true;
    }

    static bool prefix_reuse_on() noexcept {
        static const bool on = []() noexcept {
            const char* v = std::getenv("BANZ_DSV41_PREFIX_REUSE");
            return v != nullptr && v[0] == '1';
        }();
        return on;
    }

    static uint32_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
        const size_t lim = std::min(a.size(), b.size());
        size_t i = 0u;
        constexpr size_t kBlock = 256u;
        while (i + kBlock <= lim && std::memcmp(a.data() + i, b.data() + i, kBlock * sizeof(int32_t)) == 0) {
            i += kBlock;
        }
        while (i < lim && a[i] == b[i]) ++i;
        return static_cast<uint32_t>(i);
    }

    bool try_match_slot(uint32_t sid,
                        const std::vector<int32_t>& prompt,
                        uint32_t trunc_room,
                        uint32_t min_lcp,
                        uint32_t& out_lcp,
                        uint32_t& out_trunc,
                        bool& out_exact) const noexcept {
        if (sid >= sched_.max_slots() || sched_.slot(sid).state != sched::SlotState::kFree) return false;
        const std::vector<int32_t>& cached = slot_tokens_[sid];
        if (cached.size() < min_lcp || trunc_room == 0u) return false;
        const uint32_t plen    = static_cast<uint32_t>(prompt.size());
        const uint32_t dev_n   = std::max<uint32_t>(slot_device_len_[sid], static_cast<uint32_t>(cached.size()));
        const uint32_t raw_lcp = common_prefix_len(cached, prompt);
        if (raw_lcp >= plen && slot_cached_prompt_len_[sid] == plen && !slot_prompt_end_logits_[sid].empty()) {
            if (dev_n >= plen && (dev_n - plen) <= trunc_room) {
                out_lcp   = plen;
                out_trunc = dev_n - plen;
                out_exact = true;
                return true;
            }
        }
        if (plen <= 1u) return false;
        uint32_t lcp = raw_lcp > (plen - 1u) ? (plen - 1u) : raw_lcp;
        lcp &= ~1u; // align even for ratio=2 compressor groups (bit-exact tails)
        if (lcp < min_lcp) return false;
        if (dev_n < lcp || (dev_n - lcp) > trunc_room) return false;
        out_lcp   = lcp;
        out_trunc = dev_n - lcp;
        out_exact = false;
        return true;
    }

    int32_t pick_cold_slot_affinity(int32_t requested_affinity) const noexcept {
        if (requested_affinity >= 0 && static_cast<uint32_t>(requested_affinity) < sched_.max_slots()) {
            const uint32_t idx = static_cast<uint32_t>(requested_affinity);
            if (slot_open(idx) && slot_ck_[idx].checkpoint_id == 0ULL) {
                return requested_affinity;
            }
        }
        // The slot that gives up least: an empty one, then a chat without a checkpoint, then a checkpoint; of its kind the
        // least recently used.
        int32_t                          victim_sid = -1;
        std::tuple<bool, bool, uint64_t> victim_key{};
        for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
            if (!slot_open(i)) continue;
            const bool                             pinned = slot_ck_[i].checkpoint_id != 0ULL;
            const std::tuple<bool, bool, uint64_t> key{pinned, !slot_tokens_[i].empty(),
                                                       pinned ? slot_ck_[i].last_used_seq : slot_idle_seq_[i]};
            if (victim_sid >= 0 && !(key < victim_key)) continue;
            victim_sid = static_cast<int32_t>(i);
            victim_key = key;
        }
        return victim_sid;
    }

    void save_slot_checkpoint_on_done(uint32_t sid, ActiveReq& ar) {
        if (!radix_checkpoints_) return;
        const uint32_t trunc_room = stepper_.max_prefix_truncate_room();
        if (trunc_room == 0u) return;
        const uint32_t plen = static_cast<uint32_t>(ar.req.prompt_ids.size());
        if (plen < min_checkpoint_tokens_ || slot_tokens_[sid].size() < plen) return;
        const uint32_t dev_n = std::max<uint32_t>(slot_device_len_[sid], static_cast<uint32_t>(slot_tokens_[sid].size()));
        if (dev_n < plen || (dev_n - plen) > trunc_room) return;
        uint64_t ck_id = 0ULL;
        if (ar.explicit_save_checkpoint_id != 0ULL && !checkpoint_id_in_use(ar.explicit_save_checkpoint_id)) {
            ck_id = ar.explicit_save_checkpoint_id;
            if (ck_id >= next_checkpoint_id_) next_checkpoint_id_ = ck_id + 1ULL;
        } else {
            ck_id = next_checkpoint_id_++;
            while (ck_id == 0ULL || checkpoint_id_in_use(ck_id)) {
                ck_id = next_checkpoint_id_++;
            }
        }
        evicted_ck_tombstones_.erase(ck_id);
        slot_ck_[sid]              = SlotCheckpoint{ck_id, plen, 0ULL, ++ck_lru_seq_};
        ar.stats.checkpoint_id     = ck_id;
        ar.stats.checkpoint_tokens = plen;
        ar.stats.checkpoint_bytes  = 0ULL;
        ar.stats.spec_compatible   = true;
    }

    // Encodes the request's images, once, and gives the ids its chat is matched by. Answers the request and returns false
    // when an image does not encode.
    bool prepare_ids(PendingReq& pr) {
        if (!pr.match_ids.empty()) return true;
        const auto refuse = [&](const std::string& why) {
            wire_.put(p3::format_error_jsonl(pr.req.id, why, pr.req.is_v2_enqueue));
            return false;
        };
        if (!pr.vision_stage.empty()) {
            std::vector<int8_t> vtypes;
            std::string         verr;
            if (vision_ == nullptr) return refuse("vision tower not enabled on runner");
            if (!vision_->encode_stage_file(pr.vision_stage, &pr.vision, &vtypes, &verr)) return refuse("vision encode: " + verr);
            if (pr.vision.n_tokens != pr.req.prompt_ids.size()) return refuse("vision stage token count mismatch");
        }
        pr.match_ids = pr.vision.n_tokens == 0u ? pr.req.prompt_ids : pr.vision.match_ids(pr.req.prompt_ids);
        return true;
    }

    bool admit_one(PendingReq pending_req) {
        if (!prepare_ids(pending_req)) return true;
        p3::StdioGenerateReq                  req       = std::move(pending_req.req);
        banz::dsv41::vision_cpu::OverrideRows vis_rows  = std::move(pending_req.vision);
        std::vector<int32_t>                  match_ids = std::move(pending_req.match_ids);
        const uint64_t       hint_ck   = pending_req.has_parent_checkpoint ? pending_req.parent_checkpoint_id
                                                                           : req.checkpoint_id;
        const uint64_t explicit_save_ck = (pending_req.has_parent_checkpoint && req.has_checkpoint_id &&
                                           req.checkpoint_id != 0ULL && req.checkpoint_id != pending_req.parent_checkpoint_id)
                                              ? req.checkpoint_id
                                              : 0ULL;
        int32_t  affinity   = req.slot_affinity;
        uint32_t resume_pos = 0u;
        uint32_t best_trunc = 0u;
        bool     exact_hit  = false;
        const uint32_t trunc_room = stepper_.max_prefix_truncate_room();
        const uint32_t plen       = static_cast<uint32_t>(req.prompt_ids.size());
        if (radix_checkpoints_ && hint_ck != 0ULL && trunc_room > 0u && plen >= min_checkpoint_tokens_) {
            for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
                if (sched_.slot(i).state != sched::SlotState::kFree) continue;
                if (slot_ck_[i].checkpoint_id != hint_ck) continue;
                uint32_t lcp   = 0u;
                uint32_t trunc = 0u;
                bool     exact = false;
                if (try_match_slot(i, match_ids, trunc_room, min_checkpoint_tokens_, lcp, trunc, exact)) {
                    affinity   = static_cast<int32_t>(i);
                    resume_pos = lcp;
                    best_trunc = trunc;
                    exact_hit  = exact;
                }
                break;
            }
        }
        if (resume_pos == 0u && prefix_reuse_on() && trunc_room > 0u && plen > 64u) {
            constexpr uint32_t kMinPrefixReuse = 64u;
            int32_t  best_sid   = -1;
            uint32_t best_lcp   = 0u;
            bool     best_exact = false;
            for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
                uint32_t lcp   = 0u;
                uint32_t trunc = 0u;
                bool     exact = false;
                if (!try_match_slot(i, match_ids, trunc_room, kMinPrefixReuse, lcp, trunc, exact)) continue;
                if (exact) {
                    if (!best_exact || lcp > best_lcp ||
                        (lcp == best_lcp && static_cast<int32_t>(i) == req.slot_affinity)) {
                        best_exact = true;
                        best_lcp   = lcp;
                        best_sid   = static_cast<int32_t>(i);
                        best_trunc = trunc;
                    }
                    continue;
                }
                if (best_exact) continue;
                if (lcp > best_lcp || (lcp == best_lcp && static_cast<int32_t>(i) == req.slot_affinity)) {
                    best_lcp   = lcp;
                    best_sid   = static_cast<int32_t>(i);
                    best_trunc = trunc;
                }
            }
            if (best_sid >= 0 && best_lcp >= kMinPrefixReuse) {
                affinity   = best_sid;
                resume_pos = best_lcp;
                exact_hit  = best_exact;
            }
        }
        if ((radix_checkpoints_ || host_ != nullptr) && resume_pos == 0u) {
            affinity = pick_cold_slot_affinity(req.slot_affinity);
        }
        uint32_t                 sid = 0u;
        const sched::AdmitStatus st  = sched_.admit(req.id, plen, req.max_tokens,
                                                   req.prefill_budget_tokens, affinity, &sid, resume_pos);
        if (st != sched::AdmitStatus::kOk) {
            wire_.put(p3::format_error_jsonl(req.id, "request admission rejected", req.is_v2_enqueue));
            return true;
        }
        std::string kv_err;
        if (host_ != nullptr) host_->release(sid, resume_pos);
        if (!stepper_.kv_reserve(sid, resume_pos, kv_room(req), kv_err)) {
            clear_slot_prefix_state(sid);
            sched_.release(sid);
            wire_.put(p3::format_error_jsonl(req.id, kv_err, req.is_v2_enqueue));
            return true;
        }
        if (radix_checkpoints_ && slot_ck_[sid].checkpoint_id != 0ULL) {
            evict_slot_checkpoint_internal(sid, resume_pos > 0u ? "reused" : "lru");
        }
        if (resume_pos > 0u) {
            const uint32_t dev_n        = std::max<uint32_t>(slot_device_len_[sid], static_cast<uint32_t>(slot_tokens_[sid].size()));
            const bool     truncated    = resume_pos < dev_n;
            slot_resume_clear_mtp_[sid] = truncated;
            slot_tokens_[sid].resize(resume_pos);
            slot_needs_resume_[sid] = true;
            if (!exact_hit) {
                slot_cached_prompt_len_[sid] = 0u;
                slot_prompt_end_logits_[sid].clear();
            }
            ++prefix_reuse_hits_;
            prefix_reuse_tokens_ += resume_pos;
            std::fprintf(stderr, "[PREFIX_REUSE] slot=%u hit=%u/%u exact=%u trunc=%u total_hits=%llu\n",
                         sid, resume_pos, plen, exact_hit ? 1u : 0u, best_trunc,
                         static_cast<unsigned long long>(prefix_reuse_hits_));
        } else {
            slot_tokens_[sid].clear();
            slot_needs_resume_[sid]      = false;
            slot_resume_clear_mtp_[sid]  = false;
            slot_cached_prompt_len_[sid] = 0u;
            slot_prompt_end_logits_[sid].clear();
            slot_device_len_[sid]        = 0u;
        }
        ActiveReq ar{};
        ar.v2_frame                    = req.is_v2_enqueue;
        ar.explicit_save_checkpoint_id = explicit_save_ck;
        ar.start                       = Clock::now();
        ar.stats.prompt_tokens         = req.prompt_ids.size();
        if (resume_pos > 0u) {
            ar.stats.cached_tokens          = resume_pos;
            ar.stats.prefix_prefill_skipped = true;
        }
        ar.stats.free_hbm_bytes = stepper_.free_hbm_bytes();
        ar.stats.free_hbm_gib   = double(ar.stats.free_hbm_bytes) / double(1ull << 30);
        ar.stats.slot_id        = int32_t(sid);
        ar.thinking             = req.prompt_ids.back() == kThinkOpen;
        ar.vision               = std::move(vis_rows);
        ar.match_ids            = std::move(match_ids);
        ar.req                  = std::move(req);
        active_[sid]            = std::move(ar);
        if (resume_pos > 0u && spec_ != nullptr) {
            const ActiveReq& cur = active_[sid];
            spec_->observe_warm_prefix(cur.req.id, std::span<const int32_t>(cur.req.prompt_ids.data(), resume_pos));
        }
        if (exact_hit) {
            ActiveReq& cur = active_[sid];
            cur.prefill_end  = Clock::now();
            cur.prefill_done = true;
            if (cur.v2_frame) {
                wire_.put(p3::format_progress_v2_jsonl(cur.req.id, plen, false));
            } else {
                wire_.put(p3::format_progress_jsonl(cur.req.id, plen));
            }
            if (spec_ != nullptr) cur.tail.reset(cur.req.prompt_ids);
            if (!handle_sampled(sid, slot_prompt_end_logits_[sid])) return false;
        }
        return true;
    }

    // Packs ALL ready short-tail prefill slots (remaining_prefill <= short_tail_cfg_.max_tail_tokens,
    // including resumed Radix / guided-decoding slots) into ONE StepPlan up to the effective prefill
    // budget / max_batch_rows / prefill_batch_size so concurrent warm-turn tails execute in ONE
    // batched GPU step instead of serializing behind long cold prefills.
    void pack_short_tail_prefills(sched::StepPlan& plan) {
        uint32_t budget = plan.effective_prefill_budget;
        if (max_batch_rows_ > 0u && plan.decodes.empty()) {
            budget = std::min<uint32_t>(budget, max_batch_rows_);
        }
        if (prefill_batch_size_ > 0u) {
            budget = std::min<uint32_t>(budget, prefill_batch_size_);
        }
        if (budget == 0u) return;

        std::vector<uint32_t> short_sids;
        short_sids.reserve(plan.active_prefill_count);
        for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
            const sched::SlotInfo& s = sched_.slot(sid);
            if (s.state != sched::SlotState::kPrefill || s.cancelled || s.prefilled >= s.prompt_len) continue;
            const uint32_t rem = s.prompt_len - s.prefilled;
            if (rem <= short_tail_cfg_.max_tail_tokens) {
                short_sids.push_back(sid);
            }
        }
        if (short_sids.empty()) return;

        // Prioritize resumed warm-prefix slots first, then shortest remaining tail, then slot_id.
        std::sort(short_sids.begin(), short_sids.end(), [this](uint32_t a, uint32_t b) noexcept {
            const sched::SlotInfo& sa = sched_.slot(a);
            const sched::SlotInfo& sb = sched_.slot(b);
            const bool warm_a = sa.prefilled > 0u;
            const bool warm_b = sb.prefilled > 0u;
            if (warm_a != warm_b) return warm_a;
            const uint32_t ra = sa.prompt_len - sa.prefilled;
            const uint32_t rb = sb.prompt_len - sb.prefilled;
            return ra != rb ? ra < rb : a < b;
        });

        const uint32_t                       max_slot_chunk = sched_.config().max_slot_prefill_chunk;
        std::vector<uint8_t>                 scheduled(sched_.max_slots(), 0u);
        std::vector<sched::ScheduledPrefill> packed;
        packed.reserve(plan.active_prefill_count);
        uint32_t remaining        = budget;
        uint32_t total_scheduled  = 0u;
        uint32_t packed_short_cnt = 0u;

        auto try_schedule_slot = [&](uint32_t sid, bool whole_only, bool count_short) {
            if (remaining == 0u || scheduled[sid] != 0u) return;
            const sched::SlotInfo& s = sched_.slot(sid);
            if (s.state != sched::SlotState::kPrefill || s.cancelled || s.prefilled >= s.prompt_len) return;
            const uint32_t prompt_rem = s.prompt_len - s.prefilled;
            uint32_t       slot_cap   = remaining;
            if (max_slot_chunk > 0u) slot_cap = std::min<uint32_t>(slot_cap, max_slot_chunk);
            if (s.prefill_budget_hint > 0u) slot_cap = std::min<uint32_t>(slot_cap, s.prefill_budget_hint);
            if (slot_cap == 0u) return;
            if (whole_only && prompt_rem > slot_cap) return;
            const uint32_t chunk = std::min<uint32_t>(prompt_rem, slot_cap);
            if (chunk == 0u) return;
            const bool is_final = (s.prefilled + chunk == s.prompt_len);
            packed.push_back(sched::ScheduledPrefill{s.slot_id, s.req_id, s.prefilled, chunk, is_final, s.needs_reset});
            scheduled[sid] = 1u;
            remaining -= chunk;
            total_scheduled += chunk;
            if (count_short) ++packed_short_cnt;
        };

        // Pass 1: Pack every short-tail slot whose full uncached tail fits in this single step.
        for (const uint32_t sid : short_sids) {
            try_schedule_slot(sid, true, true);
        }
        // Pass 2: If budget remains, advance any short-tail slot larger than remaining budget.
        for (const uint32_t sid : short_sids) {
            try_schedule_slot(sid, false, true);
        }
        // Pass 3: Fill any leftover budget with existing planned prefills (preserving round-robin
        // order for long cold prefills so zero GPU rows are wasted and long prompts never starve).
        for (const sched::ScheduledPrefill& orig : plan.prefills) {
            try_schedule_slot(orig.slot_id, false, false);
        }
        for (uint32_t sid = 0u; sid < sched_.max_slots() && remaining > 0u; ++sid) {
            try_schedule_slot(sid, false, false);
        }

        if (packed.empty()) return;
        plan.prefills                 = std::move(packed);
        plan.scheduled_prefill_tokens = total_scheduled;
        plan.effective_prefill_budget = budget;
        if (packed_short_cnt >= 2u) {
            ++short_tail_coalesced_steps_;
            short_tail_coalesced_slots_ += packed_short_cnt;
        }
    }

    // Slot `sid` goes on after its first slot_tokens_ tokens. The n-gram look back takes the prompt's own ids: slot_tokens_
    // names image positions by content (match ids below 0), which no n-gram table holds.
    bool resume(uint32_t sid, std::string& err) {
        const size_t n = slot_tokens_[sid].size(), keep = std::min(n, kTailTokens);
        const auto   tail = std::span<const int32_t>(active_[sid].req.prompt_ids).subspan(n - keep, keep);
        if (!stepper_.resume_slot(sid, tail, n, slot_resume_clear_mtp_[sid], err)) return false;
        slot_device_len_[sid]       = static_cast<uint32_t>(n);
        slot_needs_resume_[sid]     = false;
        slot_resume_clear_mtp_[sid] = false;
        return true;
    }

    bool reset_new_prefills(const sched::StepPlan& plan, std::string& err) {
        for (const sched::ScheduledPrefill& pf : plan.prefills) {
            if (pf.needs_reset) {
                slot_tokens_[pf.slot_id].clear();
                slot_needs_resume_[pf.slot_id]      = false;
                slot_cached_prompt_len_[pf.slot_id] = 0u;
                slot_prompt_end_logits_[pf.slot_id].clear();
                slot_device_len_[pf.slot_id]        = 0u;
                if (!stepper_.reset_slot(pf.slot_id, err)) return false;
            } else if (slot_needs_resume_[pf.slot_id] && !resume(pf.slot_id, err)) {
                return false;
            }
        }
        for (const sched::ScheduledDecode& dec : plan.decodes) {
            if (slot_needs_resume_[dec.slot_id] && !resume(dec.slot_id, err)) return false;
        }
        return true;
    }

    // Drafts that fit after slot `sid`'s anchor at `position` (Loop::draft_room over the scheduler's counts).
    uint32_t draft_room(uint32_t sid, int32_t position) const {
        const sched::SlotInfo& s     = sched_.slot(sid);
        const uint64_t         left  = s.max_tokens > s.output_tokens ? s.max_tokens - s.output_tokens : 0u;
        const uint32_t         max_p = sched_.max_positions();
        const uint64_t         ahead = max_p > uint32_t(position) + 1u ? max_p - uint32_t(position) - 1u : 0u;
        return uint32_t(std::min<uint64_t>(left > 0u ? left - 1u : 0u, ahead));
    }

    static uint32_t mtp_prefill_gate() noexcept {
        static const uint32_t gate = []() noexcept -> uint32_t {
            const char* v = std::getenv("BANZ_DSV41_MTP_PREFILL_GATE");
            if (v == nullptr || v[0] == '\0') return 0u;
            char* end = nullptr;
            const unsigned long n = std::strtoul(v, &end, 10);
            return (end != v && *end == '\0') ? static_cast<uint32_t>(n) : 0u;
        }();
        return gate;
    }

    // Each decode slot's lane (lanes_): batches all speculative drafts into ONE DraftSource::draft_batch call.
    // Skips drafting on heavy prefill steps (>= BANZ_DSV41_MTP_PREFILL_GATE tokens) so decode slots piggyback
    // without adding MtpDraft/MtpCommit overhead or splitting a 2048-row prefill chunk into two launches.
    bool decode_rows(const sched::StepPlan& plan, std::vector<BatchRow>& rows, std::string& err) {
        lanes_.clear();
        const uint32_t active  = uint32_t(plan.decodes.size());
        const uint32_t pf_gate = mtp_prefill_gate();
        const bool     skip_mtp_for_prefill = (pf_gate > 0u && plan.scheduled_prefill_tokens >= pf_gate);
        std::vector<uint32_t> depths(active, 0u);
        std::vector<uint32_t> max_caps(active, 0u);
        std::vector<uint32_t> draft_caps(active, 0u);
        uint32_t              target_bucket = 0u;
        if (spec_ != nullptr && !skip_mtp_for_prefill && active > 0u) {
            std::vector<uint64_t> chat_ids(active, 0u);
            std::vector<uint32_t> slot_ids(active, 0u);
            std::vector<uint32_t> rooms(active, 0u);
            std::vector<double>   priors(active, 0.5);
            const uint32_t        max_ver = stepper_.max_verify_depth();
            const uint32_t        blk     = spec_->block_size();
            for (size_t i = 0u; i < active; ++i) {
                const sched::ScheduledDecode& d  = plan.decodes[i];
                const ActiveReq&              ar = active_[d.slot_id];
                chat_ids[i]                      = ar.req.id;
                slot_ids[i]                      = d.slot_id;
                rooms[i]                         = draft_room(d.slot_id, d.position);
                depths[i]                        = spec_->depth(active, rooms[i], ar.req.sampling);
                max_caps[i]                      = (depths[i] > 0u) ? std::min({blk, max_ver, rooms[i]}) : 0u;
                priors[i]                        = spec_->slot_conf_prior(chat_ids[i], slot_ids[i]);
            }
            if (spec_->goodput_enabled()) {
                depths = spec_->plan_depths(chat_ids, slot_ids, depths);
            } else if (active > 1u && active <= 24u && plan.prefills.empty()) {
                // Fill already-paid decode bucket slack (e.g. B=9..11 in b=48, B=13..15 in b=64,
                // B=17..23 in b=96) up to block_size=5 without crossing into a larger bucket.
                uint32_t used_rows = active;
                for (const uint32_t k : depths) used_rows += k;
                const uint32_t tb = spec_->decode_bucket_for(used_rows);
                target_bucket     = tb;
                if (tb > used_rows && tb <= 96u) {
                    std::vector<double> accepts(active, 0.5);
                    for (size_t i = 0u; i < active; ++i) {
                        accepts[i] = spec_->slot_accept_rate(chat_ids[i], slot_ids[i]);
                    }
                    while (used_rows < tb) {
                        const size_t pick = banz::spec::likeliest_lane(depths, accepts, max_caps);
                        if (pick >= active) break;
                        ++depths[pick];
                        ++used_rows;
                    }
                }
            }
            if (plan.prefills.empty() && active > 1u) {
                if (target_bucket == 0u) {
                    uint32_t used_rows = active;
                    for (const uint32_t k : depths) used_rows += k;
                    target_bucket = spec_->decode_bucket_for(used_rows);
                }
                // Cap per-slot MtpDraft rows to actual verify-bucket headroom (e.g. B=24 -> <=72 rows instead of 120;
                // B=16 in b=64 -> <=48 instead of 80), shifting budget to high-confidence slots when CONF_GATE=1.
                draft_caps = mtp::plan_bucket_capped_draft_depths(depths, max_caps, priors, target_bucket,
                                                                  spec_->conf_gate_enabled());
            } else {
                draft_caps = depths;
            }
        }
        std::vector<size_t>   draft_indices;
        std::vector<DraftReq> draft_reqs;
        lanes_.reserve(active);
        draft_indices.reserve(active);
        draft_reqs.reserve(active);
        for (size_t i = 0u; i < active; ++i) {
            const sched::ScheduledDecode& d     = plan.decodes[i];
            const ActiveReq&              ar    = active_[d.slot_id];
            const uint32_t                depth = depths[i];
            SpecLane                      lane{};
            lane.slot      = d.slot_id;
            lane.position  = d.position;
            lane.anchor    = ar.pending_token;
            lane.first_row = rows.size();
            lane.chat_id   = ar.req.id;
            const bool   is_greedy = !(ar.req.sampling.temperature > 1e-6f);
            const size_t li        = lanes_.size();
            lanes_.push_back(std::move(lane));
            if (depth == 0u) {
                lanes_[li].first_row = rows.size();
                rows.push_back(BatchRow{d.slot_id, d.position, ar.pending_token, false, is_greedy, !is_greedy});
            } else {
                uint32_t suffix_cap = depth;
                bool     allow_tree = false;
                uint32_t tree_cap   = 0u;
                if (active == 1u && plan.prefills.empty()) {
                    const uint32_t room_i = draft_room(d.slot_id, d.position);
                    // Stay inside the already-paid decode bucket (e.g. b=6 -> <=5 drafts) so a suffix hit
                    // never triggers a b=6 -> b=8 bucket latency jump on B=1.
                    const uint32_t paid_bkt = spec_->decode_bucket_for(1u + depth);
                    const uint32_t bkt_cap  = paid_bkt > 1u ? (paid_bkt - 1u) : depth;
                    const uint32_t sroom =
                        std::min({SpecDecoder::kSuffixMaxDraft, bkt_cap, stepper_.max_verify_depth(), room_i});
                    if (sroom > suffix_cap) suffix_cap = sroom;
                    const uint32_t cfg_tree_d =
                        spec_->config().tree_max_rows > 1u ? (spec_->config().tree_max_rows - 1u) : 0u;
                    if (spec_->tree_enabled() && cfg_tree_d >= 2u && stepper_.max_verify_depth() >= 2u &&
                        room_i >= 2u) {
                        allow_tree = true;
                        tree_cap   = std::min<uint32_t>({cfg_tree_d, mtp::kMaxTreeDrafts, stepper_.max_verify_depth()});
                    }
                }
                draft_indices.push_back(li);
                DraftReq dr{};
                dr.slot            = d.slot_id;
                dr.p               = d.position;
                dr.anchor          = ar.pending_token;
                dr.depth           = depth;
                dr.shape           = to_sample_shape(ar.req.sampling);
                dr.key             = make_draw_key(ar.req.id, ar.req.sampling);
                dr.base_pos        = ar.stats.output_tokens;
                dr.chat_id         = ar.req.id;
                dr.suffix_depth    = suffix_cap;
                dr.allow_tree      = allow_tree;
                dr.max_tree_drafts = tree_cap;
                dr.max_depth       = max_caps[i];
                dr.draft_cap       = draft_caps[i] > 0u ? draft_caps[i] : depth;
                draft_reqs.push_back(dr);
            }
        }
        if (!draft_reqs.empty() &&
            !spec_->propose_batch(lanes_, draft_indices, draft_reqs, rows, err, target_bucket)) {
            return false;
        }
        return true;
    }

    bool build_rows(const sched::StepPlan& plan, std::vector<BatchRow>& rows, std::vector<size_t>& pf_logit_idx,
                    std::string& err) {
        rows.reserve(plan.decodes.size() + plan.scheduled_prefill_tokens);
        if (!decode_rows(plan, rows, err)) return false;
        pf_logit_idx.assign(plan.prefills.size(), size_t(-1));
        for (size_t i = 0u; i < plan.prefills.size(); ++i) {
            const sched::ScheduledPrefill& pf = plan.prefills[i];
            const ActiveReq&               ar = active_[pf.slot_id];
            const bool need_full_if_want      = (ar.req.sampling.temperature > 1e-6f) || prefix_reuse_on() || radix_checkpoints_;
            const uint64_t prompt_len         = static_cast<uint64_t>(ar.req.prompt_ids.size());
            constexpr uint64_t kMtpTapKeep    = static_cast<uint64_t>(mtp::kDefaultWindow);
            for (uint32_t k = 0u; k < pf.chunk_len; ++k) {
                const uint32_t off         = pf.start_offset + k;
                const bool     want        = pf.is_final_chunk && (k + 1u == pf.chunk_len);
                const bool     need_full   = want && need_full_if_want;
                const bool     need_greedy = want && !need_full;
                const bool     need_tap    = (spec_ != nullptr) && (uint64_t(off) + kMtpTapKeep >= prompt_len);
                if (want) pf_logit_idx[i] = rows.size();
                BatchRow pr{pf.slot_id, int32_t(off), ar.req.prompt_ids[off], need_full, need_greedy, false, need_tap};
                pr.embed = ar.vision.find(off);
                rows.push_back(pr);
            }
        }
        return true;
    }

    bool dispatch_batch(const sched::StepPlan& plan,
                        const std::vector<BatchRow>& rows,
                        std::vector<std::vector<float>>& logits,
                        std::vector<int32_t>& greedy_tokens,
                        std::vector<TopkRow>& topk_rows,
                        std::string& err) {
        size_t n_dec = 0u;  // the decode rows: every lane's anchor and drafts
        for (const SpecLane& l : lanes_) n_dec += 1u + l.drafts.size();
        const size_t   n_pf       = rows.size() - n_dec;
        const uint32_t eff_bucket = (n_pf == 0u && spec_ != nullptr && n_dec > plan.padded_decode_bucket)
                                        ? spec_->decode_bucket_for(static_cast<uint32_t>(n_dec))
                                        : plan.padded_decode_bucket;
        if (prefill_batch_size_ == 0u || n_pf <= size_t(prefill_batch_size_)) {
            return stepper_.step_batch_reduced(rows, eff_bucket, plan.zos.zero_overhead_sync,
                                               logits, greedy_tokens, topk_rows, err);
        }
        logits.assign(rows.size(), {});
        greedy_tokens.assign(rows.size(), -1);
        topk_rows.assign(rows.size(), TopkRow{});
        size_t pos = 0u;
        while (pos < rows.size()) {
            const size_t take = (pos == 0u) ? (n_dec + size_t(prefill_batch_size_)) : size_t(prefill_batch_size_);
            const size_t end  = std::min(rows.size(), pos + take);
            std::vector<BatchRow> chunk(rows.begin() + std::ptrdiff_t(pos), rows.begin() + std::ptrdiff_t(end));
            std::vector<std::vector<float>> chunk_logits;
            std::vector<int32_t>            chunk_greedy;
            std::vector<TopkRow>            chunk_topk;
            const uint32_t bucket = pos == 0u ? plan.padded_decode_bucket : 0u;
            const bool     zos    = pos == 0u && plan.zos.zero_overhead_sync;
            if (!stepper_.step_batch_reduced(chunk, bucket, zos, chunk_logits, chunk_greedy, chunk_topk, err)) {
                return false;
            }
            if (chunk_logits.size() != chunk.size() || chunk_greedy.size() != chunk.size() ||
                chunk_topk.size() != chunk.size()) {
                return (err = "step_batch_reduced returned mismatched output count", false);
            }
            for (size_t i = 0u; i < chunk.size(); ++i) {
                logits[pos + i]        = std::move(chunk_logits[i]);
                greedy_tokens[pos + i] = chunk_greedy[i];
                topk_rows[pos + i]     = chunk_topk[i];
            }
            pos = end;
        }
        return true;
    }

    bool apply_decode_outputs(const std::vector<BatchRow>& rows,
                              const std::vector<std::vector<float>>& logits,
                              const std::vector<int32_t>& greedy_tokens,
                              const std::vector<TopkRow>& topk_rows) {
        std::vector<std::pair<const SpecLane*, const FedTail*>> to_settle;
        to_settle.reserve(lanes_.size());
        for (SpecLane& lane : lanes_) {
            if (!apply_lane(lane, rows, logits, greedy_tokens, topk_rows, to_settle)) return false;
        }
        if (!to_settle.empty() && spec_ != nullptr) {
            std::string err;
            if (!spec_->settle_batch(to_settle, err)) return fail_all(err);
        }
        return true;
    }

    // True while slot `sid` still serves request `id` (handle_sampled frees it on stop, length or cancel).
    bool live(uint32_t sid, uint64_t id) const {
        return sched_.slot(sid).state != sched::SlotState::kFree && active_[sid].req.id == id;
    }

    // One decode slot's rows: the anchor's pick alone, or a verify's kept drafts and the target's next pick, each a
    // committed position; surviving speculative lanes are queued in `to_settle` for one batched settle_batch call.
    bool apply_lane(SpecLane& lane, const std::vector<BatchRow>& rows,
                    const std::vector<std::vector<float>>& logits,
                    const std::vector<int32_t>& greedy_tokens,
                    const std::vector<TopkRow>& topk_rows,
                    std::vector<std::pair<const SpecLane*, const FedTail*>>& to_settle) {
        const uint32_t sid = lane.slot;
        const uint64_t id  = active_[sid].req.id;
        std::string    err;
        const bool use_greedy = lane.first_row < rows.size() && rows[lane.first_row].want_greedy;
        const bool use_topk   = lane.first_row < rows.size() && rows[lane.first_row].want_topk;
        if (!lane.drafts.empty()) {
            const bool ok = use_greedy
                                ? spec_->accept_greedy(lane, greedy_tokens, err)
                                : (use_topk
                                       ? spec_->accept_sampled_topk(lane, topk_rows, active_[sid].req.sampling,
                                                                    make_draw_key(id, active_[sid].req.sampling),
                                                                    active_[sid].stats.output_tokens, err)
                                       : spec_->accept_sampled(lane, logits, active_[sid].req.sampling,
                                                               make_draw_key(id, active_[sid].req.sampling),
                                                               active_[sid].stats.output_tokens, err));
            if (!ok) return fail_all(err);
        }
        for (uint32_t i = 0; i <= lane.accepted; ++i) {
            const bool     is_tree = lane.tree.branched();
            const uint32_t row_off = (is_tree && i < lane.win_nodes.size()) ? lane.win_nodes[i] : i;
            const int32_t  tok     = (i == 0u)
                                         ? lane.anchor
                                         : (is_tree ? lane.accepted_tokens[i - 1u] : lane.drafts[i - 1u]);
            sched_.commit_decode(sid);
            slot_tokens_[sid].push_back(tok);
            slot_device_len_[sid] = static_cast<uint32_t>(slot_tokens_[sid].size());
            if (spec_ != nullptr) active_[sid].tail.push(tok);
            bool ok = false;
            if (use_greedy) {
                ok = handle_sampled_greedy(sid, greedy_tokens[lane.first_row + row_off]);
            } else if (!lane.sampled_picks.empty()) {
                ok = handle_sampled_pick(sid, lane.sampled_picks[i]);
            } else if (use_topk) {
                ok = handle_sampled_topk(sid, topk_rows[lane.first_row + row_off]);
            } else {
                ok = handle_sampled(sid, logits[lane.first_row + row_off]);
            }
            if (!ok) return false;
            if (!live(sid, id)) return true;
        }
        if (!lane.drafts.empty()) to_settle.push_back({&lane, &active_[sid].tail});
        return true;
    }

    bool apply_prefill_outputs(const sched::StepPlan& plan,
                               const std::vector<BatchRow>& rows,
                               const std::vector<std::vector<float>>& logits,
                               const std::vector<int32_t>& greedy_tokens,
                               const std::vector<size_t>& pf_logit_idx) {
        for (size_t i = 0u; i < plan.prefills.size(); ++i) {
            const sched::ScheduledPrefill& pf = plan.prefills[i];
            sched_.commit_prefill(pf.slot_id, pf.chunk_len);
            ActiveReq&   ar   = active_[pf.slot_id];
            const size_t done = size_t(pf.start_offset + pf.chunk_len);
            if (slot_tokens_[pf.slot_id].size() == pf.start_offset) {
                const auto& ids_src = ar.match_ids.empty() ? ar.req.prompt_ids : ar.match_ids;
                slot_tokens_[pf.slot_id].insert(
                    slot_tokens_[pf.slot_id].end(),
                    ids_src.begin() + std::ptrdiff_t(pf.start_offset),
                    ids_src.begin() + std::ptrdiff_t(done));
            }
            slot_device_len_[pf.slot_id] = static_cast<uint32_t>(done);
            if (spec_ != nullptr && pf.chunk_len > 0u) {
                spec_->observe_chat(ar.req.id,
                                    std::span<const int32_t>(ar.req.prompt_ids.data() + pf.start_offset, pf.chunk_len));
            }
            if (ar.v2_frame) {
                wire_.put(p3::format_progress_v2_jsonl(ar.req.id, done, false));
            } else {
                wire_.put(p3::format_progress_jsonl(ar.req.id, done));
            }
            if (pf.is_final_chunk) {
                ar.prefill_end  = Clock::now();
                ar.prefill_done = true;
                slot_cached_prompt_len_[pf.slot_id] = static_cast<uint32_t>(ar.req.prompt_ids.size());
                const size_t ridx = pf_logit_idx[i];
                if (spec_ != nullptr) ar.tail.reset(ar.req.prompt_ids);
                if (ridx < rows.size() && rows[ridx].want_greedy) {
                    slot_prompt_end_logits_[pf.slot_id].clear();
                    if (!handle_sampled_greedy(pf.slot_id, greedy_tokens[ridx])) return false;
                } else {
                    slot_prompt_end_logits_[pf.slot_id] = logits[ridx];
                    if (!handle_sampled(pf.slot_id, logits[ridx])) return false;
                }
            }
        }
        return true;
    }

    bool handle_pick(uint32_t sid, const Pick& k) {
        ActiveReq&    ar  = active_[sid];
        const int32_t pos = sched_.slot(sid).last_pos;
        if (k.token < 0) return fail_all("non-finite logits at position " + std::to_string(pos));
        if (spec_ != nullptr && k.token != kEosId) spec_->observe_token(ar.req.id, k.token);
        record_token_timing(ar.stats, ar.start);
        const bool was = ar.thinking;
        ar.thinking    = k.token == kThinkOpen || (ar.thinking && k.token != kThinkClose);
        const sched::FinishKind fk = sched_.record_token(sid, k.token == kEosId);
        if (fk == sched::FinishKind::kStop) {
            save_slot_checkpoint_on_done(sid, ar);
            wire_.put(p3::format_terminal_jsonl(ar.req.id, std::nullopt, was, "stop", ar.stats, "", ar.v2_frame));
            release_slot(sid, true);
            return true;
        }
        if (fk == sched::FinishKind::kLength) {
            save_slot_checkpoint_on_done(sid, ar);
            wire_.put(p3::format_terminal_jsonl(ar.req.id, k.token, was, "length", ar.stats, "", ar.v2_frame));
            release_slot(sid, true);
            return true;
        }
        wire_.put(p3::format_token_jsonl(ar.req.id, k.token, "", was, k.prob, k.logprob, false, ar.v2_frame));
        ar.pending_token = k.token;
        return true;
    }

    bool handle_sampled_greedy(uint32_t sid, int32_t tok) {
        ActiveReq& ar = active_[sid];
        if (inbox_.cancelled(ar.req.id)) {
            emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
            inbox_.clear_cancel(ar.req.id);
            clear_slot_prefix_state(sid);
            release_slot(sid, false);
            return true;
        }
        return handle_pick(sid, tok < 0 ? Pick{} : Pick{tok, 1.0, 0.0});
    }

    bool handle_sampled_pick(uint32_t sid, const Pick& k) {
        ActiveReq& ar = active_[sid];
        if (inbox_.cancelled(ar.req.id)) {
            emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
            inbox_.clear_cancel(ar.req.id);
            clear_slot_prefix_state(sid);
            release_slot(sid, false);
            return true;
        }
        return handle_pick(sid, k);
    }

    bool handle_sampled(uint32_t sid, const std::vector<float>& logits) {
        ActiveReq& ar = active_[sid];
        if (inbox_.cancelled(ar.req.id)) {
            emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
            inbox_.clear_cancel(ar.req.id);
            clear_slot_prefix_state(sid);
            release_slot(sid, false);
            return true;
        }
        const Pick k = sample(logits, ar.req.sampling, ar.stats.output_tokens);
        return handle_pick(sid, k);
    }

    bool handle_sampled_topk(uint32_t sid, const TopkRow& tr) {
        ActiveReq& ar = active_[sid];
        if (inbox_.cancelled(ar.req.id)) {
            emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
            inbox_.clear_cancel(ar.req.id);
            clear_slot_prefix_state(sid);
            release_slot(sid, false);
            return true;
        }
        const Pick k = sample_from_topk(tr, ar.req.sampling, ar.stats.output_tokens);
        return handle_pick(sid, k);
    }

    void release_slot(uint32_t sid, bool count_done) {
        if (spec_ != nullptr && active_[sid].req.id != 0u) spec_->forget_chat(active_[sid].req.id);
        if (count_done && on_timing_) {
            const ActiveReq& ar  = active_[sid];
            const auto       now = Clock::now();
            const double     pms = ar.prefill_done ? elapsed_ms(ar.start, ar.prefill_end) : elapsed_ms(ar.start, now);
            const double     dms = ar.prefill_done ? elapsed_ms(ar.prefill_end, now) : 0.0;
            on_timing_(RequestTiming{ar.req.id, pms, dms, ar.stats.step_ms});
        }
        active_[sid] = ActiveReq{};
        sched_.release(sid);
        trim_kv(sid);
        if (count_done) {
            ++completed_;
            if (on_complete_) on_complete_();
        }
    }

    void emit_queued_heartbeats(bool force) {
        bool has_waiting_prefill = false;
        if (pending_.empty() && restoring_.empty()) {
            for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
                const sched::SlotInfo& sl = sched_.slot(sid);
                if (sl.state == sched::SlotState::kPrefill && !sl.cancelled && active_[sid].v2_frame) {
                    has_waiting_prefill = true;
                    break;
                }
            }
            if (!has_waiting_prefill) return;
        }
        const auto now = Clock::now();
        const auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_hb_).count();
        if (!force && ms < static_cast<int64_t>(hb_interval_ms_)) return;
        last_hb_ = now;
        for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
            const sched::SlotInfo& sl = sched_.slot(sid);
            if (sl.state != sched::SlotState::kPrefill || sl.cancelled || !active_[sid].v2_frame) continue;
            bool ran_this_tick = false;
            for (const sched::ScheduledPrefill& pf : last_plan_.prefills) {
                if (pf.slot_id == sid) { ran_this_tick = true; break; }
            }
            if (!ran_this_tick) {
                wire_.put(p3::format_progress_v2_jsonl(active_[sid].req.id, sl.prefilled, true));
            }
        }
        for (const PendingReq& pr : pending_) {
            if (pr.req.is_v2_enqueue) wire_.put(p3::format_progress_v2_jsonl(pr.req.id, 0u, true));
        }
        for (const Restoring& at : restoring_) {
            const p3::StdioGenerateReq& req = at.pending.req;
            if (req.is_v2_enqueue && !at.cancelled) wire_.put(p3::format_progress_v2_jsonl(req.id, 0u, true));
        }
    }

    bool fail_all(const std::string& err) {
        const std::string msg = "the 1214 runner's step failed: " + err;
        std::vector<uint64_t> evicted_ids;
        for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
            if (radix_checkpoints_ && slot_ck_[sid].checkpoint_id != 0ULL) {
                evicted_ids.push_back(slot_ck_[sid].checkpoint_id);
                evicted_ck_tombstones_.insert(slot_ck_[sid].checkpoint_id);
            }
            clear_slot_prefix_state(sid);
            if (sched_.slot(sid).state == sched::SlotState::kFree) continue;
            wire_.put(p3::format_error_jsonl(active_[sid].req.id, msg, active_[sid].v2_frame));
            release_slot(sid, false);
        }
        if (!evicted_ids.empty()) {
            const std::string frame = p3::format_checkpoint_evicted_jsonl(evicted_ids, "error");
            if (!frame.empty()) wire_.put(frame);
        }
        while (!pending_.empty()) {
            wire_.put(p3::format_error_jsonl(pending_.front().req.id, msg, pending_.front().req.is_v2_enqueue));
            pending_.pop_front();
        }
        for (const Restoring& at : restoring_) {
            const p3::StdioGenerateReq& req = at.pending.req;
            if (!at.cancelled) wire_.put(p3::format_error_jsonl(req.id, msg, req.is_v2_enqueue));
        }
        restoring_.clear();
        return false;
    }

    BatchStepper&                     stepper_;
    Wire&                             wire_;
    Inbox&                            inbox_;
    size_t                            vocab_;
    sched::BatchScheduler             sched_;
    std::vector<ActiveReq>            active_;
    std::vector<std::vector<int32_t>> slot_tokens_;
    std::vector<bool>                 slot_needs_resume_;
    std::vector<bool>                 slot_resume_clear_mtp_;
    std::vector<uint32_t>             slot_cached_prompt_len_;
    std::vector<std::vector<float>>   slot_prompt_end_logits_;
    std::vector<uint32_t>             slot_device_len_;
    std::vector<SlotCheckpoint>       slot_ck_;
    std::vector<uint64_t>             slot_idle_seq_;  // when each slot last went idle (trim_kv), older first out
    uint64_t                          idle_seq_              = 0ULL;
    kvhost::Store*                    host_                  = stepper_.kv_host();  // nullptr: no host RAM tier
    std::vector<bool>                 slot_restoring_        = std::vector<bool>(sched_.max_slots(), false);
    std::vector<Restoring>            restoring_;
    bool                              radix_checkpoints_     = false;
    uint32_t                          min_checkpoint_tokens_ = 2u;
    uint64_t                          next_checkpoint_id_    = 1ULL;
    uint64_t                          ck_lru_seq_            = 0ULL;
    p3::BoundedCancelSet              evicted_ck_tombstones_{8192u};
    uint64_t                          prefix_reuse_hits_   = 0u;
    uint64_t                          prefix_reuse_tokens_ = 0u;
    std::deque<PendingReq>            pending_;
    sched::StepPlan                  last_plan_{};
    Clock::time_point                last_hb_{};
    uint32_t                         hb_interval_ms_     = 2000u;
    uint32_t                         prefill_batch_size_ = 0u;
    uint32_t                         max_batch_rows_     = 0u;
    ShortTailBatchConfig             short_tail_cfg_     = ShortTailBatchConfig::from_env();
    uint64_t                         short_tail_coalesced_steps_ = 0u;
    uint64_t                         short_tail_coalesced_slots_ = 0u;
    uint64_t                         steps_          = 0u;
    uint64_t                         completed_      = 0u;
    std::function<void()>                         on_complete_;
    std::function<void(const RequestTiming&)>     on_timing_;
    SpecDecoder*                                  spec_ = nullptr;
    banz::dsv41::vision_cpu::Dsv41VisionTower*    vision_ = nullptr;
    std::vector<SpecLane>                         lanes_;  // this step's decode slots (decode_rows)
    std::vector<BatchRow>                         next_pf_hint_rows_;
};

} // namespace banz::dsv41::serve


