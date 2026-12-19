// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_serve: the DeepSeek V4.1 1214 runner's request loop, card free so CPU tests drive
// it with a fake stepper. Supports protocol v1 (FIFO, one request at a time, max_slots == 1)
// and protocol v2 (continuous batching with enqueue/cancel and chunked prefill via BatchLoop).
// Parsing and frames reuse banz_glm53_p3_helpers.hpp; sampling reuses banz_topk_sampler.hpp.
// The 1214's effort lives in its rendered prompt, so the runner ignores reasoning_effort.
#pragma once

#include "banz_dsv41_batch_sched.hpp"
#include "banz_dsv41_mtp.hpp"
#include "banz_glm53_p3_helpers.hpp"
#include "banz_topk_sampler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
    uint32_t slot_id     = 0u;
    int32_t  position    = 0;
    int32_t  token       = 0;
    bool     want_logits = false;
    bool     want_greedy = false;
    bool     want_topk   = false;
    bool     want_tap    = true;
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
    // Maximum safe truncation depth (ring - window) for bit-exact in-HBM prefix reuse; 0 disables reuse.
    virtual uint32_t max_prefix_truncate_room() const { return 0u; }
    // Resumes an idle slot at `committed` positions for in-HBM prefix reuse; restores n-gram state and
    // optionally clears DSpark MTP state when `clear_mtp` is true (truncation).
    virtual bool resume_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed,
                             bool clear_mtp, std::string& err) {
        (void)clear_mtp;
        return rollback_slot(slot_id, tail, committed, err);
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

// Batched multi-slot draft / commit descriptors (w74A batched MTP + w74B lossless sampled MTP).
struct DraftReq {
    uint32_t                slot     = 0u;
    int32_t                 p        = 0;
    int32_t                 anchor   = 0;
    uint32_t                depth    = 0u;
    banz::spec::SampleShape shape{};
    banz::spec::DrawKey     key{};
    uint64_t                base_pos = 0u;
};

struct DraftOut {
    std::vector<int32_t>                tokens;
    std::vector<banz::spec::SparseDist> q_rows;
};

struct CommitReq {
    uint32_t slot = 0u;
    int32_t  p    = 0;
    uint32_t kept = 0u;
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
    uint64_t drafted  = 0u;
    uint64_t accepted = 0u;
    uint64_t verifies = 0u;
};

inline std::string format_mtp_stats(const SpecStats& s) {
    return "[STATS] mtp accepted=" + std::to_string(s.accepted) + " drafted=" + std::to_string(s.drafted) +
           " verifies=" + std::to_string(s.verifies);
}

// One slot's verify in a step: its anchor at `position`, the drafts after it (rows first_row .. first_row + drafts)
// and, once verified, how many drafts the target kept.
struct SpecLane {
    uint32_t                            slot      = 0u;
    int32_t                             position  = 0;
    int32_t                             anchor    = 0;
    std::vector<int32_t>                drafts;
    size_t                              first_row = 0u;
    uint32_t                            accepted  = 0u;
    std::vector<banz::spec::SparseDist> q_rows;
    std::vector<Pick>                   sampled_picks;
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

// The greedy and lossless-sampled verify of DSpark drafts over a BatchStepper.
class SpecDecoder {
public:
    SpecDecoder(BatchStepper& stepper, DraftSource& draft, mtp::MtpConfig cfg)
        : stepper_(stepper), draft_(draft), cfg_(cfg) {}

    bool             on() const noexcept { return cfg_.mode != mtp::MtpMode::Off; }
    const SpecStats& stats() const noexcept { return stats_; }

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
    // logits at consecutive positions.
    bool propose(SpecLane& lane, uint32_t depth, std::vector<BatchRow>& rows, std::string& err) {
        lane.drafts.clear();
        lane.q_rows.clear();
        lane.sampled_picks.clear();
        if (depth > 0u && !draft_.draft(lane.slot, lane.position, lane.anchor, depth, lane.drafts, err)) return false;
        if (lane.drafts.size() > depth) lane.drafts.resize(depth);
        lane.first_row = rows.size();
        rows.push_back(BatchRow{lane.slot, lane.position, lane.anchor, true});
        for (size_t i = 0; i < lane.drafts.size(); ++i) {
            rows.push_back(BatchRow{lane.slot, lane.position + int32_t(i + 1u), lane.drafts[i], true});
        }
        return true;
    }

    // Batched multi-slot propose: runs all requesting lanes in one DraftSource::draft_batch call.
    bool propose_batch(std::vector<SpecLane>& lanes, const std::vector<size_t>& draft_indices,
                       const std::vector<DraftReq>& reqs, std::vector<BatchRow>& rows, std::string& err) {
        std::vector<DraftOut> outs;
        if (!reqs.empty() && !draft_.draft_batch(reqs, outs, err)) return false;
        if (outs.size() != reqs.size()) return (err = "draft_batch returned mismatched output count", false);
        std::vector<int32_t> lane_to_req(lanes.size(), -1);
        for (size_t i = 0u; i < draft_indices.size(); ++i) {
            lane_to_req[draft_indices[i]] = static_cast<int32_t>(i);
        }
        for (size_t li = 0u; li < lanes.size(); ++li) {
            SpecLane& lane = lanes[li];
            lane.drafts.clear();
            lane.q_rows.clear();
            lane.sampled_picks.clear();
            const int32_t ri = lane_to_req[li];
            if (ri >= 0) {
                DraftOut& o = outs[size_t(ri)];
                const uint32_t cap = reqs[size_t(ri)].depth;
                if (o.tokens.size() > cap) {
                    o.tokens.resize(cap);
                    if (o.q_rows.size() > cap) o.q_rows.resize(cap);
                }
                lane.drafts = std::move(o.tokens);
                lane.q_rows = std::move(o.q_rows);
                const bool is_greedy = reqs[size_t(ri)].shape.greedy();
                lane.first_row = rows.size();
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
        const mtp::VerifyResult v = mtp::verify_draft_greedy_rows(lane.drafts, logits, lane.first_row, uint32_t(vocab));
        if (v.bonus_token < 0) return (err = "verify of slot " + std::to_string(lane.slot) + ": non-finite logits", false);
        lane.accepted = v.num_accepted;
        stats_.drafted += lane.drafts.size();
        stats_.accepted += v.num_accepted;
        stats_.verifies += 1u;
        return true;
    }

    // Zero-gather greedy verify using per-rank pre-reduced argmax token IDs.
    bool accept_greedy(SpecLane& lane, const std::vector<int32_t>& greedy_tokens, std::string& err) {
        const size_t rows = lane.drafts.size() + 1u;
        if (lane.first_row + rows > greedy_tokens.size()) {
            return (err = "verify of slot " + std::to_string(lane.slot) + ": rows past the step's greedy tokens", false);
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
        stats_.drafted += lane.drafts.size();
        stats_.accepted += accepted;
        stats_.verifies += 1u;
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
        auto make_pick = [](int32_t tok, const banz::spec::SparseDist& p) noexcept {
            const double pr = p.prob_of(tok);
            const double lp = pr > 0.0 ? std::log(pr) : -std::numeric_limits<double>::infinity();
            return Pick{tok, pr, lp};
        };
        for (uint32_t i = 0u; i < res.kept; ++i) {
            lane.sampled_picks.push_back(make_pick(lane.drafts[i], p_rows[i]));
        }
        lane.sampled_picks.push_back(make_pick(res.next, p_rows[res.kept]));
        stats_.drafted += lane.drafts.size();
        stats_.accepted += res.kept;
        stats_.verifies += 1u;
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
        auto make_pick = [](int32_t tok, const banz::spec::SparseDist& p) noexcept {
            const double pr = p.prob_of(tok);
            const double lp = pr > 0.0 ? std::log(pr) : -std::numeric_limits<double>::infinity();
            return Pick{tok, pr, lp};
        };
        for (uint32_t i = 0u; i < res.kept; ++i) {
            lane.sampled_picks.push_back(make_pick(lane.drafts[i], p_rows[i]));
        }
        lane.sampled_picks.push_back(make_pick(res.next, p_rows[res.kept]));
        stats_.drafted += lane.drafts.size();
        stats_.accepted += res.kept;
        stats_.verifies += 1u;
        return true;
    }

    // After the lane's tokens were emitted and `tail` holds its kept fed tokens: the rejected rows taken back, then
    // the kept rows committed to the drafter.
    bool settle(const SpecLane& lane, const FedTail& tail, std::string& err) {
        const bool rejected = lane.accepted < lane.drafts.size();
        if (rejected && !stepper_.rollback_slot(lane.slot, tail.tokens, tail.fed, err)) return false;
        return draft_.commit(lane.slot, lane.position, lane.accepted + 1u, err);
    }

    // Batched multi-slot settle: rolls back rejected slots and runs ONE DraftSource::commit_batch call.
    bool settle_batch(const std::vector<std::pair<const SpecLane*, const FedTail*>>& settled, std::string& err) {
        if (settled.empty()) return true;
        std::vector<CommitReq> creqs;
        creqs.reserve(settled.size());
        for (const auto& [lane, tail] : settled) {
            const bool rejected = lane->accepted < lane->drafts.size();
            if (rejected && !stepper_.rollback_slot(lane->slot, tail->tokens, tail->fed, err)) return false;
            creqs.push_back(CommitReq{lane->slot, lane->position, lane->accepted + 1u});
        }
        return draft_.commit_batch(creqs, err);
    }

    // One slot's verify step (protocol v1): propose, step_batch, accept, `tail` advanced over the kept tokens, settle.
    // `logits` gets every row's logits.
    bool verify(SpecLane& lane, uint32_t depth, FedTail& tail, std::vector<std::vector<float>>& logits,
                std::string& err) {
        std::vector<BatchRow> rows;
        if (!propose(lane, depth, rows, err) || !stepper_.step_batch(rows, 0u, false, logits, err) ||
            !accept(lane, logits, err)) {
            return false;
        }
        tail.push(lane.anchor);
        for (uint32_t i = 0; i < lane.accepted; ++i) tail.push(lane.drafts[i]);
        return settle(lane, tail, err);
    }

    // One slot's sampled verify step (protocol v1, temperature > 0).
    bool verify_sampled(SpecLane& lane, uint32_t depth, const p3::SamplingParams& sp,
                        const banz::spec::DrawKey& key, uint64_t base_pos, FedTail& tail,
                        std::vector<std::vector<float>>& logits, std::string& err) {
        std::vector<SpecLane>       lanes{lane};
        std::vector<BatchRow>       brows;
        const std::vector<DraftReq> dreqs = {
            DraftReq{lane.slot, lane.position, lane.anchor, depth, to_sample_shape(sp), key, base_pos}};
        if (!propose_batch(lanes, {0u}, dreqs, brows, err) ||
            !stepper_.step_batch(brows, 0u, false, logits, err)) {
            return false;
        }
        lane = std::move(lanes[0]);
        if (lane.drafts.empty()) {
            tail.push(lane.anchor);
            return true;
        }
        if (!accept_sampled(lane, logits, sp, key, base_pos, err)) return false;
        tail.push(lane.anchor);
        for (uint32_t i = 0; i < lane.accepted; ++i) tail.push(lane.drafts[i]);
        return settle(lane, tail, err);
    }

private:
    BatchStepper&      stepper_;
    DraftSource&       draft_;
    mtp::MtpConfig     cfg_;
    SpecStats          stats_{};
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

// The runner's ready line: exact protocol v1 frame when `max_slots == 1 && !proto_v2`,
// otherwise protocol v2 announcing `max_slots` and continuous-batching capabilities.
inline std::string format_ready(uint32_t tp, uint32_t max_slots = 1u, bool proto_v2 = false) {
    const uint32_t slots = sched::clamp_slots(max_slots);
    const bool     v2    = proto_v2 || slots > 1u;
    std::string    out   = std::string("{\"event\":\"ready\",\"model\":\"") + kModelName +
                      "\",\"tp\":" + std::to_string(tp) + ",\"protocol_version\":" + (v2 ? "2" : "1") +
                      ",\"max_slots\":" + std::to_string(slots);
    if (v2) {
        const char* cb = slots > 1u ? "true" : "false";
        out += std::string(",\"continuous_batching\":") + cb +
               ",\"chunked_prefill\":true,\"prefix_checkpoints\":false,\"queued_progress\":" + cb;
    }
    out += "}";
    return out;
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

// Commands from the server: pings answered at once, cancels recorded in a bounded set,
// generate (and enqueue when allow_v2 is true) queued in order, shutdown or EOF closing it.
class Inbox {
public:
    explicit Inbox(Wire& wire, bool allow_v2 = false) : wire_(wire), allow_v2_(allow_v2) {}

    void line(std::string_view raw) {
        if (raw.find_first_not_of(" \t\r\n") == std::string_view::npos) return;
        p3::StdioCmd cmd{};
        std::string  err;
        if (!p3::parse_stdio_jsonl_line(without_effort(raw), cmd, &err)) {
            if (cmd.id != 0ULL) {
                wire_.put(p3::format_error_jsonl(cmd.id, err, cmd.gen.is_v2_enqueue));
            } else {
                wire_.put(p3::format_cmd_error_jsonl(err, cmd.cmd_seq, cmd.has_cmd_seq, false));
            }
            return;
        }
        take(cmd);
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
        out = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }

    bool try_next(p3::StdioGenerateReq& out) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (closed_.load() || queue_.empty()) return false;
        out = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }

    // Blocks only when `has_active` is false; returns false once closed.
    bool wait_activity(bool has_active) {
        if (has_active) return !closed_.load();
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return closed_.load() || !queue_.empty() || !cancel_events_.empty(); });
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

    void clear_cancel(uint64_t id) {
        const std::lock_guard<std::mutex> lock(mu_);
        cancels_.erase(id);
    }

private:
    void take(p3::StdioCmd& cmd) {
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
            return wire_.put(p3::format_cmd_error_jsonl("prefix checkpoints not enabled", cmd.cmd_seq, cmd.has_cmd_seq));
        }
        if (cmd.kind == K::Enqueue && !allow_v2_) {
            return wire_.put(p3::format_cmd_error_jsonl("the 1214 runner serves protocol v1", cmd.cmd_seq, cmd.has_cmd_seq));
        }
        if (cmd.kind != K::Generate && cmd.kind != K::Enqueue) {
            const char* msg = allow_v2_ ? "unsupported command" : "the 1214 runner serves protocol v1";
            return wire_.put(p3::format_cmd_error_jsonl(msg, cmd.cmd_seq, cmd.has_cmd_seq));
        }
        const std::lock_guard<std::mutex> lock(mu_);
        queue_.push_back(std::move(cmd.gen));
        cv_.notify_all();
    }

    Wire&                            wire_;
    bool                             allow_v2_ = false;
    mutable std::mutex               mu_;
    std::condition_variable          cv_;
    std::deque<p3::StdioGenerateReq> queue_;
    p3::BoundedCancelSet             cancels_{4096u};
    std::deque<uint64_t>             cancel_events_;
    std::atomic<bool>                closed_{false};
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
        const int32_t  anchor = picks.back().token;
        const uint32_t depth  = spec_->depth(1u, draft_room(req, q), req.sampling);
        picks.clear();
        if (depth == 0u) {
            if (!stepper_.step(q, anchor, true, logits, err)) return false;
            tail.push(anchor);
            picks.push_back(sample(logits, req.sampling, stats_.output_tokens));
            return true;
        }
        SpecLane                        lane{0u, q, anchor, {}, 0u, 0u, {}, {}};
        std::vector<std::vector<float>> rows;
        if (req.sampling.temperature > 1e-6f) {
            const banz::spec::DrawKey key = make_draw_key(req.id, req.sampling);
            if (!spec_->verify_sampled(lane, depth, req.sampling, key, stats_.output_tokens, tail, rows, err)) {
                return false;
            }
            if (lane.drafts.empty()) {
                picks.push_back(sample(rows[0], req.sampling, stats_.output_tokens));
            } else {
                picks = std::move(lane.sampled_picks);
            }
            return true;
        }
        if (!spec_->verify(lane, depth, tail, rows, err)) return false;
        for (uint32_t i = 0; i <= lane.accepted; ++i) {
            picks.push_back(sample(rows[i], req.sampling, stats_.output_tokens + i));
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
          last_hb_(Clock::now()) {}

    void     set_queued_heartbeat_ms(uint32_t ms) noexcept { hb_interval_ms_ = ms; }
    void     set_prefill_batch_size(uint32_t max_rows) noexcept { prefill_batch_size_ = max_rows; }
    uint32_t prefill_batch_size() const noexcept { return prefill_batch_size_; }
    void     set_max_batch_rows(uint32_t max_rows) noexcept { max_batch_rows_ = max_rows; }
    uint32_t max_batch_rows() const noexcept { return max_batch_rows_; }
    void set_on_complete(std::function<void()> cb) { on_complete_ = std::move(cb); }
    // DSpark verify for greedy decode slots (nullptr: off, every step exactly as before).
    void set_speculation(SpecDecoder* spec) noexcept { spec_ = spec; }
    void set_on_timing(std::function<void(const RequestTiming&)> cb) { on_timing_ = std::move(cb); }

    bool run() {
        while (inbox_.wait_activity(!sched_.empty() || !pending_.empty())) {
            if (!tick()) return false;
        }
        return true;
    }

    // Executes one scheduler iteration (cancel handling, admission, one interleaved batch step).
    bool tick() {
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
        const sched::StepPlan plan = sched_.plan_step(reserved_dec, max_batch_rows_);
        last_plan_                 = plan;
        if (plan.empty()) {
            emit_queued_heartbeats(false);
            return true;
        }
        std::string err;
        if (!reset_new_prefills(plan, err)) return fail_all(err);
        std::vector<BatchRow>           rows;
        std::vector<size_t>             pf_logit_idx;
        if (!build_rows(plan, rows, pf_logit_idx, err)) return fail_all(err);
        std::vector<std::vector<float>> logits;
        std::vector<int32_t>            greedy_tokens;
        std::vector<TopkRow>            topk_rows;
        if (!dispatch_batch(plan, rows, logits, greedy_tokens, topk_rows, err)) return fail_all(err);
        if (!apply_decode_outputs(rows, logits, greedy_tokens, topk_rows)) return false;
        if (!apply_prefill_outputs(plan, rows, logits, greedy_tokens, pf_logit_idx)) return false;
        emit_queued_heartbeats(false);
        ++steps_;
        return true;
    }

    const sched::BatchScheduler& scheduler() const noexcept { return sched_; }
    const sched::StepPlan&       last_plan() const noexcept { return last_plan_; }
    size_t                       pending_count() const noexcept { return pending_.size(); }
    uint64_t                     steps() const noexcept { return steps_; }
    uint64_t                     completed() const noexcept { return completed_; }

private:
    struct ActiveReq {
        p3::StdioGenerateReq req{};
        p3::StdioStats       stats{};
        Clock::time_point    start{};
        Clock::time_point    prefill_end{};
        bool                 prefill_done  = false;
        bool                 thinking      = false;
        int32_t              pending_token = -1;
        bool                 v2_frame      = false;
        FedTail              tail{};  // kept only with speculation on
    };

    void emit_cancel(uint64_t id, bool v2, bool thinking, const p3::StdioStats& st) {
        if (v2) {
            wire_.put(p3::format_cancelled_jsonl(id));
        } else {
            wire_.put(p3::format_terminal_jsonl(id, std::nullopt, thinking, "cancelled", st, "", false));
        }
    }

    void process_cancels() {
        for (const uint64_t id : inbox_.drain_cancels()) {
            if (cancel_pending(id) || cancel_active(id)) inbox_.clear_cancel(id);
        }
    }

    bool cancel_pending(uint64_t id) {
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
            if (it->id != id) continue;
            p3::StdioStats st{};
            st.prompt_tokens = it->prompt_ids.size();
            emit_cancel(it->id, it->is_v2_enqueue, false, st);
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
        slot_tokens_[sid].clear();
        slot_needs_resume_[sid] = false;
        slot_cached_prompt_len_[sid] = 0u;
        slot_prompt_end_logits_[sid].clear();
        active_[sid] = ActiveReq{};
        sched_.release(sid);
        return true;
    }

    bool admit_pending() {
        p3::StdioGenerateReq incoming;
        bool                 had_incoming = false;
        while (inbox_.try_next(incoming)) {
            pending_.push_back(std::move(incoming));
            had_incoming = true;
        }
        bool blocked_new = false;
        while (!pending_.empty()) {
            p3::StdioGenerateReq& r = pending_.front();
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
            if (sched_.free_count() == 0u) {
                blocked_new = had_incoming;
                break;
            }
            p3::StdioGenerateReq moved = std::move(r);
            pending_.pop_front();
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
        while (i < lim && a[i] == b[i]) ++i;
        return static_cast<uint32_t>(i);
    }

    bool admit_one(p3::StdioGenerateReq req) {
        int32_t  affinity   = req.slot_affinity;
        uint32_t resume_pos = 0u;
        uint32_t best_trunc = 0u;
        bool     exact_hit  = false;
        const uint32_t trunc_room = stepper_.max_prefix_truncate_room();
        const uint32_t plen       = static_cast<uint32_t>(req.prompt_ids.size());
        if (prefix_reuse_on() && trunc_room > 0u && plen > 64u) {
            constexpr uint32_t kMinPrefixReuse = 64u;
            int32_t  best_sid = -1;
            uint32_t best_lcp = 0u;
            bool     best_exact = false;
            const uint32_t max_lcp = plen - 1u;
            for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
                if (sched_.slot(i).state != sched::SlotState::kFree) continue;
                const std::vector<int32_t>& cached = slot_tokens_[i];
                if (cached.size() < kMinPrefixReuse) continue;
                const uint32_t prev_n  = static_cast<uint32_t>(cached.size());
                const uint32_t raw_lcp = common_prefix_len(cached, req.prompt_ids);
                if (raw_lcp >= plen && slot_cached_prompt_len_[i] == plen && !slot_prompt_end_logits_[i].empty()) {
                    const uint32_t trunc = prev_n - plen;
                    if (trunc <= trunc_room) {
                        if (!best_exact || plen > best_lcp ||
                            (plen == best_lcp && static_cast<int32_t>(i) == req.slot_affinity)) {
                            best_exact = true;
                            best_lcp   = plen;
                            best_sid   = static_cast<int32_t>(i);
                            best_trunc = trunc;
                        }
                        continue;
                    }
                }
                if (best_exact) continue;
                uint32_t lcp = raw_lcp > max_lcp ? max_lcp : raw_lcp;
                lcp &= ~1u; // align even for ratio=2 compressor groups (bit-exact tails)
                if (lcp < kMinPrefixReuse) continue;
                const uint32_t trunc = prev_n - lcp;
                if (trunc > trunc_room) continue;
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
        uint32_t                 sid = 0u;
        const sched::AdmitStatus st  = sched_.admit(req.id, plen, req.max_tokens,
                                                   req.prefill_budget_tokens, affinity, &sid, resume_pos);
        if (st != sched::AdmitStatus::kOk) {
            wire_.put(p3::format_error_jsonl(req.id, "request admission rejected", req.is_v2_enqueue));
            return true;
        }
        if (resume_pos > 0u) {
            const bool truncated        = resume_pos < slot_tokens_[sid].size();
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
        }
        ActiveReq ar{};
        ar.v2_frame             = req.is_v2_enqueue;
        ar.start                = Clock::now();
        ar.stats.prompt_tokens  = req.prompt_ids.size();
        ar.stats.free_hbm_bytes = stepper_.free_hbm_bytes();
        ar.stats.free_hbm_gib   = double(ar.stats.free_hbm_bytes) / double(1ull << 30);
        ar.stats.slot_id        = int32_t(sid);
        ar.thinking             = req.prompt_ids.back() == kThinkOpen;
        ar.req                  = std::move(req);
        active_[sid]            = std::move(ar);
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

    bool reset_new_prefills(const sched::StepPlan& plan, std::string& err) {
        for (const sched::ScheduledPrefill& pf : plan.prefills) {
            if (pf.needs_reset) {
                slot_tokens_[pf.slot_id].clear();
                slot_needs_resume_[pf.slot_id]      = false;
                slot_cached_prompt_len_[pf.slot_id] = 0u;
                slot_prompt_end_logits_[pf.slot_id].clear();
                if (!stepper_.reset_slot(pf.slot_id, err)) return false;
            } else if (slot_needs_resume_[pf.slot_id]) {
                const std::vector<int32_t>& toks = slot_tokens_[pf.slot_id];
                const size_t keep = std::min(toks.size(), kTailTokens);
                std::span<const int32_t> tail(toks.data() + (toks.size() - keep), keep);
                if (!stepper_.resume_slot(pf.slot_id, tail, toks.size(), slot_resume_clear_mtp_[pf.slot_id], err)) {
                    return false;
                }
                slot_needs_resume_[pf.slot_id]     = false;
                slot_resume_clear_mtp_[pf.slot_id] = false;
            }
        }
        for (const sched::ScheduledDecode& dec : plan.decodes) {
            if (slot_needs_resume_[dec.slot_id]) {
                const std::vector<int32_t>& toks = slot_tokens_[dec.slot_id];
                const size_t keep = std::min(toks.size(), kTailTokens);
                std::span<const int32_t> tail(toks.data() + (toks.size() - keep), keep);
                if (!stepper_.resume_slot(dec.slot_id, tail, toks.size(), slot_resume_clear_mtp_[dec.slot_id], err)) {
                    return false;
                }
                slot_needs_resume_[dec.slot_id]     = false;
                slot_resume_clear_mtp_[dec.slot_id] = false;
            }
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
        std::vector<size_t>   draft_indices;
        std::vector<DraftReq> draft_reqs;
        lanes_.reserve(active);
        draft_indices.reserve(active);
        draft_reqs.reserve(active);
        for (const sched::ScheduledDecode& d : plan.decodes) {
            const ActiveReq& ar = active_[d.slot_id];
            SpecLane         lane{d.slot_id, d.position, ar.pending_token, {}, rows.size(), 0u, {}, {}};
            const uint32_t   room = (spec_ == nullptr || skip_mtp_for_prefill) ? 0u : draft_room(d.slot_id, d.position);
            const uint32_t   depth =
                (spec_ == nullptr || skip_mtp_for_prefill) ? 0u : spec_->depth(active, room, ar.req.sampling);
            const bool       is_greedy = !(ar.req.sampling.temperature > 1e-6f);
            const size_t     li        = lanes_.size();
            lanes_.push_back(std::move(lane));
            if (depth == 0u) {
                lanes_[li].first_row = rows.size();
                rows.push_back(BatchRow{d.slot_id, d.position, ar.pending_token, false, is_greedy, !is_greedy});
            } else {
                draft_indices.push_back(li);
                draft_reqs.push_back(DraftReq{d.slot_id, d.position, ar.pending_token, depth,
                                              to_sample_shape(ar.req.sampling),
                                              make_draw_key(ar.req.id, ar.req.sampling), ar.stats.output_tokens});
            }
        }
        if (!draft_reqs.empty() && !spec_->propose_batch(lanes_, draft_indices, draft_reqs, rows, err)) return false;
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
            const bool need_full_if_want      = (ar.req.sampling.temperature > 1e-6f) || prefix_reuse_on();
            const uint64_t prompt_len         = static_cast<uint64_t>(ar.req.prompt_ids.size());
            constexpr uint64_t kMtpTapKeep    = 160ULL;
            for (uint32_t k = 0u; k < pf.chunk_len; ++k) {
                const uint32_t off         = pf.start_offset + k;
                const bool     want        = pf.is_final_chunk && (k + 1u == pf.chunk_len);
                const bool     need_full   = want && need_full_if_want;
                const bool     need_greedy = want && !need_full;
                const bool     need_tap    = (uint64_t(off) + kMtpTapKeep >= prompt_len);
                if (want) pf_logit_idx[i] = rows.size();
                rows.push_back(
                    BatchRow{pf.slot_id, int32_t(off), ar.req.prompt_ids[off], need_full, need_greedy, false, need_tap});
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
        const size_t n_pf = rows.size() - n_dec;
        if (prefill_batch_size_ == 0u || n_pf <= size_t(prefill_batch_size_)) {
            return stepper_.step_batch_reduced(rows, plan.padded_decode_bucket, plan.zos.zero_overhead_sync,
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
            const int32_t tok = i == 0u ? lane.anchor : lane.drafts[i - 1u];
            sched_.commit_decode(sid);
            slot_tokens_[sid].push_back(tok);
            if (spec_ != nullptr) active_[sid].tail.push(tok);
            bool ok = false;
            if (use_greedy) {
                ok = handle_sampled_greedy(sid, greedy_tokens[lane.first_row + i]);
            } else if (!lane.sampled_picks.empty()) {
                ok = handle_sampled_pick(sid, lane.sampled_picks[i]);
            } else if (use_topk) {
                ok = handle_sampled_topk(sid, topk_rows[lane.first_row + i]);
            } else {
                ok = handle_sampled(sid, logits[lane.first_row + i]);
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
                slot_tokens_[pf.slot_id].insert(
                    slot_tokens_[pf.slot_id].end(),
                    ar.req.prompt_ids.begin() + std::ptrdiff_t(pf.start_offset),
                    ar.req.prompt_ids.begin() + std::ptrdiff_t(done));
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
        record_token_timing(ar.stats, ar.start);
        const bool was = ar.thinking;
        ar.thinking    = k.token == kThinkOpen || (ar.thinking && k.token != kThinkClose);
        const sched::FinishKind fk = sched_.record_token(sid, k.token == kEosId);
        if (fk == sched::FinishKind::kStop) {
            wire_.put(p3::format_terminal_jsonl(ar.req.id, std::nullopt, was, "stop", ar.stats, "", ar.v2_frame));
            release_slot(sid, true);
            return true;
        }
        if (fk == sched::FinishKind::kLength) {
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
            slot_tokens_[sid].clear();
            slot_cached_prompt_len_[sid] = 0u;
            slot_prompt_end_logits_[sid].clear();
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
            slot_tokens_[sid].clear();
            slot_cached_prompt_len_[sid] = 0u;
            slot_prompt_end_logits_[sid].clear();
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
            slot_tokens_[sid].clear();
            slot_cached_prompt_len_[sid] = 0u;
            slot_prompt_end_logits_[sid].clear();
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
            slot_tokens_[sid].clear();
            slot_cached_prompt_len_[sid] = 0u;
            slot_prompt_end_logits_[sid].clear();
            release_slot(sid, false);
            return true;
        }
        const Pick k = sample_from_topk(tr, ar.req.sampling, ar.stats.output_tokens);
        return handle_pick(sid, k);
    }

    void release_slot(uint32_t sid, bool count_done) {
        if (count_done && on_timing_) {
            const ActiveReq& ar  = active_[sid];
            const auto       now = Clock::now();
            const double     pms = ar.prefill_done ? elapsed_ms(ar.start, ar.prefill_end) : elapsed_ms(ar.start, now);
            const double     dms = ar.prefill_done ? elapsed_ms(ar.prefill_end, now) : 0.0;
            on_timing_(RequestTiming{ar.req.id, pms, dms, ar.stats.step_ms});
        }
        active_[sid] = ActiveReq{};
        sched_.release(sid);
        if (count_done) {
            ++completed_;
            if (on_complete_) on_complete_();
        }
    }

    void emit_queued_heartbeats(bool force) {
        bool has_waiting_prefill = false;
        if (pending_.empty()) {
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
        for (const p3::StdioGenerateReq& r : pending_) {
            if (r.is_v2_enqueue) wire_.put(p3::format_progress_v2_jsonl(r.id, 0u, true));
        }
    }

    bool fail_all(const std::string& err) {
        const std::string msg = "the 1214 runner's step failed: " + err;
        for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
            slot_tokens_[sid].clear();
            slot_needs_resume_[sid]      = false;
            slot_cached_prompt_len_[sid] = 0u;
            slot_prompt_end_logits_[sid].clear();
            if (sched_.slot(sid).state == sched::SlotState::kFree) continue;
            wire_.put(p3::format_error_jsonl(active_[sid].req.id, msg, active_[sid].v2_frame));
            release_slot(sid, false);
        }
        while (!pending_.empty()) {
            wire_.put(p3::format_error_jsonl(pending_.front().id, msg, pending_.front().is_v2_enqueue));
            pending_.pop_front();
        }
        return false;
    }

    BatchStepper&                    stepper_;
    Wire&                            wire_;
    Inbox&                           inbox_;
    size_t                           vocab_;
    sched::BatchScheduler            sched_;
    std::vector<ActiveReq>           active_;
    std::vector<std::vector<int32_t>> slot_tokens_;
    std::vector<bool>                slot_needs_resume_;
    std::vector<bool>                slot_resume_clear_mtp_;
    std::vector<uint32_t>            slot_cached_prompt_len_;
    std::vector<std::vector<float>>  slot_prompt_end_logits_;
    uint64_t                         prefix_reuse_hits_   = 0u;
    uint64_t                         prefix_reuse_tokens_ = 0u;
    std::deque<p3::StdioGenerateReq> pending_;
    sched::StepPlan                  last_plan_{};
    Clock::time_point                last_hb_{};
    uint32_t                         hb_interval_ms_     = 2000u;
    uint32_t                         prefill_batch_size_ = 0u;
    uint32_t                         max_batch_rows_     = 0u;
    uint64_t                         steps_          = 0u;
    uint64_t                         completed_      = 0u;
    std::function<void()>                         on_complete_;
    std::function<void(const RequestTiming&)>     on_timing_;
    SpecDecoder*                                  spec_ = nullptr;
    std::vector<SpecLane>                         lanes_;  // this step's decode slots (decode_rows)
};

} // namespace banz::dsv41::serve


