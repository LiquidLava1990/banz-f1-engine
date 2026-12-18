// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room On-Device BF16 Penalty Masking Host Helper
// (`tools/banz_device_penalty.hpp`).
//
// Companion C++20 header for `tpc_kernels/banz_apply_penalties_bf16.c`
// (`banz_apply_penalties_bf16.o`), designed to execute strictly BEFORE `banz_topk64_bf16.o`
// so penalized requests stay on the 24-TPC on-device Top-64 path (384 B/row D2H) instead of
// falling back to full-vocab PCIe D2H (496.6 KiB/row Qwen4 / 309.8 KiB/row GLM-5.3)!
//
// Provides:
//   - Compact per-slot recent-token deduplicator & window packer (`pack_recent_tokens_window`,
//     `pack_from_dense_counts`, `SlotPenaltyTracker`, `pack_penalty_batch`) producing flat
//     `(token_ids[B, K_pen], counts[B, K_pen])` tables (a few KiB H2D total).
//   - Cache-line-safe Direct-SCAL TPC launch descriptor builders (`make_apply_penalties_params`,
//     `make_apply_penalties_perslot_params`) + fail-closed validator
//     (`validate_apply_penalties_params`) supporting both TP1 (`vocab_offset = 0`) and
//     TP-sharded vocabularies (`vocab_offset = geom.vocab_base`), and both uniform and
//     heterogeneous continuous-batching per-slot penalties.
//   - Exact CPU kernel simulator (`simulate_apply_penalties_bf16`) and independent full-vocab
//     host reference oracle (`apply_penalties_host_reference_bf16`) matching both
//     `banz_glm53_p3_helpers.hpp` and `banz_qwen4_p3_helpers.hpp` penalty semantics.

#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace banz_penalty {

inline constexpr uint32_t kPenaltyTensorCount = 4u;
inline constexpr uint32_t kPenaltySrfCount    = 9u;
inline constexpr uint32_t kDefaultNumTpcs     = 24u;
inline constexpr uint32_t kCacheLineBf16Elems = 128u; // 256 B Gaudi 2 HBM cache line
inline constexpr uint32_t kDefaultMaxKPen        = 1024u;
inline constexpr uint32_t kDefaultDynamicMaxKPen = 8192u; // 64 KiB/slot H2D cap before clean host fallback
inline constexpr uint32_t kHardMaxKPen           = 65536u;
inline constexpr int32_t  kPadTokenId         = -1;

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // qNaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline bool bf16_is_finite(uint16_t bits) noexcept {
    return (bits & 0x7F80u) != 0x7F80u;
}

inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline ge::BlockTpcTensor make_tpc_nd(uint64_t dev_va,
                                      ge::TpcTensorDataType dt,
                                      uint32_t last_dim,
                                      const std::array<uint32_t, 5>& sizes,
                                      const std::array<uint32_t, 5>& strides,
                                      bool bypass_l0 = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu)
                     | (0x1Fu << 8)
                     | ((last_dim & 0x7u) << 16)
                     | (bypass_l0 ? (1u << 25) : 0u);
    t.dim_0_size = sizes[0]; t.dim_0_stride = strides[0];
    t.dim_1_size = sizes[1]; t.dim_1_stride = strides[1];
    t.dim_2_size = sizes[2]; t.dim_2_stride = strides[2];
    t.dim_3_size = sizes[3]; t.dim_3_stride = strides[3];
    t.dim_4_size = sizes[4]; t.dim_4_stride = strides[4];
    return t;
}

struct SanitizedPenaltyParams {
    float rep     = 1.0f; // > 0, finite (1.0f disables)
    float inv_rep = 1.0f; // precomputed 1.0f / rep (zero div/LUT in TPC-C)
    float freq    = 0.0f; // finite (0.0f disables)
    float pres    = 0.0f; // finite (0.0f disables)
    bool  valid   = true; // false on non-finite/non-positive rep or freq/pres scale overflow (P2-17 fail-closed)

    bool active() const noexcept {
        return valid && ((rep != 1.0f) || (freq != 0.0f) || (pres != 0.0f));
    }

    bool bitwise_equal(const SanitizedPenaltyParams& o) const noexcept {
        return valid == o.valid &&
               f32_to_u32(rep) == f32_to_u32(o.rep) &&
               f32_to_u32(inv_rep) == f32_to_u32(o.inv_rep) &&
               f32_to_u32(freq) == f32_to_u32(o.freq) &&
               f32_to_u32(pres) == f32_to_u32(o.pres);
    }
};

struct PenaltyParams {
    float repetition_penalty = 1.0f; // 1.0 disables (CTRL)
    float frequency_penalty  = 0.0f; // 0.0 disables (OpenAI)
    float presence_penalty   = 0.0f; // 0.0 disables (OpenAI)

    bool has_penalties() const noexcept {
        const auto sp = sanitize();
        return !sp.valid || sp.active();
    }

    // Sanitize parameters and precompute `inv_rep = 1.0f / rep`.
    // Optional `logit_scale > 0` supports unscaled FP8 LM-head logits (`val_true = raw * scale`):
    // repetition penalty is scale-invariant, while additive freq/pres scale by `1.0f / logit_scale`.
    // [internal W16 P2-17] Fail-closed: any non-finite/non-positive rep or scale-division overflow
    // sets `out.valid = false` instead of silently zeroing the penalty!
    SanitizedPenaltyParams sanitize(float logit_scale = 1.0f) const noexcept {
        SanitizedPenaltyParams out{};
        if (!std::isfinite(repetition_penalty) || !(repetition_penalty > 0.0f)) {
            out.valid = false;
            return out;
        }
        const float inv = 1.0f / repetition_penalty;
        if (!std::isfinite(inv) || !(inv > 0.0f)) {
            out.valid = false;
            return out;
        }
        out.rep     = repetition_penalty;
        out.inv_rep = inv;

        if (!std::isfinite(frequency_penalty) || !std::isfinite(presence_penalty)) {
            out.valid = false;
            return out;
        }
        const bool has_add = (frequency_penalty != 0.0f) || (presence_penalty != 0.0f);
        float inv_scale = 1.0f;
        if (has_add && logit_scale != 1.0f) {
            if (!std::isfinite(logit_scale) || !(logit_scale > 0.0f)) {
                out.valid = false;
                return out;
            }
            inv_scale = 1.0f / logit_scale;
            if (!std::isfinite(inv_scale) || !(inv_scale > 0.0f)) {
                out.valid = false;
                return out;
            }
        }
        const float f = (frequency_penalty != 0.0f) ? (frequency_penalty * inv_scale) : 0.0f;
        const float p = (presence_penalty  != 0.0f) ? (presence_penalty  * inv_scale) : 0.0f;
        if (!std::isfinite(f) || !std::isfinite(p)) {
            out.valid = false;
            return out;
        }
        out.freq = (f == 0.0f) ? 0.0f : f;
        out.pres = (p == 0.0f) ? 0.0f : p;
        return out;
    }
};

struct PackedPenaltyRowStats {
    uint32_t num_unique  = 0u;
    uint32_t ignored_oob = 0u;
    bool     truncated   = false;
};

namespace detail {

// Fast power-of-two open-addressing hash map for zero-churn deduplication.
struct DedupTableScratch {
    std::vector<int32_t>  keys;  // -1 = empty
    std::vector<uint32_t> slots; // index into out_ids/out_counts
    uint32_t              mask = 0u;

    void reset(uint32_t max_entries) {
        uint32_t cap = 16u;
        const uint32_t need = std::max(8u, max_entries * 2u);
        while (cap < need && cap < (1u << 22)) cap <<= 1u;
        keys.assign(cap, -1);
        slots.assign(cap, 0u);
        mask = cap - 1u;
    }

    static inline uint32_t hash_tid(int32_t tid) noexcept {
        uint32_t x = static_cast<uint32_t>(tid);
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        x ^= x >> 16;
        return x;
    }

    // Returns index in [0, num_unique) if present, or -1 if absent.
    int32_t find(int32_t tid) const noexcept {
        uint32_t pos = hash_tid(tid) & mask;
        while (true) {
            const int32_t k = keys[pos];
            if (k == tid) return static_cast<int32_t>(slots[pos]);
            if (k < 0) return -1;
            pos = (pos + 1u) & mask;
        }
    }

    // Inserts `tid -> slot_idx` (caller guarantees `tid >= 0` is not present & load < 0.5).
    void insert(int32_t tid, uint32_t slot_idx) noexcept {
        uint32_t pos = hash_tid(tid) & mask;
        while (keys[pos] >= 0) {
            pos = (pos + 1u) & mask;
        }
        keys[pos]  = tid;
        slots[pos] = slot_idx;
    }
};

} // namespace detail

// Deduplicate a slot's recent token window `recent_tokens[0..num_tokens)` into compact
// `(out_ids[0..k_pen), out_counts[0..k_pen))`.
//
// Window truncation semantics:
//   - Scans backwards from the most recent token (`num_tokens - 1` down to `0`).
//   - If total unique valid tokens <= `k_pen`: 100% exact counts for every unique token.
//   - If unique valid tokens > `k_pen`: retains the `k_pen` MOST RECENT unique valid tokens
//     along with their exact total occurrence counts across the entire window, and sets
//     `stats->truncated = true`.
//   - Invalid / OOB tokens (`tid < 0` or `tid >= vocab_size`) are skipped cleanly.
//   - Unused entries `[num_unique .. k_pen)` are padded with `out_ids = -1, out_counts = 0`.
inline uint32_t pack_recent_tokens_window(const int32_t* recent_tokens,
                                          size_t num_tokens,
                                          uint32_t k_pen,
                                          uint32_t vocab_size,
                                          int32_t* out_ids,
                                          int32_t* out_counts,
                                          PackedPenaltyRowStats* stats = nullptr) {
    PackedPenaltyRowStats st{};
    if (!out_ids || !out_counts || k_pen == 0u) {
        if (stats) *stats = st;
        return 0u;
    }
    if (!recent_tokens || num_tokens == 0u || vocab_size == 0u) {
        std::fill_n(out_ids, k_pen, kPadTokenId);
        std::fill_n(out_counts, k_pen, 0);
        if (stats) *stats = st;
        return 0u;
    }

    thread_local detail::DedupTableScratch tbl;
    tbl.reset(k_pen);

    uint32_t n_uniq = 0u;
    for (size_t rev = num_tokens; rev > 0u; --rev) {
        const int32_t tid = recent_tokens[rev - 1u];
        if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
            ++st.ignored_oob;
            continue;
        }
        const int32_t existing = tbl.find(tid);
        if (existing >= 0) {
            // Saturating increment (guard against pathological > INT32_MAX counts).
            if (out_counts[existing] < std::numeric_limits<int32_t>::max()) {
                ++out_counts[existing];
            }
        } else if (n_uniq < k_pen) {
            tbl.insert(tid, n_uniq);
            out_ids[n_uniq]    = tid;
            out_counts[n_uniq] = 1;
            ++n_uniq;
        } else {
            st.truncated = true;
        }
    }

    for (uint32_t j = n_uniq; j < k_pen; ++j) {
        out_ids[j]    = kPadTokenId;
        out_counts[j] = 0;
    }
    st.num_unique = n_uniq;
    if (stats) *stats = st;
    return n_uniq;
}

// Pack non-zero entries from a runner's dense `tok_counts[0..vocab_size)` array into compact
// `(out_ids[0..k_pen), out_counts[0..k_pen))`.
inline uint32_t pack_from_dense_counts(const int32_t* dense_counts,
                                       uint32_t vocab_size,
                                       uint32_t k_pen,
                                       int32_t* out_ids,
                                       int32_t* out_counts,
                                       PackedPenaltyRowStats* stats = nullptr) {
    PackedPenaltyRowStats st{};
    if (!out_ids || !out_counts || k_pen == 0u) {
        if (stats) *stats = st;
        return 0u;
    }
    uint32_t n_uniq = 0u;
    if (dense_counts && vocab_size > 0u) {
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            const int32_t c = dense_counts[v];
            if (c > 0) {
                if (n_uniq < k_pen) {
                    out_ids[n_uniq]    = static_cast<int32_t>(v);
                    out_counts[n_uniq] = c;
                    ++n_uniq;
                } else {
                    st.truncated = true;
                }
            }
        }
    }
    for (uint32_t j = n_uniq; j < k_pen; ++j) {
        out_ids[j]    = kPadTokenId;
        out_counts[j] = 0;
    }
    st.num_unique = n_uniq;
    if (stats) *stats = st;
    return n_uniq;
}

// O(1)-amortized incremental per-slot penalty tracker for zero-scan decode steps.
// Avoids scanning O(V) dense `tok_counts` on every token: prompt + generated tokens are
// tracked directly in compact deduplicated `(ids_, counts_)` arrays.
class SlotPenaltyTracker {
public:
    void reset(uint32_t vocab_size, uint32_t max_k_pen = kDefaultMaxKPen) {
        vocab_size_ = vocab_size;
        max_k_pen_  = std::clamp(max_k_pen, 1u, kHardMaxKPen);
        ids_.clear();
        counts_.clear();
        ids_.reserve(std::min<uint32_t>(max_k_pen_, 256u));
        counts_.reserve(std::min<uint32_t>(max_k_pen_, 256u));
        tbl_.reset(max_k_pen_);
        truncated_ = false;
    }

    void record_token(int32_t tid) {
        if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size_ || max_k_pen_ == 0u) {
            return;
        }
        const int32_t existing = tbl_.find(tid);
        if (existing >= 0) {
            if (counts_[static_cast<size_t>(existing)] < std::numeric_limits<int32_t>::max()) {
                ++counts_[static_cast<size_t>(existing)];
            }
            return;
        }
        if (ids_.size() < max_k_pen_) {
            const uint32_t idx = static_cast<uint32_t>(ids_.size());
            tbl_.insert(tid, idx);
            ids_.push_back(tid);
            counts_.push_back(1);
        } else {
            truncated_ = true;
        }
    }

    void record_tokens(const int32_t* toks, size_t n) {
        if (!toks) return;
        for (size_t i = 0u; i < n; ++i) record_token(toks[i]);
    }

    uint32_t export_row(int32_t* out_ids, int32_t* out_counts, uint32_t k_pen) const noexcept {
        if (!out_ids || !out_counts || k_pen == 0u) return 0u;
        const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(ids_.size()), k_pen);
        if (n > 0u) {
            std::memcpy(out_ids, ids_.data(), static_cast<size_t>(n) * sizeof(int32_t));
            std::memcpy(out_counts, counts_.data(), static_cast<size_t>(n) * sizeof(int32_t));
        }
        for (uint32_t j = n; j < k_pen; ++j) {
            out_ids[j]    = kPadTokenId;
            out_counts[j] = 0;
        }
        return n;
    }

    uint32_t size() const noexcept { return static_cast<uint32_t>(ids_.size()); }
    bool truncated() const noexcept { return truncated_; }
    const std::vector<int32_t>& ids() const noexcept { return ids_; }
    const std::vector<int32_t>& counts() const noexcept { return counts_; }

private:
    uint32_t                  vocab_size_ = 0u;
    uint32_t                  max_k_pen_  = 0u;
    std::vector<int32_t>      ids_;
    std::vector<int32_t>      counts_;
    detail::DedupTableScratch tbl_;
    bool                      truncated_  = false;
};

struct SlotTokenView {
    const int32_t*            tokens      = nullptr;
    size_t                    num_tokens  = 0u;
    PenaltyParams             params{};
    float                     logit_scale = 1.0f;
    // [internal W16 P1-9] Optional incremental O(1)-update tracker; when non-null, `pack_penalty_batch`
    // exports its deduplicated `(ids, counts)` directly in O(unique) instead of rescanning `tokens`!
    const SlotPenaltyTracker* tracker     = nullptr;
};

// Choose dynamic 64-aligned `k_pen` up to `max_k_pen` (default 8192) across active penalized rows.
// Returns 0 if no row has active penalties, OR sets `*out_truncated = true` and returns 0 in O(1)
// when an incremental `SlotPenaltyTracker` already overflowed `max_k_pen` (P0-1 fail-closed).
inline uint32_t choose_dynamic_k_pen(const SlotTokenView* slots,
                                     uint32_t num_rows,
                                     uint32_t max_k_pen = kDefaultDynamicMaxKPen,
                                     bool* out_truncated = nullptr,
                                     bool* out_any_active = nullptr) noexcept {
    if (out_truncated) *out_truncated = false;
    if (out_any_active) *out_any_active = false;
    if (!slots || num_rows == 0u || max_k_pen == 0u) return 0u;
    const uint32_t cap = std::min<uint32_t>(max_k_pen, kHardMaxKPen);
    size_t max_need = 0u;
    bool any_active = false;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        if (!slots[r].params.has_penalties()) continue;
        any_active = true;
        if (slots[r].tracker != nullptr) {
            if (slots[r].tracker->truncated() || slots[r].tracker->size() > cap) {
                if (out_any_active) *out_any_active = true;
                if (out_truncated) *out_truncated = true;
                return 0u;
            }
            max_need = std::max<size_t>(max_need, slots[r].tracker->size());
        } else {
            max_need = std::max<size_t>(max_need, slots[r].num_tokens);
        }
    }
    if (out_any_active) *out_any_active = any_active;
    if (!any_active) return 0u;
    const uint32_t capped = static_cast<uint32_t>(
        std::min<size_t>(std::max<size_t>(max_need, 64u), cap));
    return std::min<uint32_t>(cap, ((capped + 63u) / 64u) * 64u);
}

struct PackedPenaltyBatch {
    uint32_t               num_rows       = 0u;
    uint32_t               k_pen          = 0u;
    bool                   any_active     = false;
    bool                   uniform_params = true;
    bool                   any_truncated  = false;
    SanitizedPenaltyParams uniform_sp{};
    std::vector<int32_t>   token_ids;   // [num_rows * k_pen]
    std::vector<int32_t>   counts;      // [num_rows * k_pen]
    std::vector<float>     slot_params; // [num_rows * 4]: {rep, inv_rep, freq, pres}

    size_t h2d_ids_bytes() const noexcept { return token_ids.size() * sizeof(int32_t); }
    size_t h2d_counts_bytes() const noexcept { return counts.size() * sizeof(int32_t); }
    size_t h2d_slot_params_bytes() const noexcept {
        return uniform_params ? 0u : (slot_params.size() * sizeof(float));
    }
    size_t total_h2d_bytes() const noexcept {
        return h2d_ids_bytes() + h2d_counts_bytes() + h2d_slot_params_bytes();
    }
};

// Pack a batch of `num_rows` slots into flat H2D buffers (`token_ids`, `counts`, `slot_params`).
// Detects automatically whether all rows share identical sanitized penalty params (uniform mode)
// or require per-slot params (`use_per_slot_params = 1`).
inline bool pack_penalty_batch(const SlotTokenView* slots,
                               uint32_t num_rows,
                               uint32_t k_pen,
                               uint32_t vocab_size,
                               PackedPenaltyBatch& out) {
    out = PackedPenaltyBatch{};
    if (!slots || num_rows == 0u || k_pen == 0u || k_pen > kHardMaxKPen || vocab_size == 0u) {
        return false;
    }
    out.num_rows = num_rows;
    out.k_pen    = k_pen;
    out.token_ids.resize(static_cast<size_t>(num_rows) * k_pen);
    out.counts.resize(static_cast<size_t>(num_rows) * k_pen);
    out.slot_params.resize(static_cast<size_t>(num_rows) * 4u);

    for (uint32_t r = 0u; r < num_rows; ++r) {
        const auto sp = slots[r].params.sanitize(slots[r].logit_scale);
        if (!sp.valid) {
            out = PackedPenaltyBatch{};
            return false; // [internal W16 P2-17] Fail closed to host path on invalid/overflowing penalty params
        }
        out.slot_params[static_cast<size_t>(r) * 4u + 0u] = sp.rep;
        out.slot_params[static_cast<size_t>(r) * 4u + 1u] = sp.inv_rep;
        out.slot_params[static_cast<size_t>(r) * 4u + 2u] = sp.freq;
        out.slot_params[static_cast<size_t>(r) * 4u + 3u] = sp.pres;
        if (r == 0u) {
            out.uniform_sp = sp;
        } else if (!sp.bitwise_equal(out.uniform_sp)) {
            out.uniform_params = false;
        }
        if (sp.active()) {
            out.any_active = true;
        }

        int32_t* row_ids = out.token_ids.data() + static_cast<size_t>(r) * k_pen;
        int32_t* row_cnt = out.counts.data() + static_cast<size_t>(r) * k_pen;
        if (sp.active()) {
            if (slots[r].tracker != nullptr) {
                const auto& tr = *slots[r].tracker;
                if (tr.truncated() || tr.size() > k_pen) {
                    out.any_truncated = true;
                }
                tr.export_row(row_ids, row_cnt, k_pen);
            } else {
                PackedPenaltyRowStats st{};
                pack_recent_tokens_window(slots[r].tokens, slots[r].num_tokens,
                                          k_pen, vocab_size, row_ids, row_cnt, &st);
                if (st.truncated) out.any_truncated = true;
            }
        } else {
            std::fill_n(row_ids, k_pen, kPadTokenId);
            std::fill_n(row_cnt, k_pen, 0);
        }
    }
    return true;
}

// Compute cache-line-safe `box_size[0]` (rows per TPC box) so NO TWO TPC cores ever touch the
// same 256-byte HBM cache line (`128` BF16 elements) of `logits[vocab_shard, num_rows]`.
// Examples:
//   - Qwen4 (`vocab_shard = 248320`): `gcd(248320, 128) = 128` -> `row_pack = 1` (up to 24 TPCs)
//   - GLM-5.3 TP4 (`vocab_shard = 38720`): `gcd(38720, 128) = 64` -> `row_pack = 2` (2 rows/TPC)
inline uint32_t compute_cacheline_safe_box_rows(uint32_t vocab_shard,
                                                uint32_t num_rows,
                                                uint32_t num_tpcs = kDefaultNumTpcs) noexcept {
    if (num_rows <= 1u) return 1u;
    const uint32_t g = std::gcd(vocab_shard, kCacheLineBf16Elems);
    const uint32_t row_pack = (g > 0u) ? (kCacheLineBf16Elems / g) : kCacheLineBf16Elems;
    if (row_pack >= num_rows) {
        return num_rows; // single TPC box owns all rows -> zero cross-TPC sharing
    }
    const uint32_t tpcs = std::max(1u, num_tpcs);
    const uint32_t min_rows = std::max(1u, (num_rows + tpcs - 1u) / tpcs);
    const uint32_t aligned = ((min_rows + row_pack - 1u) / row_pack) * row_pack;
    return std::min(num_rows, aligned);
}

// Build `ge::TpcLaunchParams` for `banz_apply_penalties_bf16.o` in UNIFORM scalar mode
// (`use_per_slot_params == 0`, reading `{rep, inv_rep, freq, pres}` from SRFs 4..7).
inline bool make_apply_penalties_params(uint64_t k_va,
                                        uint64_t k_hash,
                                        uint64_t logits_va,
                                        uint64_t token_ids_va,
                                        uint64_t counts_va,
                                        uint64_t dummy_slot_params_va,
                                        uint32_t vocab_shard,
                                        uint32_t vocab_offset,
                                        uint32_t num_rows,
                                        uint32_t k_pen,
                                        const PenaltyParams& params,
                                        ge::TpcLaunchParams& out,
                                        std::string* err = nullptr,
                                        float logit_scale = 1.0f,
                                        uint32_t num_tpcs = kDefaultNumTpcs) {
    if (k_va == 0ULL || logits_va == 0ULL || token_ids_va == 0ULL ||
        counts_va == 0ULL || dummy_slot_params_va == 0ULL) {
        if (err) *err = "apply_penalties: null device VA";
        return false;
    }
    if ((logits_va % 256ULL) != 0ULL) {
        if (err) *err = "apply_penalties: logits_va must be 256-byte aligned (cache-line disjointness)";
        return false;
    }
    if (vocab_shard == 0u || num_rows == 0u || k_pen == 0u || k_pen > kHardMaxKPen) {
        if (err) *err = "apply_penalties: invalid dimensions";
        return false;
    }
    if (static_cast<uint64_t>(vocab_offset) + static_cast<uint64_t>(vocab_shard) >
        static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        if (err) *err = "apply_penalties: vocab_offset + vocab_shard exceeds INT32_MAX";
        return false;
    }

    const auto sp = params.sanitize(logit_scale);
    if (!sp.valid) {
        if (err) *err = "apply_penalties: invalid or overflowing penalty parameters";
        return false;
    }
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(logits_va, ge::kTpcDtBf16, 1u,
                    {vocab_shard, num_rows, 1u, 1u, 1u}, {1u, vocab_shard, 0u, 0u, 0u}),
        make_tpc_nd(token_ids_va, ge::kTpcDtInt32, 1u,
                    {k_pen, num_rows, 1u, 1u, 1u}, {1u, k_pen, 0u, 0u, 0u}),
        make_tpc_nd(counts_va, ge::kTpcDtInt32, 1u,
                    {k_pen, num_rows, 1u, 1u, 1u}, {1u, k_pen, 0u, 0u, 0u}),
        make_tpc_nd(dummy_slot_params_va, ge::kTpcDtFp32, 0u,
                    {1u, 1u, 1u, 1u, 1u}, {1u, 1u, 0u, 0u, 0u}),
    };
    out.srfs = {
        num_rows,
        vocab_shard,
        vocab_offset,
        k_pen,
        f32_to_u32(sp.rep),
        f32_to_u32(sp.inv_rep),
        f32_to_u32(sp.freq),
        f32_to_u32(sp.pres),
        0u, // use_per_slot_params = 0
    };

    const uint32_t b0 = compute_cacheline_safe_box_rows(vocab_shard, num_rows, num_tpcs);
    out.grid_size[0] = num_rows; out.grid_size[1] = 1u; out.grid_size[2] = 1u;
    out.grid_size[3] = 1u;       out.grid_size[4] = 1u;
    out.box_size[0]  = b0;       out.box_size[1]  = 1u; out.box_size[2]  = 1u;
    out.box_size[3]  = 1u;       out.box_size[4]  = 1u;
    return true;
}

// Build `ge::TpcLaunchParams` for `banz_apply_penalties_bf16.o` in PER-SLOT mode
// (`use_per_slot_params == 1`, reading `{rep, inv_rep, freq, pres}` per row from `slot_params[4, B]`).
inline bool make_apply_penalties_perslot_params(uint64_t k_va,
                                                uint64_t k_hash,
                                                uint64_t logits_va,
                                                uint64_t token_ids_va,
                                                uint64_t counts_va,
                                                uint64_t slot_params_va,
                                                uint32_t vocab_shard,
                                                uint32_t vocab_offset,
                                                uint32_t num_rows,
                                                uint32_t k_pen,
                                                ge::TpcLaunchParams& out,
                                                std::string* err = nullptr,
                                                uint32_t num_tpcs = kDefaultNumTpcs) {
    if (k_va == 0ULL || logits_va == 0ULL || token_ids_va == 0ULL ||
        counts_va == 0ULL || slot_params_va == 0ULL) {
        if (err) *err = "apply_penalties_perslot: null device VA";
        return false;
    }
    if ((logits_va % 256ULL) != 0ULL) {
        if (err) *err = "apply_penalties_perslot: logits_va must be 256-byte aligned (cache-line disjointness)";
        return false;
    }
    if (vocab_shard == 0u || num_rows == 0u || k_pen == 0u || k_pen > kHardMaxKPen) {
        if (err) *err = "apply_penalties_perslot: invalid dimensions";
        return false;
    }
    if (static_cast<uint64_t>(vocab_offset) + static_cast<uint64_t>(vocab_shard) >
        static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        if (err) *err = "apply_penalties_perslot: vocab_offset + vocab_shard exceeds INT32_MAX";
        return false;
    }

    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(logits_va, ge::kTpcDtBf16, 1u,
                    {vocab_shard, num_rows, 1u, 1u, 1u}, {1u, vocab_shard, 0u, 0u, 0u}),
        make_tpc_nd(token_ids_va, ge::kTpcDtInt32, 1u,
                    {k_pen, num_rows, 1u, 1u, 1u}, {1u, k_pen, 0u, 0u, 0u}),
        make_tpc_nd(counts_va, ge::kTpcDtInt32, 1u,
                    {k_pen, num_rows, 1u, 1u, 1u}, {1u, k_pen, 0u, 0u, 0u}),
        make_tpc_nd(slot_params_va, ge::kTpcDtFp32, 1u,
                    {4u, num_rows, 1u, 1u, 1u}, {1u, 4u, 0u, 0u, 0u}),
    };
    out.srfs = {
        num_rows,
        vocab_shard,
        vocab_offset,
        k_pen,
        f32_to_u32(1.0f),
        f32_to_u32(1.0f),
        f32_to_u32(0.0f),
        f32_to_u32(0.0f),
        1u, // use_per_slot_params = 1
    };

    const uint32_t b0 = compute_cacheline_safe_box_rows(vocab_shard, num_rows, num_tpcs);
    out.grid_size[0] = num_rows; out.grid_size[1] = 1u; out.grid_size[2] = 1u;
    out.grid_size[3] = 1u;       out.grid_size[4] = 1u;
    out.box_size[0]  = b0;       out.box_size[1]  = 1u; out.box_size[2]  = 1u;
    out.box_size[3]  = 1u;       out.box_size[4]  = 1u;
    return true;
}

// Strict fail-closed validator for `banz_apply_penalties_bf16.o` launch descriptors.
inline bool validate_apply_penalties_params(const ge::TpcLaunchParams& p,
                                            std::string* err = nullptr) {
    if (p.kernel_text_hbm_va == 0ULL) {
        if (err) *err = "apply_penalties: null kernel_text_hbm_va";
        return false;
    }
    if (p.small_vlm) {
        if (err) *err = "apply_penalties: small_vlm must be false (meta4=0x00 LUT-free kernel)";
        return false;
    }
    if (p.wr_rate_limit_rst_token == 0u || p.rd_rate_limit_rst_token == 0u) {
        if (err) *err = "apply_penalties: rate_limit_rst_token must be non-zero";
        return false;
    }
    if (p.tensors.size() != kPenaltyTensorCount) {
        if (err) *err = "apply_penalties: expected exactly 4 tensors";
        return false;
    }
    if (p.srfs.size() != kPenaltySrfCount) {
        if (err) *err = "apply_penalties: expected exactly 9 SRFs";
        return false;
    }
    auto va_of = [](const ge::BlockTpcTensor& t) noexcept -> uint64_t {
        return (static_cast<uint64_t>(t.base_addr_high) << 32) |
               static_cast<uint64_t>(t.base_addr_low);
    };
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept -> uint32_t {
        return t.tensor_config & 0xFu;
    };
    for (uint32_t i = 0u; i < kPenaltyTensorCount; ++i) {
        if (va_of(p.tensors[i]) == 0ULL) {
            if (err) *err = "apply_penalties: tensor " + std::to_string(i) + " has null VA";
            return false;
        }
    }
    // [internal W16 P2-20] 256 B cache-line disjointness requires logits base VA 256-byte aligned.
    if ((va_of(p.tensors[0]) % 256ULL) != 0ULL) {
        if (err) *err = "apply_penalties: logits_va must be 256-byte aligned (cache-line disjointness)";
        return false;
    }
    if (dt_of(p.tensors[0]) != ge::kTpcDtBf16 ||
        dt_of(p.tensors[1]) != ge::kTpcDtInt32 ||
        dt_of(p.tensors[2]) != ge::kTpcDtInt32 ||
        dt_of(p.tensors[3]) != ge::kTpcDtFp32) {
        if (err) *err = "apply_penalties: tensor dtype mismatch (expected BF16, INT32, INT32, FP32)";
        return false;
    }

    const uint32_t num_rows     = p.srfs[0];
    const uint32_t vocab_shard  = p.srfs[1];
    const uint32_t vocab_offset = p.srfs[2];
    const uint32_t k_pen        = p.srfs[3];
    const float    rep          = u32_to_f32(p.srfs[4]);
    const float    inv_rep      = u32_to_f32(p.srfs[5]);
    const float    freq         = u32_to_f32(p.srfs[6]);
    const float    pres         = u32_to_f32(p.srfs[7]);
    const uint32_t use_perslot  = p.srfs[8];

    if (num_rows == 0u || vocab_shard == 0u || k_pen == 0u || k_pen > kHardMaxKPen) {
        if (err) *err = "apply_penalties: invalid num_rows/vocab_shard/k_pen";
        return false;
    }
    if (use_perslot > 1u) {
        if (err) *err = "apply_penalties: use_per_slot_params must be 0 or 1";
        return false;
    }
    if (static_cast<uint64_t>(vocab_offset) + static_cast<uint64_t>(vocab_shard) >
        static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        if (err) *err = "apply_penalties: vocab_offset + vocab_shard exceeds INT32_MAX";
        return false;
    }
    if (use_perslot == 0u) {
        if (!std::isfinite(rep) || rep <= 0.0f || !std::isfinite(inv_rep) || inv_rep <= 0.0f ||
            !std::isfinite(freq) || !std::isfinite(pres)) {
            if (err) *err = "apply_penalties: non-finite or non-positive scalar penalty SRF";
            return false;
        }
    }

    if (p.tensors[0].dim_0_size < vocab_shard || p.tensors[0].dim_1_size < num_rows ||
        p.tensors[1].dim_0_size < k_pen || p.tensors[1].dim_1_size < num_rows ||
        p.tensors[2].dim_0_size < k_pen || p.tensors[2].dim_1_size < num_rows) {
        if (err) *err = "apply_penalties: tensor dims smaller than required";
        return false;
    }
    if (use_perslot == 1u &&
        (p.tensors[3].dim_0_size < 4u || p.tensors[3].dim_1_size < num_rows)) {
        if (err) *err = "apply_penalties: slot_params tensor dims smaller than [4, num_rows]";
        return false;
    }

    for (int d = 0; d < 5; ++d) {
        if (p.grid_size[d] == 0u || p.box_size[d] == 0u) {
            if (err) *err = "apply_penalties: zero grid_size or box_size";
            return false;
        }
    }
    if (p.grid_size[0] < num_rows) {
        if (err) *err = "apply_penalties: grid[0] smaller than num_rows";
        return false;
    }
    // Fail-closed anti-false-sharing check: if >1 TPC box runs, every box boundary MUST align to
    // 128 BF16 elements (256 B Gaudi 2 HBM cache line) so concurrent TPC scalar stores never race.
    if (p.box_size[0] < num_rows) {
        const uint64_t box_elems =
            static_cast<uint64_t>(p.box_size[0]) * static_cast<uint64_t>(vocab_shard);
        if ((box_elems % kCacheLineBf16Elems) != 0ULL) {
            if (err) {
                *err = "apply_penalties: box_size[0] * vocab_shard not 128-BF16 aligned (false sharing risk)";
            }
            return false;
        }
    }
    return true;
}

// Bit-exact CPU simulator of `tpc_kernels/banz_apply_penalties_bf16.c` (in-place BF16 RMW).
// Mirrors every guard, sanitization, non-finite preservation, and SW_RHNE rounding step.
inline void simulate_apply_penalties_bf16(uint16_t* logits_bf16,
                                          const int32_t* token_ids,
                                          const int32_t* counts,
                                          const float* slot_params, // nullable when !use_perslot
                                          uint32_t num_rows,
                                          uint32_t vocab_shard,
                                          uint32_t vocab_offset,
                                          uint32_t k_pen,
                                          float rep_penalty,
                                          float inv_rep_penalty,
                                          float freq_penalty,
                                          float pres_penalty,
                                          bool use_per_slot_params) noexcept {
    if (!logits_bf16 || !token_ids || !counts || num_rows == 0u || vocab_shard == 0u || k_pen == 0u) {
        return;
    }
    if (use_per_slot_params && !slot_params) return;

    for (uint32_t row = 0u; row < num_rows; ++row) {
        float eff_rep     = rep_penalty;
        float eff_inv_rep = inv_rep_penalty;
        float eff_freq    = freq_penalty;
        float eff_pres    = pres_penalty;
        if (use_per_slot_params) {
            eff_rep     = slot_params[static_cast<size_t>(row) * 4u + 0u];
            eff_inv_rep = slot_params[static_cast<size_t>(row) * 4u + 1u];
            eff_freq    = slot_params[static_cast<size_t>(row) * 4u + 2u];
            eff_pres    = slot_params[static_cast<size_t>(row) * 4u + 3u];
        }
        const bool rep_valid = std::isfinite(eff_rep) && std::isfinite(eff_inv_rep) &&
                               eff_rep > 0.0f && eff_inv_rep > 0.0f;
        if (!rep_valid) {
            eff_rep     = 1.0f;
            eff_inv_rep = 1.0f;
        }
        if (!std::isfinite(eff_freq)) eff_freq = 0.0f;
        if (!std::isfinite(eff_pres)) eff_pres = 0.0f;

        const bool do_rep  = (eff_rep != 1.0f);
        const bool do_freq = (eff_freq != 0.0f);
        const bool do_pres = (eff_pres != 0.0f);
        if (!do_rep && !do_freq && !do_pres) continue;

        uint16_t* row_logits   = logits_bf16 + static_cast<size_t>(row) * vocab_shard;
        const int32_t* row_ids = token_ids + static_cast<size_t>(row) * k_pen;
        const int32_t* row_cnt = counts + static_cast<size_t>(row) * k_pen;

        for (uint32_t k = 0u; k < k_pen; ++k) {
            const int32_t tid = row_ids[k];
            if (tid < static_cast<int32_t>(vocab_offset)) continue;
            const uint32_t loc = static_cast<uint32_t>(tid - static_cast<int32_t>(vocab_offset));
            if (loc >= vocab_shard) continue;
            const int32_t cnt = row_cnt[k];
            if (cnt <= 0) continue;

            const uint16_t raw_bits = row_logits[loc];
            if (!bf16_is_finite(raw_bits)) continue;

            float val = bf16_to_f32(raw_bits);
            if (do_rep) {
                val = (val > 0.0f) ? (val * eff_inv_rep) : (val * eff_rep);
            }
            if (do_freq) {
                val -= eff_freq * static_cast<float>(cnt);
            }
            if (do_pres) {
                val -= eff_pres;
            }
            row_logits[loc] = f32_to_bf16_rne(val);
        }
    }
}

// Independent full-vocab host reference oracle matching BOTH `banz_glm53_p3_helpers.hpp`
// (`sample_logits_host_bf16`) and `banz_qwen4_p3_helpers.hpp` (`sample_host_logits_bf16`):
// applies CTRL `val / rep` (exact FP32 division) / `val * rep`, `pres`, `freq * float(c)`
// from a dense `tok_counts[vocab_size]` array and returns BF16-quantized logits.
inline void apply_penalties_host_reference_bf16(uint16_t* logits_bf16,
                                                const int32_t* dense_tok_counts,
                                                uint32_t vocab_size,
                                                const PenaltyParams& sp,
                                                float logit_scale = 1.0f) noexcept {
    if (!logits_bf16 || !dense_tok_counts || vocab_size == 0u) return;
    const auto san = sp.sanitize(logit_scale);
    if (!san.active()) return;

    for (uint32_t v = 0u; v < vocab_size; ++v) {
        const int32_t c = dense_tok_counts[v];
        if (c <= 0) continue;
        const uint16_t raw_bits = logits_bf16[v];
        if (!bf16_is_finite(raw_bits)) continue;

        float val = bf16_to_f32(raw_bits);
        if (san.rep != 1.0f) {
            val = (val > 0.0f) ? (val / san.rep) : (val * san.rep);
        }
        if (san.freq != 0.0f) {
            val -= san.freq * static_cast<float>(c);
        }
        if (san.pres != 0.0f) {
            val -= san.pres;
        }
        logits_bf16[v] = f32_to_bf16_rne(val);
    }
}

} // namespace banz_penalty
