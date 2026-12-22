// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Contiguous Sliding-Window Ring-Buffer KV Pool and
// Token-Cyclic TP4/TP8 Sharded INT4 KV Planner.

#include "banz/kv_ring_window.hpp"

#include <algorithm>
#include <exception>
#include <limits>

namespace banz {

namespace {

inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool add_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool align_up_u64_checked(uint64_t v, uint64_t align, uint64_t& out) noexcept {
    const uint64_t rem = v % align;
    if (rem == 0ULL) {
        out = v;
        return true;
    }
    return add_u64_checked(v, align - rem, out);
}

} // namespace

// ============================================================================
// SlidingWindowRingPool
// ============================================================================

bool SlidingWindowRingPool::init(uint64_t base_hbm_va,
                                 uint32_t max_seqs,
                                 uint32_t window_size,
                                 uint64_t kv_bytes_per_token,
                                 bool     align_seq_stride_128) noexcept {
    valid_ = false;
    seqs_.clear();

    if (max_seqs == 0u || window_size == 0u || kv_bytes_per_token == 0ULL) {
        return false;
    }
    if ((base_hbm_va & (kKvRingAlignBytes - 1ULL)) != 0ULL) {
        return false;
    }

    uint64_t raw_stride = 0ULL;
    if (!mul_u64_checked(static_cast<uint64_t>(window_size), kv_bytes_per_token, raw_stride)) {
        return false;
    }
    uint64_t stride = raw_stride;
    if (align_seq_stride_128 && !align_up_u64_checked(raw_stride, kKvRingAlignBytes, stride)) {
        return false;
    }

    uint64_t total_bytes = 0ULL;
    if (!mul_u64_checked(static_cast<uint64_t>(max_seqs), stride, total_bytes)) {
        return false;
    }
    uint64_t end_va = 0ULL;
    if (!add_u64_checked(base_hbm_va, total_bytes, end_va)) {
        return false;
    }

    base_hbm_va_        = base_hbm_va;
    max_seqs_           = max_seqs;
    window_size_        = window_size;
    kv_bytes_per_token_ = kv_bytes_per_token;
    seq_stride_bytes_   = stride;
    total_pool_bytes_   = total_bytes;

    try {
        seqs_.assign(static_cast<size_t>(max_seqs), KvRingSeqState{});
    } catch (const std::exception&) {
        return false;
    }

    valid_ = true;
    return true;
}

bool SlidingWindowRingPool::activate_seq(uint32_t seq) noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return false;
    }
    seqs_[seq]        = KvRingSeqState{};
    seqs_[seq].active = true;
    return true;
}

bool SlidingWindowRingPool::reset_seq(uint32_t seq) noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return false;
    }
    seqs_[seq] = KvRingSeqState{};
    return true;
}

void SlidingWindowRingPool::reset_all() noexcept {
    for (auto& s : seqs_) {
        s = KvRingSeqState{};
    }
}

uint64_t SlidingWindowRingPool::seq_base_va(uint32_t seq) const noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return 0ULL;
    }
    return base_hbm_va_ + static_cast<uint64_t>(seq) * seq_stride_bytes_;
}

const KvRingSeqState* SlidingWindowRingPool::state(uint32_t seq) const noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return nullptr;
    }
    return &seqs_[seq];
}

bool SlidingWindowRingPool::build_spans_from_slot(uint32_t        seq,
                                                  uint32_t        start_slot,
                                                  uint32_t        num_tokens,
                                                  uint64_t        logical_offset,
                                                  KvRingSpanPair& out_spans) const noexcept {
    out_spans = KvRingSpanPair{};
    if (!valid_ || seq >= max_seqs_ || start_slot >= window_size_ || num_tokens > window_size_) {
        return false;
    }
    if (num_tokens == 0u) {
        return true;
    }

    const uint64_t seq_va = base_hbm_va_ + static_cast<uint64_t>(seq) * seq_stride_bytes_;
    const uint32_t tail_cap = window_size_ - start_slot;

    if (num_tokens <= tail_cap) {
        KvRingSpan s0{};
        s0.va             = seq_va + static_cast<uint64_t>(start_slot) * kv_bytes_per_token_;
        s0.start_slot     = start_slot;
        s0.token_count    = num_tokens;
        s0.len_bytes      = static_cast<uint64_t>(num_tokens) * kv_bytes_per_token_;
        s0.logical_offset = logical_offset;

        out_spans.spans[0]     = s0;
        out_spans.count        = 1u;
        out_spans.total_tokens = num_tokens;
        out_spans.total_bytes  = s0.len_bytes;
        out_spans.wrapped      = false;
        return true;
    }

    const uint32_t n0 = tail_cap;
    const uint32_t n1 = num_tokens - tail_cap;

    KvRingSpan s0{};
    s0.va             = seq_va + static_cast<uint64_t>(start_slot) * kv_bytes_per_token_;
    s0.start_slot     = start_slot;
    s0.token_count    = n0;
    s0.len_bytes      = static_cast<uint64_t>(n0) * kv_bytes_per_token_;
    s0.logical_offset = logical_offset;

    KvRingSpan s1{};
    s1.va             = seq_va; // wraps cleanly to physical slot 0
    s1.start_slot     = 0u;
    s1.token_count    = n1;
    s1.len_bytes      = static_cast<uint64_t>(n1) * kv_bytes_per_token_;
    s1.logical_offset = logical_offset + static_cast<uint64_t>(n0);

    out_spans.spans[0]     = s0;
    out_spans.spans[1]     = s1;
    out_spans.count        = 2u;
    out_spans.total_tokens = num_tokens;
    out_spans.total_bytes  = s0.len_bytes + s1.len_bytes;
    out_spans.wrapped      = true;
    return true;
}

bool SlidingWindowRingPool::write_spans(uint32_t        seq,
                                        uint32_t        num_tokens,
                                        KvRingSpanPair& out_spans) const noexcept {
    if (!valid_ || seq >= max_seqs_ || num_tokens > window_size_) {
        out_spans = KvRingSpanPair{};
        return false;
    }
    const KvRingSeqState& st = seqs_[seq];
    return build_spans_from_slot(seq, st.write_slot, num_tokens, st.logical_len, out_spans);
}

bool SlidingWindowRingPool::append_tokens(uint32_t        seq,
                                          uint32_t        num_tokens,
                                          KvRingSpanPair* out_write_spans) noexcept {
    if (!valid_ || seq >= max_seqs_ || num_tokens > window_size_) {
        if (out_write_spans != nullptr) {
            *out_write_spans = KvRingSpanPair{};
        }
        return false;
    }

    KvRingSeqState& st = seqs_[seq];
    uint64_t new_len   = 0ULL;
    if (!add_u64_checked(st.logical_len, static_cast<uint64_t>(num_tokens), new_len)) {
        return false;
    }

    if (out_write_spans != nullptr) {
        if (!build_spans_from_slot(
                seq, st.write_slot, num_tokens, st.logical_len, *out_write_spans)) {
            return false;
        }
    }

    st.active = true;
    if (num_tokens == 0u) {
        return true;
    }

    st.logical_len    = new_len;
    st.high_water_len = std::max(st.high_water_len, new_len);

    const uint64_t w64       = static_cast<uint64_t>(window_size_);
    const uint64_t min_valid = (st.high_water_len > w64) ? (st.high_water_len - w64) : 0ULL;
    const uint64_t nom_start = (st.logical_len > w64) ? (st.logical_len - w64) : 0ULL;
    st.window_start          = std::max(min_valid, nom_start);
    st.valid_tokens          = static_cast<uint32_t>(st.logical_len - st.window_start);
    st.write_slot            = static_cast<uint32_t>(st.logical_len % w64);
    st.oldest_slot           = static_cast<uint32_t>(st.window_start % w64);
    return true;
}

bool SlidingWindowRingPool::append_prefill_window(
    uint32_t        seq,
    uint64_t        total_tokens,
    KvRingSpanPair* out_tail_write_spans) noexcept {
    if (!valid_ || seq >= max_seqs_) {
        if (out_tail_write_spans != nullptr) {
            *out_tail_write_spans = KvRingSpanPair{};
        }
        return false;
    }

    const uint64_t w64 = static_cast<uint64_t>(window_size_);
    if (total_tokens <= w64) {
        return append_tokens(seq, static_cast<uint32_t>(total_tokens), out_tail_write_spans);
    }

    KvRingSeqState& st = seqs_[seq];
    uint64_t new_len   = 0ULL;
    if (!add_u64_checked(st.logical_len, total_tokens, new_len)) {
        return false;
    }

    const uint64_t tail_logical_start = new_len - w64;
    const uint32_t tail_start_slot    = static_cast<uint32_t>(tail_logical_start % w64);
    if (out_tail_write_spans != nullptr) {
        if (!build_spans_from_slot(
                seq, tail_start_slot, window_size_, tail_logical_start, *out_tail_write_spans)) {
            return false;
        }
    }

    st.active         = true;
    st.logical_len    = new_len;
    st.high_water_len = std::max(st.high_water_len, new_len);
    st.window_start   = tail_logical_start;
    st.valid_tokens   = window_size_;
    st.write_slot     = static_cast<uint32_t>(new_len % w64);
    st.oldest_slot    = tail_start_slot;
    return true;
}

bool SlidingWindowRingPool::read_spans(uint32_t seq, KvRingSpanPair& out_spans) const noexcept {
    if (!valid_ || seq >= max_seqs_) {
        out_spans = KvRingSpanPair{};
        return false;
    }
    const KvRingSeqState& st = seqs_[seq];
    return build_spans_from_slot(seq, st.oldest_slot, st.valid_tokens, st.window_start, out_spans);
}

bool SlidingWindowRingPool::read_range_spans(uint32_t        seq,
                                             uint64_t        logical_begin,
                                             uint64_t        logical_end,
                                             KvRingSpanPair& out_spans) const noexcept {
    out_spans = KvRingSpanPair{};
    if (!valid_ || seq >= max_seqs_ || logical_begin > logical_end) {
        return false;
    }
    const KvRingSeqState& st = seqs_[seq];
    if (logical_begin < st.window_start || logical_end > st.logical_len) {
        return false;
    }
    const uint32_t count      = static_cast<uint32_t>(logical_end - logical_begin);
    const uint32_t start_slot = static_cast<uint32_t>(logical_begin % static_cast<uint64_t>(window_size_));
    return build_spans_from_slot(seq, start_slot, count, logical_begin, out_spans);
}

bool SlidingWindowRingPool::token_va(uint32_t  seq,
                                     uint64_t  logical_pos,
                                     uint64_t& out_va) const noexcept {
    out_va = 0ULL;
    if (!valid_ || seq >= max_seqs_) {
        return false;
    }
    const KvRingSeqState& st = seqs_[seq];
    if (logical_pos < st.window_start || logical_pos >= st.logical_len) {
        return false;
    }
    const uint32_t slot = static_cast<uint32_t>(logical_pos % static_cast<uint64_t>(window_size_));
    out_va = base_hbm_va_ + static_cast<uint64_t>(seq) * seq_stride_bytes_ +
             static_cast<uint64_t>(slot) * kv_bytes_per_token_;
    return true;
}

bool SlidingWindowRingPool::commit_to(uint32_t seq, uint64_t pos) noexcept {
    if (!valid_ || seq >= max_seqs_ || pos > seqs_[seq].logical_len) {
        return false;
    }
    seqs_[seq].committed_len = pos;
    return true;
}

bool SlidingWindowRingPool::rollback_to(uint32_t  seq,
                                        uint64_t  pos,
                                        uint32_t* out_clobbered_tokens) noexcept {
    if (out_clobbered_tokens != nullptr) {
        *out_clobbered_tokens = 0u;
    }
    if (!valid_ || seq >= max_seqs_) {
        return false;
    }

    KvRingSeqState& st = seqs_[seq];
    if (pos > st.logical_len) {
        return false;
    }

    const uint64_t w64        = static_cast<uint64_t>(window_size_);
    const uint64_t min_intact = (st.high_water_len > w64) ? (st.high_water_len - w64) : 0ULL;
    if (pos < min_intact) {
        // Requested rollback target was already evicted/overwritten by earlier wrap.
        return false;
    }

    const uint64_t nom_start = (pos > w64) ? (pos - w64) : 0ULL;
    const uint64_t new_start = std::max(min_intact, nom_start);
    if (out_clobbered_tokens != nullptr && new_start > nom_start) {
        *out_clobbered_tokens = static_cast<uint32_t>(new_start - nom_start);
    }

    st.logical_len  = pos;
    st.window_start = new_start;
    st.valid_tokens = static_cast<uint32_t>(pos - new_start);
    st.write_slot   = static_cast<uint32_t>(pos % w64);
    st.oldest_slot  = static_cast<uint32_t>(new_start % w64);
    if (st.committed_len > pos) {
        st.committed_len = pos;
    }
    return true;
}

// ============================================================================
// TokenCyclicKvPlan
// ============================================================================

bool TokenCyclicKvPlan::build(const TokenCyclicKvConfig& cfg,
                              TokenCyclicKvPlan&         out_plan) noexcept {
    out_plan = TokenCyclicKvPlan{};

    if (!is_valid_world_size(cfg.world_size)) {
        return false;
    }
    // Enforce exact 128-token prefix reuse grain (`K_WRIGHT_CACHE_AUTOPSY_1204`).
    if (cfg.prefix_grain_tokens != kPrefixGrainTokens) {
        return false;
    }
    // Forbid per-entry STATE pin + LRU thrash (`K_WRIGHT_CACHE_AUTOPSY_1204`).
    if (cfg.allow_per_entry_state_pin) {
        return false;
    }
    if (cfg.num_kv_layers == 0u) {
        return false;
    }
    if (cfg.quant_bits != 4u && cfg.quant_bits != 8u && cfg.quant_bits != 16u) {
        return false;
    }
    if (cfg.quant_bits < 16u && cfg.quant_dim_per_layer > 0u) {
        if (cfg.group_size == 0u || (cfg.scale_bytes != 2u && cfg.scale_bytes != 4u)) {
            return false;
        }
    }
    if (cfg.hbm_bytes_per_card == 0ULL || cfg.kv_hbm_budget_bytes_per_card == 0ULL ||
        cfg.kv_hbm_budget_bytes_per_card > cfg.hbm_bytes_per_card) {
        return false;
    }

    const uint64_t qdim = static_cast<uint64_t>(cfg.quant_dim_per_layer);
    uint64_t payload_bytes = 0ULL;
    uint64_t scale_total   = 0ULL;
    if (cfg.quant_bits == 4u) {
        payload_bytes = (qdim + 1ULL) / 2ULL;
    } else if (cfg.quant_bits == 8u) {
        payload_bytes = qdim;
    } else {
        payload_bytes = qdim * 2ULL;
    }
    if (cfg.quant_bits < 16u && qdim > 0ULL) {
        const uint64_t g64    = static_cast<uint64_t>(cfg.group_size);
        const uint64_t groups = (qdim + g64 - 1ULL) / g64;
        if (!mul_u64_checked(groups, static_cast<uint64_t>(cfg.scale_bytes), scale_total)) {
            return false;
        }
    }

    const uint64_t unquant_bytes = static_cast<uint64_t>(cfg.unquant_bf16_dim_per_layer) * 2ULL;
    const uint64_t aux_bytes     = static_cast<uint64_t>(cfg.aux_bytes_per_layer_per_token);

    uint64_t per_layer = 0ULL;
    if (!add_u64_checked(payload_bytes, scale_total, per_layer) ||
        !add_u64_checked(per_layer, unquant_bytes, per_layer) ||
        !add_u64_checked(per_layer, aux_bytes, per_layer) ||
        per_layer == 0ULL) {
        return false;
    }

    uint64_t cluster_bpt = 0ULL;
    if (!mul_u64_checked(per_layer, static_cast<uint64_t>(cfg.num_kv_layers), cluster_bpt)) {
        return false;
    }

    uint64_t block_bytes = 0ULL;
    if (!mul_u64_checked(cluster_bpt, static_cast<uint64_t>(kPrefixGrainTokens), block_bytes)) {
        return false;
    }

    const uint64_t ws64            = static_cast<uint64_t>(cfg.world_size);
    const uint64_t blocks_per_card = cfg.kv_hbm_budget_bytes_per_card / block_bytes;
    uint64_t total_blocks          = 0ULL;
    uint64_t total_slots           = 0ULL;
    uint64_t used_per_card         = 0ULL;
    uint64_t total_cluster_hbm     = 0ULL;
    uint64_t total_cluster_kv      = 0ULL;

    if (!mul_u64_checked(blocks_per_card, ws64, total_blocks) ||
        !mul_u64_checked(total_blocks, static_cast<uint64_t>(kPrefixGrainTokens), total_slots) ||
        !mul_u64_checked(blocks_per_card, block_bytes, used_per_card) ||
        !mul_u64_checked(cfg.hbm_bytes_per_card, ws64, total_cluster_hbm) ||
        !mul_u64_checked(used_per_card, ws64, total_cluster_kv)) {
        return false;
    }

    out_plan.valid_                         = true;
    out_plan.world_size_                    = cfg.world_size;
    out_plan.prefix_grain_tokens_           = kPrefixGrainTokens;
    out_plan.no_per_entry_state_pin_        = true;
    out_plan.bytes_per_layer_per_token_     = per_layer;
    out_plan.cluster_bytes_per_token_       = cluster_bpt;
    out_plan.bytes_per_token_per_card_      = static_cast<double>(cluster_bpt) / static_cast<double>(ws64);
    out_plan.bytes_per_token_per_card_ceil_ = (cluster_bpt + ws64 - 1ULL) / ws64;
    out_plan.block_bytes_on_owner_card_     = block_bytes;
    out_plan.blocks_per_card_               = blocks_per_card;
    out_plan.total_blocks_cluster_          = total_blocks;
    out_plan.total_token_slots_             = total_slots;
    out_plan.hbm_bytes_per_card_            = cfg.hbm_bytes_per_card;
    out_plan.kv_hbm_budget_bytes_per_card_  = cfg.kv_hbm_budget_bytes_per_card;
    out_plan.used_kv_hbm_bytes_per_card_    = used_per_card;
    out_plan.total_cluster_hbm_bytes_       = total_cluster_hbm;
    out_plan.total_cluster_kv_bytes_        = total_cluster_kv;
    return true;
}

TokenCyclicKvPlan TokenCyclicKvPlan::glm53_flash_tp4(
    uint64_t kv_hbm_budget_bytes_per_card) noexcept {
    // 11 MLA+DSA layers (`models/glm53_flash.json`):
    //   512-dim latent INT4 (256 B) + group-32 BF16 scales (32 B) + 180 B DSA indexer/meta
    //   = 468 B/layer/tok -> 5,148 B/tok cluster-wide -> 1,287 B/tok/card on TP4
    //   (matches K_WRIGHT_HBM_PER_CARD_1204 measured 1,287 B/tok/card, >=3.5M-6.5M slots).
    TokenCyclicKvConfig cfg{};
    cfg.world_size                    = 4u;
    cfg.num_kv_layers                 = 11u;
    cfg.quant_dim_per_layer           = 512u;
    cfg.quant_bits                    = 4u;
    cfg.group_size                    = 32u;
    cfg.scale_bytes                   = 2u;
    cfg.unquant_bf16_dim_per_layer    = 0u;
    cfg.aux_bytes_per_layer_per_token = 180u;
    cfg.prefix_grain_tokens           = kPrefixGrainTokens;
    cfg.allow_per_entry_state_pin     = false;
    cfg.hbm_bytes_per_card            = kGaudi2HbmBytesPerCard;
    cfg.kv_hbm_budget_bytes_per_card  = kv_hbm_budget_bytes_per_card;

    TokenCyclicKvPlan plan{};
    (void)build(cfg, plan);
    return plan;
}

TokenCyclicKvPlan TokenCyclicKvPlan::glm53_flash_tp8(
    uint64_t kv_hbm_budget_bytes_per_card) noexcept {
    TokenCyclicKvConfig cfg{};
    cfg.world_size                    = 8u;
    cfg.num_kv_layers                 = 11u;
    cfg.quant_dim_per_layer           = 512u;
    cfg.quant_bits                    = 4u;
    cfg.group_size                    = 32u;
    cfg.scale_bytes                   = 2u;
    cfg.unquant_bf16_dim_per_layer    = 0u;
    cfg.aux_bytes_per_layer_per_token = 180u;
    cfg.prefix_grain_tokens           = kPrefixGrainTokens;
    cfg.allow_per_entry_state_pin     = false;
    cfg.hbm_bytes_per_card            = kGaudi2HbmBytesPerCard;
    cfg.kv_hbm_budget_bytes_per_card  = kv_hbm_budget_bytes_per_card;

    TokenCyclicKvPlan plan{};
    (void)build(cfg, plan);
    return plan;
}

TokenCyclicKvPlan TokenCyclicKvPlan::qwen4_35b_a3b_tp4(
    uint64_t kv_hbm_budget_bytes_per_card) noexcept {
    // 10 SparseGQA layers (`models/qwen4_35b_a3b.json`):
    //   2 * 4 kv_heads * 128 head_dim = 1024 elems INT4 (512 B) + group-32 BF16 scales (64 B)
    //   = 576 B/layer/tok -> 5,760 B/tok cluster-wide -> 1,440 B/tok/card on TP4.
    TokenCyclicKvConfig cfg{};
    cfg.world_size                    = 4u;
    cfg.num_kv_layers                 = 10u;
    cfg.quant_dim_per_layer           = 1024u;
    cfg.quant_bits                    = 4u;
    cfg.group_size                    = 32u;
    cfg.scale_bytes                   = 2u;
    cfg.unquant_bf16_dim_per_layer    = 0u;
    cfg.aux_bytes_per_layer_per_token = 0u;
    cfg.prefix_grain_tokens           = kPrefixGrainTokens;
    cfg.allow_per_entry_state_pin     = false;
    cfg.hbm_bytes_per_card            = kGaudi2HbmBytesPerCard;
    cfg.kv_hbm_budget_bytes_per_card  = kv_hbm_budget_bytes_per_card;

    TokenCyclicKvPlan plan{};
    (void)build(cfg, plan);
    return plan;
}

uint64_t TokenCyclicKvPlan::count_blocks_owned_by_rank(uint64_t total_tokens,
                                                       uint32_t rank) const noexcept {
    if (!valid_ || rank >= world_size_ || total_tokens == 0ULL) {
        return 0ULL;
    }
    const uint64_t total_blks = (total_tokens + kPrefixGrainTokens - 1ULL) / kPrefixGrainTokens;
    const uint64_t ws64       = static_cast<uint64_t>(world_size_);
    const uint64_t full       = total_blks / ws64;
    const uint64_t rem        = total_blks % ws64;
    return full + ((static_cast<uint64_t>(rank) < rem) ? 1ULL : 0ULL);
}

} // namespace banz
