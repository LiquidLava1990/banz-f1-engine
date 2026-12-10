// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Contiguous Sliding-Window Ring-Buffer KV Pool (`O_SAIL_RING_BUFFER_KV_1202`)
// and Token-Cyclic TP4/TP8 Sharded INT4 KV Planner (`K_WRIGHT_HBM_PER_CARD_1204`,
// `K_WRIGHT_CACHE_AUTOPSY_1204`).
//
// Clean-room C++20 module (`namespace banz`).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace banz {

// ============================================================================
// Constants (Gaudi 2 HBM2E + Prefix Cache Invariants)
// ============================================================================

inline constexpr uint32_t kPrefixGrainTokens     = 128u;
inline constexpr uint64_t kKvRingAlignBytes      = 128ULL;
inline constexpr uint64_t kGaudi2HbmBytesPerCard = 96ULL * 1024ULL * 1024ULL * 1024ULL; // 96 GiB

// ============================================================================
// Contiguous Sliding-Window Ring-Buffer KV Pool (`O_SAIL_RING_BUFFER_KV_1202`)
// ============================================================================
// Fixed `[max_seqs, window_size, kv_bytes_per_token]` contiguous circular HBM
// buffer per sequence. Eliminates TPC page-gather overhead on windowed layers by
// returning 1 or 2 contiguous `(va, len_bytes)` spans directly consumable by MME/TPC,
// with wrap-safe speculative-decoding cursor rollback (`rollback_to`).

struct KvRingSpan {
    uint64_t va             = 0ULL; // HBM virtual address of contiguous span start
    uint32_t start_slot     = 0u;   // Ring slot index in [0, window_size)
    uint32_t token_count    = 0u;   // Contiguous token count in this span
    uint64_t len_bytes      = 0ULL; // token_count * kv_bytes_per_token
    uint64_t logical_offset = 0ULL; // First logical token position covered by this span
};

struct KvRingSpanPair {
    std::array<KvRingSpan, 2> spans{};
    uint32_t count        = 0u;    // 0 (empty), 1 (single contiguous), or 2 (wrapped)
    uint32_t total_tokens = 0u;    // Sum of spans[0..count-1].token_count (<= window_size)
    uint64_t total_bytes  = 0ULL;  // Sum of spans[0..count-1].len_bytes
    bool     wrapped      = false; // true iff count == 2
};

struct KvRingSeqState {
    uint64_t logical_len    = 0ULL; // Current logical write cursor (total tokens logically present)
    uint64_t high_water_len = 0ULL; // Max logical_len written since reset (tracks ring overwrite)
    uint64_t committed_len  = 0ULL; // Highest committed logical position (<= logical_len)
    uint64_t window_start   = 0ULL; // Oldest still-intact logical position resident in ring
    uint32_t valid_tokens   = 0u;   // logical_len - window_start (<= window_size)
    uint32_t write_slot     = 0u;   // logical_len % window_size
    uint32_t oldest_slot    = 0u;   // window_start % window_size
    bool     active         = false;
};

class SlidingWindowRingPool {
public:
    SlidingWindowRingPool() = default;

    // Recommended ring capacity so writing `max_draft_k` speculative tokens past
    // `attn_window` never overwrites any of the `attn_window` committed context tokens.
    static constexpr uint32_t spec_safe_window_size(uint32_t attn_window,
                                                    uint32_t max_draft_k) noexcept {
        return attn_window + max_draft_k;
    }

    // Initialize fixed `[max_seqs, window_size, kv_bytes_per_token]` pool at `base_hbm_va`
    // (must be 128-byte aligned). Overflow-safe across all byte-stride multiplications.
    bool init(uint64_t base_hbm_va,
              uint32_t max_seqs,
              uint32_t window_size,
              uint64_t kv_bytes_per_token,
              bool     align_seq_stride_128 = false) noexcept;

    bool activate_seq(uint32_t seq) noexcept;
    bool reset_seq(uint32_t seq) noexcept;
    void reset_all() noexcept;

    // Non-mutating descriptor for writing `num_tokens` (<= window_size) starting at `write_slot`.
    bool write_spans(uint32_t seq, uint32_t num_tokens, KvRingSpanPair& out_spans) const noexcept;

    // Advance write cursor by `num_tokens` (<= window_size) and optionally emit the
    // 1 or 2 contiguous HBM write spans.
    bool append_tokens(uint32_t        seq,
                       uint32_t        num_tokens,
                       KvRingSpanPair* out_write_spans = nullptr) noexcept;

    // Prefill helper supporting arbitrary `total_tokens` (including `total_tokens > window_size`):
    // advances logical cursor by `total_tokens` and optionally returns the 1 or 2 contiguous
    // write spans covering only the retained tail `min(total_tokens, window_size)`.
    bool append_prefill_window(uint32_t        seq,
                               uint64_t        total_tokens,
                               KvRingSpanPair* out_tail_write_spans = nullptr) noexcept;

    // Zero-copy chronological read descriptor (0, 1, or 2 contiguous spans) covering
    // all intact resident tokens `[window_start, logical_len)`.
    bool read_spans(uint32_t seq, KvRingSpanPair& out_spans) const noexcept;

    // Zero-copy chronological read descriptor for any resident sub-range
    // `[logical_begin, logical_end)` within `[window_start, logical_len)`.
    bool read_range_spans(uint32_t        seq,
                          uint64_t        logical_begin,
                          uint64_t        logical_end,
                          KvRingSpanPair& out_spans) const noexcept;

    // Exact HBM virtual address for a single still-resident logical token position.
    bool token_va(uint32_t seq, uint64_t logical_pos, uint64_t& out_va) const noexcept;

    // Record committed logical position `pos` (`pos <= logical_len`).
    bool commit_to(uint32_t seq, uint64_t pos) noexcept;

    // Speculative-decode cursor rollback to logical position `pos` (`min_intact <= pos <= logical_len`).
    // Tracks `high_water_len` so wrapped draft tokens that overwrote older ring slots can NEVER
    // be exposed as corrupted context tokens. When `out_clobbered_tokens != nullptr`, writes how
    // many tokens from the nominal `[max(0, pos - window_size), pos)` window were lost to wrap
    // (always 0 pre-wrap or when provisioned with `spec_safe_window_size(attn_window, K)`).
    bool rollback_to(uint32_t  seq,
                     uint64_t  pos,
                     uint32_t* out_clobbered_tokens = nullptr) noexcept;

    bool     valid() const noexcept { return valid_; }
    uint64_t base_hbm_va() const noexcept { return base_hbm_va_; }
    uint32_t max_seqs() const noexcept { return max_seqs_; }
    uint32_t window_size() const noexcept { return window_size_; }
    uint64_t kv_bytes_per_token() const noexcept { return kv_bytes_per_token_; }
    uint64_t seq_stride_bytes() const noexcept { return seq_stride_bytes_; }
    uint64_t total_pool_bytes() const noexcept { return total_pool_bytes_; }
    uint64_t seq_base_va(uint32_t seq) const noexcept;
    const KvRingSeqState* state(uint32_t seq) const noexcept;

private:
    bool build_spans_from_slot(uint32_t        seq,
                               uint32_t        start_slot,
                               uint32_t        num_tokens,
                               uint64_t        logical_offset,
                               KvRingSpanPair& out_spans) const noexcept;

    bool                        valid_              = false;
    uint64_t                    base_hbm_va_        = 0ULL;
    uint32_t                    max_seqs_           = 0u;
    uint32_t                    window_size_        = 0u;
    uint64_t                    kv_bytes_per_token_ = 0ULL;
    uint64_t                    seq_stride_bytes_   = 0ULL;
    uint64_t                    total_pool_bytes_   = 0ULL;
    std::vector<KvRingSeqState> seqs_;
};

// ============================================================================
// Token-Cyclic TP4/TP8 Sharded INT4 KV Planner
// (`K_WRIGHT_HBM_PER_CARD_1204`, `K_WRIGHT_CACHE_AUTOPSY_1204`)
// ============================================================================
// Enforces:
//   - Strict 128-token prefix reuse grain (`kPrefixGrainTokens == 128`)
//   - Zero per-entry STATE pin LRU thrash (`allow_per_entry_state_pin` MUST be false)
//   - Cyclic rank ownership: `owner_rank(token_idx) = (token_idx / 128) % world_size`
//   - Exact per-card KV byte footprint & total cluster slot capacity calculation

struct TokenCyclicKvConfig {
    uint32_t world_size                    = 4u;                  // TP1, TP2, TP4, or TP8
    uint32_t num_kv_layers                 = 11u;                 // Attention/MLA layers storing KV
    uint32_t quant_dim_per_layer           = 512u;                // Quantized elements per layer/tok
    uint32_t quant_bits                    = 4u;                  // 4 (INT4), 8 (FP8/INT8), or 16 (BF16)
    uint32_t group_size                    = 32u;                 // Scale group size (for quant_bits < 16)
    uint32_t scale_bytes                   = 2u;                  // 2 (BF16/FP16) or 4 (FP32)
    uint32_t unquant_bf16_dim_per_layer    = 0u;                  // Optional unquantized BF16 tail (e.g. RoPE)
    uint32_t aux_bytes_per_layer_per_token = 180u;                // Optional DSA indexer key / block metadata
    uint32_t prefix_grain_tokens           = kPrefixGrainTokens;  // Must equal 128
    bool     allow_per_entry_state_pin     = false;               // Must be false (forbids W9 pin+LRU thrash)
    uint64_t hbm_bytes_per_card            = kGaudi2HbmBytesPerCard;
    uint64_t kv_hbm_budget_bytes_per_card  = 4831838208ULL;       // 4.5 GiB default KV slab budget/card
};

class TokenCyclicKvPlan {
public:
    static constexpr uint32_t kPrefixGrain = kPrefixGrainTokens;

    static constexpr bool is_valid_world_size(uint32_t world_size) noexcept {
        return world_size == 1u || world_size == 2u || world_size == 4u || world_size == 8u;
    }

    // Cyclic rank ownership at exact 128-token prefix reuse grain.
    static constexpr uint32_t owner_rank(uint64_t token_idx, uint32_t world_size) noexcept {
        return (world_size == 0u)
                   ? 0u
                   : static_cast<uint32_t>((token_idx / kPrefixGrainTokens) % world_size);
    }

    static constexpr uint64_t block_index(uint64_t token_idx) noexcept {
        return token_idx / kPrefixGrainTokens;
    }

    static constexpr uint64_t local_block_index(uint64_t token_idx, uint32_t world_size) noexcept {
        return (world_size == 0u)
                   ? 0ULL
                   : (token_idx / kPrefixGrainTokens) / static_cast<uint64_t>(world_size);
    }

    static constexpr uint32_t offset_in_block(uint64_t token_idx) noexcept {
        return static_cast<uint32_t>(token_idx % kPrefixGrainTokens);
    }

    static constexpr bool is_prefix_reuse_aligned(uint64_t prefix_tokens) noexcept {
        return (prefix_tokens % kPrefixGrainTokens) == 0ULL;
    }

    static constexpr uint64_t align_down_prefix_grain(uint64_t tokens) noexcept {
        return (tokens / kPrefixGrainTokens) * kPrefixGrainTokens;
    }

    static constexpr uint64_t align_up_prefix_grain(uint64_t tokens) noexcept {
        return ((tokens + kPrefixGrainTokens - 1ULL) / kPrefixGrainTokens) * kPrefixGrainTokens;
    }

    // Validate config and compute exact per-card bytes & total cluster slot capacity.
    static bool build(const TokenCyclicKvConfig& cfg, TokenCyclicKvPlan& out_plan) noexcept;

    // Presets matching `models/glm53_flash.json` (11 MLA+DSA layers, kv_lora_rank=512 INT4 g32)
    // and `models/qwen4_35b_a3b.json` (10 SparseGQA layers, 2*4*128=1024 INT4 g32).
    static TokenCyclicKvPlan glm53_flash_tp4(
        uint64_t kv_hbm_budget_bytes_per_card = 4831838208ULL) noexcept;
    static TokenCyclicKvPlan glm53_flash_tp8(
        uint64_t kv_hbm_budget_bytes_per_card = 4831838208ULL) noexcept;
    static TokenCyclicKvPlan qwen4_35b_a3b_tp4(
        uint64_t kv_hbm_budget_bytes_per_card = 6442450944ULL) noexcept;

    uint32_t owner_rank(uint64_t token_idx) const noexcept {
        return owner_rank(token_idx, world_size_);
    }

    uint64_t local_block_index(uint64_t token_idx) const noexcept {
        return local_block_index(token_idx, world_size_);
    }

    // Count how many 128-token blocks in `[0, total_tokens)` are owned by `rank`.
    uint64_t count_blocks_owned_by_rank(uint64_t total_tokens, uint32_t rank) const noexcept;

    bool     valid() const noexcept { return valid_; }
    uint32_t world_size() const noexcept { return world_size_; }
    uint32_t prefix_grain_tokens() const noexcept { return prefix_grain_tokens_; }
    bool     no_per_entry_state_pin() const noexcept { return no_per_entry_state_pin_; }
    bool     is_tp4_or_tp8_sharded() const noexcept { return world_size_ == 4u || world_size_ == 8u; }

    uint64_t bytes_per_layer_per_token() const noexcept { return bytes_per_layer_per_token_; }
    uint64_t cluster_bytes_per_token() const noexcept { return cluster_bytes_per_token_; }
    double   bytes_per_token_per_card() const noexcept { return bytes_per_token_per_card_; }
    uint64_t bytes_per_token_per_card_ceil() const noexcept { return bytes_per_token_per_card_ceil_; }
    uint64_t block_bytes_on_owner_card() const noexcept { return block_bytes_on_owner_card_; }

    uint64_t blocks_per_card() const noexcept { return blocks_per_card_; }
    uint64_t total_blocks_cluster() const noexcept { return total_blocks_cluster_; }
    uint64_t total_token_slots() const noexcept { return total_token_slots_; }

    uint64_t hbm_bytes_per_card() const noexcept { return hbm_bytes_per_card_; }
    uint64_t kv_hbm_budget_bytes_per_card() const noexcept { return kv_hbm_budget_bytes_per_card_; }
    uint64_t used_kv_hbm_bytes_per_card() const noexcept { return used_kv_hbm_bytes_per_card_; }
    uint64_t total_cluster_hbm_bytes() const noexcept { return total_cluster_hbm_bytes_; }
    uint64_t total_cluster_kv_bytes() const noexcept { return total_cluster_kv_bytes_; }

private:
    bool     valid_                         = false;
    uint32_t world_size_                    = 0u;
    uint32_t prefix_grain_tokens_           = kPrefixGrainTokens;
    bool     no_per_entry_state_pin_        = true;

    uint64_t bytes_per_layer_per_token_     = 0ULL;
    uint64_t cluster_bytes_per_token_       = 0ULL;
    double   bytes_per_token_per_card_      = 0.0;
    uint64_t bytes_per_token_per_card_ceil_ = 0ULL;
    uint64_t block_bytes_on_owner_card_     = 0ULL;

    uint64_t blocks_per_card_               = 0ULL;
    uint64_t total_blocks_cluster_          = 0ULL;
    uint64_t total_token_slots_             = 0ULL;

    uint64_t hbm_bytes_per_card_            = 0ULL;
    uint64_t kv_hbm_budget_bytes_per_card_  = 0ULL;
    uint64_t used_kv_hbm_bytes_per_card_    = 0ULL;
    uint64_t total_cluster_hbm_bytes_       = 0ULL;
    uint64_t total_cluster_kv_bytes_        = 0ULL;
};

} // namespace banz
