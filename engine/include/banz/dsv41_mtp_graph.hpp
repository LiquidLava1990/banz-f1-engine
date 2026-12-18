#pragma once

// Standalone 3-stage DSpark / MTP (nextn=5) draft graph contract and backbone hidden-state tap specification
// for DeepSeek-V4.1-Flash-1214. Pure CPU metadata, weight inventory validation, bidirectional draft plus
// sliding-window attention mask construction, KV ring rollback planning, and per-stage memory sizing.

#include "banz/bnzw_loader.hpp"
#include "banz/dsv41_weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::dsv41::mtp {

inline constexpr uint32_t kDefaultMtpStages        = kDefaultMtpLayers; // 3 stages: mtp.0..2
inline constexpr uint32_t kDefaultMtpTp            = 4u;
inline constexpr uint32_t kDefaultMtpRoutedExperts = 128u;
inline constexpr uint32_t kDefaultMtpTopK          = 3u;
inline constexpr uint32_t kDefaultMtpSlidingWindow = 128u;
inline constexpr uint32_t kDefaultMtpRingSize      = 160u;
inline constexpr uint32_t kDefaultMtpBlockSize     = 5u;
inline constexpr int32_t  kDefaultMtpNoiseTokenId  = 128799;
inline constexpr uint32_t kDefaultMtpHidden        = 5120u;
inline constexpr uint32_t kDefaultMtpTapCount      = 3u;
inline constexpr uint32_t kDefaultMtpConcatHidden  = kDefaultMtpHidden * kDefaultMtpTapCount; // 15360
inline constexpr uint32_t kDefaultMtpMarkovRank    = 256u;
inline constexpr uint32_t kDefaultMtpVocab         = 129280u;
inline constexpr uint32_t kDefaultMtpHcMult        = 4u;
inline constexpr uint32_t kDefaultMtpNumHeads      = 64u;
inline constexpr uint32_t kDefaultMtpNumKvHeads    = 1u;
inline constexpr uint32_t kDefaultMtpHeadDim       = 512u;
inline constexpr uint32_t kDefaultMtpQLoraRank     = 1280u;
inline constexpr uint32_t kDefaultMtpKvLoraRank    = 512u;
inline constexpr uint32_t kDefaultMtpOGroups       = 8u;
inline constexpr uint32_t kDefaultMtpOLoraRank     = 1024u;
inline constexpr uint32_t kDefaultMtpMoeInter      = 2304u;
inline constexpr uint32_t kDefaultMtpSharedInter   = 2304u;
inline constexpr uint32_t kDefaultMtpScaleBlock    = 32u;
inline constexpr uint32_t kDefaultMtpMaxSlots      = 24u;
inline constexpr uint32_t kDefaultBackboneLayers   = 40u;
inline constexpr uint32_t kSharedExpertPieceCount  = 6u; // w1/w2/w3 x (weight, scale)

inline constexpr std::array<uint32_t, kDefaultMtpTapCount> kDefaultMtpTargetLayers = {37u, 38u, 39u};

// Controls which shared-expert piece entries are required when validating an MTP tensor inventory.
enum class SharedExpertInventoryMode : uint8_t {
    OwnRankOnly = 0u, // Exact per-rank .bnzw TOC entries (670 for TP4).
    WithPeerPieces,   // Own rank entries plus peer ranks' "<name>@r<peer>" shared pieces (670 + 3*6*(tp-1) = 724).
    MergedCardMap,    // Full merge_card_weights map: own entries plus "<name>@r<r>" for all r in [0, tp) (742).
};

struct MtpTensorMeta {
    ge::BnzwDType        dtype = ge::BnzwDType::U8;
    std::vector<int64_t> shape;
};

using TensorInventory = std::unordered_map<std::string, MtpTensorMeta>;

// Builds a TensorInventory from a parsed .bnzw manifest (all entries, or only those starting with `prefix`).
TensorInventory inventory_from_manifest(const ge::BnzwManifest& manifest, const std::string& prefix = {});

// Builds a TensorInventory from an uploaded/merged BnzwWeightMap.
TensorInventory inventory_from_weight_map(const ge::BnzwWeightMap& weights, const std::string& prefix = {});

// One expected tensor belonging to an MTP stage (or a peer shared-expert piece).
struct MtpTensorSpec {
    std::string          name;
    std::string          slot_key; // Engine-style op/param key, e.g. "mtp.0.mla_q_norm|weight" or tensor name for Source.
    ge::BnzwDType        dtype = ge::BnzwDType::BF16;
    std::vector<int64_t> shape;
    SlotUse              use = SlotUse::Param;
};

// Configurable model dimensions for the 3-stage DSpark / MTP drafter.
struct MtpModelDims {
    uint32_t num_stages        = kDefaultMtpStages;
    uint32_t tp                = kDefaultMtpTp;
    uint32_t rank              = 0u;
    uint32_t n_routed_experts  = kDefaultMtpRoutedExperts;
    uint32_t top_k             = kDefaultMtpTopK;
    uint32_t sliding_window    = kDefaultMtpSlidingWindow;
    uint32_t ring_size         = kDefaultMtpRingSize;
    uint32_t block_size        = kDefaultMtpBlockSize;
    int32_t  noise_token_id    = kDefaultMtpNoiseTokenId;
    uint32_t hidden            = kDefaultMtpHidden;
    uint32_t tap_count         = kDefaultMtpTapCount;
    uint32_t markov_rank       = kDefaultMtpMarkovRank;
    uint32_t vocab             = kDefaultMtpVocab;
    uint32_t hc_mult           = kDefaultMtpHcMult;
    uint32_t num_heads         = kDefaultMtpNumHeads;
    uint32_t num_kv_heads      = kDefaultMtpNumKvHeads;
    uint32_t head_dim          = kDefaultMtpHeadDim;
    uint32_t q_lora_rank       = kDefaultMtpQLoraRank;
    uint32_t kv_lora_rank      = kDefaultMtpKvLoraRank;
    uint32_t o_groups          = kDefaultMtpOGroups;
    uint32_t o_lora_rank       = kDefaultMtpOLoraRank;
    uint32_t moe_intermediate  = kDefaultMtpMoeInter;
    uint32_t shared_inter      = kDefaultMtpSharedInter;
    uint32_t scale_block       = kDefaultMtpScaleBlock;
};

// Validated shapes, tensor names, and op sequence for one MTP stage (stage = 0, 1, or 2).
struct MtpStageSpec {
    uint32_t stage            = 0u;
    uint32_t num_stages       = kDefaultMtpStages;
    uint32_t tp               = kDefaultMtpTp;
    uint32_t rank             = 0u;
    uint32_t n_routed_experts = kDefaultMtpRoutedExperts;
    uint32_t top_k            = kDefaultMtpTopK;
    uint32_t local_experts    = kDefaultMtpRoutedExperts / kDefaultMtpTp;
    uint32_t sliding_window   = kDefaultMtpSlidingWindow;
    uint32_t ring_size        = kDefaultMtpRingSize;
    uint32_t block_size       = kDefaultMtpBlockSize;
    int32_t  noise_token_id   = kDefaultMtpNoiseTokenId;
    uint32_t hidden           = kDefaultMtpHidden;
    uint32_t concat_hidden    = kDefaultMtpConcatHidden;
    uint32_t markov_rank      = kDefaultMtpMarkovRank;
    uint32_t vocab            = kDefaultMtpVocab;
    uint32_t hc_mult          = kDefaultMtpHcMult;
    uint32_t local_heads      = kDefaultMtpNumHeads / kDefaultMtpTp;
    uint32_t head_dim         = kDefaultMtpHeadDim;
    uint32_t q_lora_rank      = kDefaultMtpQLoraRank;
    uint32_t kv_lora_rank     = kDefaultMtpKvLoraRank;
    uint32_t o_lora_local     = (kDefaultMtpOGroups * kDefaultMtpOLoraRank) / kDefaultMtpTp;
    uint32_t o_group_dim      = (kDefaultMtpNumHeads / kDefaultMtpOGroups) * kDefaultMtpHeadDim;
    uint32_t moe_intermediate = kDefaultMtpMoeInter;
    uint32_t shared_inter     = kDefaultMtpSharedInter;
    uint32_t shared_local     = kDefaultMtpSharedInter / kDefaultMtpTp;
    uint32_t scale_block      = kDefaultMtpScaleBlock;
    bool     has_main_proj    = false;
    bool     has_output_heads = false;

    std::string                prefix;           // "mtp.<stage>."
    std::string                shared_prefix;    // "mtp.<stage>.ffn.shared_experts."
    std::vector<uint32_t>      local_expert_ids; // e = tp * l + rank, l in [0, local_experts)
    std::vector<std::string>   op_names;         // Mirrors engine/src/layer_graph.cpp dsv41 op names.
    std::vector<MtpTensorSpec> tensors;          // Exact own-rank tensors in canonical order.
    std::vector<MtpTensorSpec> shared_base;      // The 6 base shared-expert tensors (without "@r<rank>").

    static bool make(const MtpModelDims& dims, uint32_t stage, MtpStageSpec& out, std::string* err = nullptr);
    static bool make(uint32_t stage, MtpStageSpec& out, std::string* err = nullptr,
                     uint32_t tp = kDefaultMtpTp, uint32_t rank = 0u);

    bool validate(std::string* err = nullptr) const;
};

// Per-stage sliding-window KV ring state after rolling back rejected draft tokens.
struct StageKvRollback {
    uint32_t              stage                 = 0u;
    uint32_t              prior_committed_len   = 0u;
    uint32_t              prior_written_len     = 0u;
    uint32_t              new_committed_len     = 0u;
    uint32_t              retained_window_len   = 0u;
    uint32_t              window_start_pos      = 0u;
    uint32_t              window_start_ring_row = 0u;
    uint32_t              write_ring_row        = 0u;
    uint32_t              truncated_count       = 0u;
    bool                  wrapped               = false;
    std::vector<uint32_t> truncated_ring_rows; // Physical ring rows discarded: (committed_len + accepted + i) % ring.
};

// Lockstep KV ring rollback plan across all 3 MTP stages.
// Truncates the speculative draft tail from (committed_len + draft_depth) back to (committed_len + accepted),
// leaving write_ring_row positioned for the subsequent bonus-token commit.
struct KvRollbackPlan {
    bool                         valid             = false;
    uint32_t                     prior_committed   = 0u;
    uint32_t                     accepted          = 0u;
    uint32_t                     draft_depth       = 0u;
    uint32_t                     truncated_count   = 0u;
    uint32_t                     new_committed_len = 0u;
    uint32_t                     sliding_window    = 0u;
    uint32_t                     ring_size         = 0u;
    std::vector<StageKvRollback> stages;
    std::string                  error;
};

// Computes exact ring-position truncation across `num_stages` sliding-window KV caches.
KvRollbackPlan compute_kv_rollback_plan(uint32_t committed_len, uint32_t accepted, uint32_t draft_depth,
                                        uint32_t sliding_window = kDefaultMtpSlidingWindow,
                                        uint32_t ring_size      = kDefaultMtpRingSize,
                                        uint32_t num_stages     = kDefaultMtpStages);

// Describes the post-layer hidden-state tap at backbone layers {37, 38, 39}:
//   each layer yields [k, 5120] BF16 -> concatenated along columns to [k, 15360] BF16 for mtp.0.main_proj.
struct HiddenTapSpec {
    std::array<uint32_t, kDefaultMtpTapCount> target_layer_ids = kDefaultMtpTargetLayers;
    uint32_t                                  hidden_per_layer = kDefaultMtpHidden;
    uint32_t                                  concat_hidden    = kDefaultMtpConcatHidden;
    uint32_t                                  num_stages       = kDefaultMtpStages;
    uint32_t                                  sliding_window   = kDefaultMtpSlidingWindow;
    uint32_t                                  ring_size        = kDefaultMtpRingSize;
    ge::BnzwDType                             dtype            = ge::BnzwDType::BF16;

    uint64_t bytes_per_layer_row() const noexcept;
    uint64_t bytes_per_concat_row() const noexcept;
    uint64_t tap_buffer_bytes(uint32_t num_tokens) const noexcept;
    bool     is_tap_layer(uint32_t layer_id) const noexcept;
    int32_t  tap_slot_index(uint32_t layer_id) const noexcept;
    uint32_t concat_col_offset(uint32_t layer_id) const noexcept;
    bool     validate(uint32_t backbone_num_layers = kDefaultBackboneLayers, std::string* err = nullptr) const;

    KvRollbackPlan kv_rollback_plan(uint32_t committed_len, uint32_t accepted, uint32_t draft_depth) const;
};

// Deterministic bidirectional draft + sliding-window attention mask over a physical KV ring.
// Each of the `draft_depth` draft queries attends to the latest min(committed_len, sliding_window)
// committed KV rows plus all `draft_depth` draft rows.
struct DraftAttnMask {
    bool                  valid             = false;
    uint32_t              queries           = 0u; // draft_depth
    uint32_t              keys              = 0u; // ring_size
    uint32_t              committed_len     = 0u;
    uint32_t              sliding_window    = 0u;
    uint32_t              window_len        = 0u; // min(committed_len, sliding_window)
    uint32_t              total_active_keys = 0u; // window_len + draft_depth
    std::vector<uint8_t>  allow;                  // Row-major [queries * keys], 1 = attend, 0 = mask out.
    std::vector<uint32_t> active_ring_rows;       // Ascending logical order: window rows then draft rows.
    std::vector<uint32_t> draft_ring_rows;        // Physical ring rows for the `draft_depth` draft tokens.
    std::string           error;

    bool at(uint32_t query, uint32_t ring_row) const noexcept {
        if (query >= queries || ring_row >= keys) return false;
        return allow[static_cast<size_t>(query) * static_cast<size_t>(keys) + static_cast<size_t>(ring_row)] != 0u;
    }
};

DraftAttnMask build_draft_attn_mask(uint32_t committed_len, uint32_t draft_depth,
                                    uint32_t sliding_window = kDefaultMtpSlidingWindow,
                                    uint32_t ring_size      = kDefaultMtpRingSize);

// Exact byte-level KV ring buffer layout for one MTP stage across `max_slots` concurrent sequences.
struct MtpKvRingLayout {
    uint32_t stage              = 0u;
    uint32_t max_slots          = 0u;
    uint32_t ring_rows          = kDefaultMtpRingSize;
    uint32_t kv_row_elems       = kDefaultMtpKvLoraRank;
    uint32_t elem_bytes         = 2u; // BF16
    uint64_t bytes_per_row      = 0u;
    uint64_t bytes_per_slot     = 0u;
    uint64_t total_stage_bytes  = 0u;
    uint64_t stage_offset_bytes = 0u; // 256-byte aligned offset inside a contiguous multi-stage KV ring arena.
};

struct MtpMemoryFootprint {
    uint32_t                     max_slots             = 0u;
    uint32_t                     num_stages            = 0u;
    uint32_t                     ring_rows             = 0u;
    uint64_t                     kv_bytes_per_slot_all = 0u;
    uint64_t                     total_kv_ring_bytes   = 0u;
    uint64_t                     tap_scratch_bytes     = 0u;
    uint64_t                     total_bytes           = 0u;
    std::vector<MtpKvRingLayout> stages;
};

struct MtpValidationReport {
    bool                     ok             = false;
    size_t                   expected_count = 0u;
    size_t                   matched_count  = 0u;
    std::vector<std::string> missing;
    std::vector<std::string> mismatched;
    std::string              error;
};

// Complete 3-stage MTP draft graph plan: validated stage specs, hidden-state tap contract,
// tensor inventory checker, mask generator, rollback planner, and KV ring memory footprint.
struct MtpGraphPlan {
    uint32_t                     tp              = kDefaultMtpTp;
    uint32_t                     rank            = 0u;
    uint32_t                     max_slots       = kDefaultMtpMaxSlots;
    uint32_t                     sliding_window  = kDefaultMtpSlidingWindow;
    uint32_t                     ring_size       = kDefaultMtpRingSize;
    uint32_t                     max_draft_depth = kDefaultMtpBlockSize;
    MtpModelDims                 dims{};
    std::vector<MtpStageSpec>    stages;
    HiddenTapSpec                tap{};
    std::vector<MtpKvRingLayout> kv_rings;
    uint64_t                     total_kv_ring_bytes = 0u;
    uint64_t                     tap_scratch_bytes   = 0u;

    static bool build(const MtpModelDims& dims, uint32_t max_slots, MtpGraphPlan& out, std::string* err = nullptr);
    static bool build(uint32_t max_slots, MtpGraphPlan& out, std::string* err = nullptr,
                      uint32_t tp = kDefaultMtpTp, uint32_t rank = 0u,
                      uint32_t sliding_window = kDefaultMtpSlidingWindow,
                      uint32_t ring_size      = kDefaultMtpRingSize);

    size_t                     expected_tensor_count(SharedExpertInventoryMode mode = SharedExpertInventoryMode::WithPeerPieces) const noexcept;
    std::vector<MtpTensorSpec> required_tensors(SharedExpertInventoryMode mode = SharedExpertInventoryMode::WithPeerPieces) const;

    MtpValidationReport validate_inventory(const TensorInventory& inv,
                                           SharedExpertInventoryMode mode = SharedExpertInventoryMode::WithPeerPieces) const;
    MtpValidationReport validate_weight_map(const ge::BnzwWeightMap& weights,
                                            SharedExpertInventoryMode mode = SharedExpertInventoryMode::MergedCardMap) const;

    DraftAttnMask      build_draft_attn_mask(uint32_t committed_len, uint32_t draft_depth) const;
    KvRollbackPlan     kv_rollback_plan(uint32_t committed_len, uint32_t accepted, uint32_t draft_depth) const;
    MtpMemoryFootprint memory_footprint() const;
    MtpMemoryFootprint memory_footprint_for_slots(uint32_t slots) const;
};

} // namespace banz::dsv41::mtp
