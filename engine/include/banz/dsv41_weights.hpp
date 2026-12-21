#pragma once

// The weights a DeepSeek V4.1 1214 step reads (docs/plans/dsv41-step-driver.md step 5): B4's pack tensors behind
// every GEMM B matrix and every TPC weight parameter of the 1214 lowering, with the dtype and shape the launch reads.
// B4's pack keeps model.py's names (`layers.L.attn.wq_a.weight`), so LayerGraph::bind_weights (Hugging Face names) is
// not used for the 1214. Owner ruling 12-16 11:3x PM ET: no BF16 weight copy anywhere. A GEMM whose weight is stored
// in FP8 (E4M3 with E8M0 per 32 x 32 block) or FP4 (E2M1 with E8M0 per 32 along K) reads its B matrix as BF16 tiles
// that P1's kernels expand on chip from the stored pieces (`gemm_sources`); the BF16 and FP32 tensors bind as stored.
// Everything takes the TP world and rank from the compiled graph (TP4, dual TP4 and TP8).

#include "banz/activation_plan.hpp"
#include "banz/bnzw_loader.hpp"
#include "banz/dsv41_moe_layout.hpp"
#include "banz/layer_graph.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::weights {
struct DmaOps;
} // namespace banz::weights

namespace banz::dsv41 {

// How a step reads a slot's tensor.
enum class SlotUse : uint8_t {
    GemmB = 0u, // a GEMM's B matrix stored in BF16, [out, in] read with trans_b (LiveStepBuffers::op_weight_vas)
    Param,      // a TPC weight parameter, key "L<n>.<op>|<param>" or "<op>|<param>"
    Source,     // a stored piece (weight or scale) a dequant launch reads; key and tensor are the uploaded name
};

struct WeightSlot {
    std::string          key;    // "L<n>.<op>" (GemmB), "L<n>.<op>|<param>" (Param), the tensor name (Source)
    std::string          tensor; // uploaded tensor name; a shared expert piece is "<name>@r<rank>" (dsv41_upload)
    ge::BnzwDType        dtype = ge::BnzwDType::BF16;
    std::vector<int64_t> shape;  // as the TOC lists it
    SlotUse              use   = SlotUse::Param;
};

// How the stored pieces of an expanded GEMM's B matrix hold their values.
enum class Expand : uint8_t {
    Fp8Block32 = 0u, // weight F8_E4M3 [rows, cols], scale F8_E8M0 [rows / 32, cols / 32] (P1 contract K1)
    Fp4K32,          // weight I8 [rows, cols / 2] (two E2M1 a byte, low nibble first), scale F8_E8M0 [rows, cols / 32]
};

// One stored piece of a B matrix: rows [row, row + rows) and columns [col, col + cols) of B.
struct BPiece {
    std::string weight;
    std::string scale;
    int64_t     row = 0, col = 0, rows = 0, cols = 0;
};

// A GEMM whose B matrix [n, k] (n counts the batch, read with trans_b) is expanded on chip per tile; its pieces, in
// B order, tile B exactly once.
struct GemmSource {
    std::string         key;  // "L<n>.<op>", as LiveStepBuffers::op_weight_vas keys the GEMM record
    Expand              expand = Expand::Fp8Block32;
    int64_t             n = 0, k = 0;
    std::vector<BPiece> pieces;
};

// The routed experts the graph's rank holds: world * l + rank at the whole intermediate under kEpLocalExperts (96 x
// 2304 at TP4), every expert at a 1 / world slice of it under kTpShardedExperts (384 x 576 at TP4).
MoeRankShard moe_rank_shard(const ge::LayerGraph& graph);

// The same from a spec, before any graph is compiled.
MoeRankShard moe_rank_shard(const ge::ModelGraphSpec& spec, uint32_t world, uint32_t rank);

// The model's routed expert grid at `world` ranks, as read_moe_pack_layout checks a pack against.
MoeModelDims moe_model_dims(const ge::ModelGraphSpec& spec, uint32_t world);

// Every expanded GEMM of a compiled 1214 graph at its rank and TP world: qkv_a (wq_a rows then wkv rows), q_b, wo_b,
// the shared expert up (w1 then w3, each from every rank's piece in rank order) and down (w2 pieces by columns), and
// the local experts MoeRankShard::expert_id(l) (up: w1 rows then w3 rows per expert; down: w2 per expert).
std::vector<GemmSource> gemm_sources(const ge::LayerGraph& graph);

// Every slot of a compiled 1214 graph (its layers, the embedding and the head): the BF16 GEMM B matrices, the TPC
// weight parameters, and the weight and scale of every piece of gemm_sources(graph).
std::vector<WeightSlot> weight_slots(const ge::LayerGraph& graph);

struct WeightAddrs {
    std::unordered_map<std::string, uint64_t> op_weight_vas; // GemmB slots (LiveStepBuffers::op_weight_vas)
    std::unordered_map<std::string, uint64_t> params;        // "L<n>.<op>|<param>" or "<op>|<param>"
    std::unordered_map<std::string, uint64_t> sources;       // Source slots by tensor name
};

// Every slot's address from the uploaded name to device view map (UploadReport::weights, or merge_card_weights for
// a card with the shared expert pieces). Refuses, naming the slot, a tensor that is missing or whose dtype or shape
// differs from the slot.
bool bind_slots(const std::vector<WeightSlot>& slots, const ge::BnzwWeightMap& weights, WeightAddrs& out,
                std::string* err);

// act::WeightVa over a copy of the bound parameter addresses: the record's layer and its op name up to the first '/'
// pick the slot; 0 when none is bound.
act::WeightVa weight_va(const WeightAddrs& addrs);

// The engram gate's qk_w of layer L, "layers.L.engram.qk_w": q_weight * k_weight in FP32 [hc_mult, hidden], the
// product model.py Engram.forward uses (exact: BF16 times BF16 fits FP32). The pack stores only the two BF16 vectors.
std::string engram_qk_name(uint32_t layer);

// For every engram layer of `graph` (an `engram_gate` op): reads q_weight and k_weight back from the uploaded
// `map`, uploads their FP32 product through `ops` into a new device buffer and adds it to `map` under
// engram_qk_name, so bind_slots binds it like a stored tensor. `made` gets each buffer's address (the caller takes
// ownership). Refuses, naming it, a missing vector or one that is not BF16 [hc_mult, hidden].
bool derive_engram_qk(const ge::LayerGraph& graph, weights::DmaOps& ops, ge::BnzwWeightMap& map,
                      std::vector<uint64_t>& made, std::string* err);

// Number of DSpark/MTP stages packed under "mtp.0." .. "mtp.2." in the 1214 checkpoint.
constexpr uint32_t kDefaultMtpLayers = 3u;

// True when raw enables DSpark/MTP upload: a positive integer (> 0) or "auto" (case-insensitive, surrounding ASCII
// whitespace ignored). Null, empty, "0", negative, overflow and unrecognized strings return false.
bool parse_nextn_enabled(const char* raw);

// True when BANZ_DSV41_NEXTN enables DSpark/MTP upload (off by default: 0 extra HBM bytes).
bool mtp_upload_enabled();

// "mtp.0.", ..., "mtp.<nextn_layers - 1>." (empty when nextn_layers == 0).
std::vector<std::string> mtp_layer_prefixes(uint32_t nextn_layers = kDefaultMtpLayers);

// "mtp.0.ffn.shared_experts.", ..., "mtp.<nextn_layers - 1>.ffn.shared_experts." (empty when nextn_layers == 0).
std::vector<std::string> mtp_shared_prefixes(uint32_t nextn_layers = kDefaultMtpLayers);

// Count of entries in `weights.by_name` whose key starts with "mtp." (includes "@r<rank>" piece entries after
// merge_card_weights).
size_t count_mtp_tensors(const ge::BnzwWeightMap& weights);

}  // namespace banz::dsv41
