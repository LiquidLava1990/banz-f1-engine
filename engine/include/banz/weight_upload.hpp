// Weight upload from .bnzw packs (tools/banz_pack.py format) into one card's HBM.
//
// plan_rank_upload() finds the rank's pack file (pack folder: manifest.json "ranks"; or a .bnzw path, checked
// against a manifest.json beside it), reads its TOC and any sidecar folders (manifest.tsv + weights.bf16 or
// weights.f32), checks the pack against the plan's TP and EP sharding, gives every tensor its HBM offset inside
// the rank's weights region, and checks weights plus the plan's other HBM needs against the budget. With no
// prefix filter the region mirrors the pack's 256 B aligned data layout (as BnzwLoader::build_weight_views
// does), so a pack streams as one contiguous span; a prefix subset drops the skipped tensors' slots; sidecars
// follow the pack. Planning allocates nothing.
//
// upload_rank() refuses an over-budget plan before allocating, streams every span through rotating staging
// slots (async submit, wait before a slot is reused), checks each pack tensor's CRC32 as its bytes pass (one
// CRC pass, combined per tensor and per span), reads the device bytes back and compares CRC32 per span, and
// returns the device views for LayerGraph::bind_weights. op_weight_vas() turns the bound graph into
// LiveStepBuffers::op_weight_vas.
#pragma once

#include "banz/bnzw_loader.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ge {
class DirectScalCard;
struct HbmAlloc;
struct HbmBudgetBreakdown;
struct WeightBindingTable;
} // namespace ge

namespace banz::weights {

inline constexpr uint64_t kRegionAlign = 256u;

// ---------------------------------------------------------------- pack folder manifest (manifest.json)
struct PackRankFile {
    uint32_t    rank          = 0u;
    std::string file;              // file name inside the pack folder
    uint64_t    file_bytes    = 0u;
    uint64_t    data_bytes    = 0u;
    uint32_t    tensor_count  = 0u;
    bool        has_toc_crc32 = false;
    uint32_t    toc_crc32     = 0u;
};

struct PackManifest {
    std::string               dir;
    std::string               model_id;
    std::string               model_spec;
    uint32_t                  world_size = 1u;
    bool                      ep         = false;
    std::string               moe_layout; // "moe_layout" (banz/dsv41_moe_layout.hpp); empty when absent
    std::vector<PackRankFile> ranks;

    const PackRankFile* rank_entry(uint32_t rank) const noexcept;
    const PackRankFile* file_entry(const std::string& file_name) const noexcept;
};

bool read_pack_manifest(const std::string& dir, PackManifest& out, std::string* err);

// ---------------------------------------------------------------- placement plan
// At TP >= 2 an expert parallel pack needs ep_mode "ep_local_experts", the rule LayerGraph::bind_weights binds:
// global expert e on rank e % TP, per-expert tensors by global id, stacked tensors holding experts rank,
// rank + TP, ... in order. Each expert slice of the TOC is checked against that rule.
struct ShardingRules {
    uint32_t    world_size       = 1u;     // TP of the compiled plan
    uint32_t    rank             = 0u;     // this card's rank
    std::string ep_mode          = "none"; // ModelGraphSpec::sharding.ep_mode
    uint32_t    n_routed_experts = 0u;     // spec ffn.moe.n_routed_experts (0: the global count is not checked)
    // A TP-sharded MoE pack (moe_layout "tp<W>_shard_<I>..."): every rank holds a 1 / TP slice of every
    // "layers.L.ffn.experts.E" tensor, by global id. Experts outside the layers (the MTP block) stay EP.
    bool        tp_sharded_moe   = false;
};

struct HbmBudget {
    uint64_t capacity_bytes = 0u; // usable HBM per card
    uint64_t reserved_bytes = 0u; // the plan's non-weight HBM: KV, recurrent state, activations, workspaces
};

// Budget from the compile report (CompileVerificationReport::hbm): capacity = budget_limit_bytes,
// reserved = kv_cache + recurrent_cow + activations + workspaces (weights come from the pack itself).
HbmBudget budget_from_plan(const ge::HbmBudgetBreakdown& hbm);

struct TensorPlacement {
    std::string          name;
    uint64_t             hbm_offset = 0u; // from the weights region base
    uint64_t             bytes      = 0u;
    ge::BnzwDType        dtype      = ge::BnzwDType::U8;
    std::vector<int64_t> shape;
    bool                 has_crc32  = false;
    uint32_t             crc32      = 0u;
};

// One contiguous file range landing at one region offset.
struct UploadSpan {
    std::string file;
    uint64_t    file_offset = 0u;
    uint64_t    bytes       = 0u;
    uint64_t    hbm_offset  = 0u;
};

struct PlacementPlan {
    std::string                  pack_file;
    uint32_t                     rank           = 0u;
    uint32_t                     world_size     = 1u;
    uint64_t                     weights_bytes  = 0u; // region size, 256 B aligned
    uint64_t                     reserved_bytes = 0u;
    uint64_t                     peak_hbm_bytes = 0u; // weights + reserved
    uint64_t                     budget_bytes   = 0u;
    bool                         fits           = false;
    std::vector<TensorPlacement> tensors; // ascending hbm_offset
    std::vector<UploadSpan>      spans;   // ascending hbm_offset
};

struct PlanRequest {
    std::string              pack;          // pack folder (manifest.json) or a rank .bnzw file
    std::vector<std::string> sidecar_dirs;  // folders with manifest.tsv + weights.bf16|weights.f32
    std::vector<std::string> only_prefixes; // empty: every tensor; else LayerGraph::bnzw_selective_prefixes()
    ShardingRules            sharding;
    HbmBudget                budget;
};

bool        plan_rank_upload(const PlanRequest& req, PlacementPlan& out, std::string* err);
std::string format_budget(const PlacementPlan& plan); // "rank 0: weights 1.81 GiB + plan 0.00 GiB = ..."
// The region is 256 B aligned, spans are ascending, disjoint and inside it, and every tensor view lies inside one
// span (checked by subtraction, no wrap). plan_rank_upload ends with it; upload_rank repeats it before allocating.
bool        validate_plan(const PlacementPlan& plan, std::string* err);

// ---------------------------------------------------------------- upload
// DMA backend hooks (the card backend and the CPU simulator fill the same hooks).
//
// A wait that fails (a PDMA timeout) can leave a transfer in flight that still reads its staging buffer and
// writes the region. upload_rank then never releases the region at once: it asks `abort` to stop every transfer
// up to the ticket (true only when none can still run), and otherwise hands the region to `release_after`, which
// frees it, and lets the staging buffers be reused or unmapped, only after a later wait covering that ticket
// succeeds or an abort is confirmed. `staging` returns nullptr for a slot whose last transfer is unconfirmed.
struct DmaOps {
    std::function<bool(uint64_t bytes, uint64_t& va, std::string* err)>                                 alloc;
    std::function<void(uint64_t va)>                                                                    release;
    std::function<uint8_t*(uint32_t slot)>                                                              staging;
    std::function<bool(uint32_t slot, uint64_t dst_va, uint64_t bytes, uint64_t& ticket, std::string*)> submit_h2d;
    std::function<bool(uint64_t ticket, std::string* err)>                                              wait; // all <= ticket
    std::function<bool(uint64_t src_va, uint8_t* dst, uint64_t bytes, std::string* err)>                read_back;
    std::function<bool(uint64_t ticket, std::string* err)>                                              abort; // all <= ticket
    std::function<void(uint64_t va, uint64_t ticket)>                                                   release_after;
    uint32_t slots       = 2u;          // staging buffers in rotation
    uint64_t chunk_bytes = 64ull << 20; // bytes per DMA submit (each staging buffer's size)
};

struct UploadReport {
    uint64_t          region_va          = 0u; // owned by the DmaOps backend (CardDma::take to keep it)
    uint64_t          held_va            = 0u; // failed upload: region a DMA may still write (release_after owns it)
    uint64_t          bytes_copied       = 0u;
    uint32_t          chunks             = 0u;
    uint32_t          crc_verified       = 0u; // pack tensors whose TOC CRC32 matched while streaming
    uint32_t          read_back_verified = 0u; // spans whose device CRC32 matched the file bytes
    double            seconds            = 0.0;
    ge::BnzwWeightMap weights;                 // name -> device view (LayerGraph::bind_weights input)
};

bool upload_rank(const PlacementPlan& plan, const DmaOps& dma, bool verify_read_back, UploadReport& out,
                 std::string* err);

// LiveStepBuffers::op_weight_vas from a bound graph (LayerGraph::weight_bindings()): "L<layer_id>.<op>" for
// layer ops, "<op>" for prologue and epilogue ops -> the op's "weight" slot VA, else its first bound slot.
std::unordered_map<std::string, uint64_t> op_weight_vas(const ge::WeightBindingTable& table);

// ---------------------------------------------------------------- backends
// CPU stand-in for a card: first-fit allocations (a freed range is handed out again, as on a card). DMA copies
// run at wait(), as the engine reads a staging buffer after submit returns, so reusing a slot before its wait
// shows up as wrong bytes. Fault hooks for tests: timed-out waits, late completion, confirmed aborts.
class SimulatedHbm {
public:
    SimulatedHbm(uint64_t base_va, uint64_t capacity_bytes, uint64_t chunk_bytes, uint32_t slots);
    ~SimulatedHbm();
    SimulatedHbm(const SimulatedHbm&)            = delete;
    SimulatedHbm& operator=(const SimulatedHbm&) = delete;

    DmaOps         ops();
    const uint8_t* at(uint64_t va, uint64_t bytes) const; // nullptr when out of range
    uint32_t       allocations() const noexcept;          // allocations made so far
    uint32_t       live_allocations() const noexcept;     // allocations not yet freed
    uint32_t       stray_copies() const noexcept;         // copies that landed outside every allocation
    void           corrupt_after_copy(uint64_t va); // flips one device byte once DMA has landed (tests)
    void           time_out_waits(uint32_t count);  // the next `count` waits fail with nothing landed
    void           complete_in_flight();            // the queued copies land late, as a stuck PDMA finishing
    void           confirm_aborts(bool confirm);    // abort() stops the queued copies (default: cannot confirm)

private:
    struct State;
    std::unique_ptr<State> s_;
};

// Card backend: 4 KiB aligned staging buffers mapped with DirectScalCard::map_host, PDMA H2D through
// submit_pdma_async and wait_pdma_cg, read-back through a mapped bounce buffer and memcpy_d2h.
// Allocations not taken are freed when the CardDma is destroyed. The card path has no PDMA abort, so after a
// wait timeout the region and the staging buffers stay held until a later wait sees the transfer complete; a
// CardDma destroyed with a transfer still unconfirmed leaks them (with a stderr note) rather than free them.
class CardDma {
public:
    CardDma(ge::DirectScalCard& card, uint64_t chunk_bytes, uint32_t slots);
    ~CardDma();
    CardDma(const CardDma&)            = delete;
    CardDma& operator=(const CardDma&) = delete;

    bool         ready(std::string* err) const; // staging buffers mapped
    DmaOps       ops();
    ge::HbmAlloc take(uint64_t region_va);      // hands the weights region to the caller (free_hbm when done)

private:
    struct State;
    std::unique_ptr<State> s_;
};

} // namespace banz::weights
