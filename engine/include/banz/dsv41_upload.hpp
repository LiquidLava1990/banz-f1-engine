// The uploads one card makes for a DeepSeek V4.1 1214 window (docs/plans/dsv41-step-driver.md step 5 and the owner
// ruling of 12-16 11:3x PM ET in section 2): B4's pack as stored, FP8 and FP4 weights never expanded in HBM, no
// sidecar. The card's own rank file gives the window layers and the globals. The other ranks' files give only the
// window layers' shared expert pieces: model.py runs the shared expert whole on every rank while the pack splits it
// by rank (rows of w1 and w3, columns of w2, in rank order; web GW_V113_DSV41_SHARED_PIECE_ORDER), so every card
// holds all 4 pieces and binds them as "<name>@r<rank>".
#pragma once

#include "banz/bnzw_loader.hpp"
#include "banz/dsv41_moe_layout.hpp"
#include "banz/weight_upload.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::dsv41 {

struct CardUpload {
    std::string          pack;                         // pack folder (manifest.json, rank<r>.bnzw)
    uint32_t             rank             = 0u;
    uint32_t             world            = 4u;
    std::vector<int32_t> layers;                       // window layers, e.g. {0, 1}
    std::string          ep_mode          = "ep_local_experts";
    uint32_t             n_routed_experts = 0u;        // 0: the global count is not checked
    // The pack's routed expert layout (read_moe_pack_layout). TP-sharded: every rank file holds a 1 / world slice of
    // every layer expert (384 x 576 at TP4) and the graph must be compiled under kTpShardedExperts.
    bool                 tp_sharded_moe    = false;
    int64_t              moe_local_inter   = 0;        // 0: not stated (the EP pack as B4 writes it)
    int64_t              moe_local_experts = 0;
    weights::HbmBudget   budget;
};

// The routed expert layout of the pack in folder `pack` at the model's grid `m`: manifest.json's `moe_layout` when it
// has one, else every rank file's TOC (its tag, else the stored shape of its first layer's expert 0 `w1.weight`),
// which must all agree. Refuses, naming the cause, an unknown tag, ranks that disagree, and a layout whose slices the
// tail kernels cannot read. `only_rank` of 0 or more reads just that rank's TOC when the manifest carries no tag (a
// card booting its own rank: the upload then checks every file it reads against the layout, check_pack_sharding).
bool read_moe_pack_layout(const std::string& pack, const MoeModelDims& m, MoePackLayout& out, std::string* err,
                          int32_t only_rank = -1);

// The layout one rank file's TOC shows: its `moe_layout` tag, else the stored shape of the first "layers.L.ffn.
// experts.0.w1.weight" it lists (EP when it lists none: rank r of an EP pack holds expert 0 only when r == 0).
bool moe_layout_of_toc(const ge::BnzwManifest& toc, const MoeModelDims& m, MoePackLayout& out, std::string* err);

// `up` with the layout's three fields set.
CardUpload with_moe_layout(CardUpload up, const MoePackLayout& layout);

// The own file's tensors a window reads: "layers.L." per window layer, the embedding, the final norm and the head.
std::vector<std::string> own_prefixes(const std::vector<int32_t>& layers);

// "layers.L.ffn.shared_experts." per window layer.
std::vector<std::string> shared_prefixes(const std::vector<int32_t>& layers);

// The ranks whose files give pieces only: every rank but the card's own, in rank order.
std::vector<uint32_t> piece_ranks(const CardUpload& up);

// One plan request per rank file: the card's own first, then piece_ranks(up) in order, each checked as its own
// rank's file (sharding.rank is that file's rank).
std::vector<weights::PlanRequest> card_requests(const CardUpload& up);

// "<name>@r<rank>": the name a rank's shared expert piece binds by.
std::string piece_name(const std::string& name, uint32_t rank);

// One name map for the card from the reports of card_requests(up), in that order: the own file's tensors by their
// names, and every shared expert piece (the own rank's too) as piece_name(name, rank). Refuses, naming the cause, a
// report count other than the TP world, a piece report holding a tensor outside the shared prefixes, and any of
// the 6 piece tensors (w1, w2, w3, weight and scale) of a window layer missing for a rank.
bool merge_card_weights(const CardUpload& up, const std::vector<weights::UploadReport>& reports,
                        ge::BnzwWeightMap& out, std::string* err);

}  // namespace banz::dsv41
