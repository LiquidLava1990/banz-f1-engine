// The DeepSeek V4.1 1214 card upload (docs/plans/dsv41-step-driver.md step 5, owner ruling 12-16 11:3x PM ET): the
// own rank file with the window's prefixes, the other ranks' files with only the shared expert prefixes, and one
// name map holding every shared expert piece as "<name>@r<rank>"; refusals. With B4's pack folder as the argument,
// the 4 plans of a rank 1 card are checked against the real files and the shared pieces upload to the CPU stand-in.
// Use: test_dsv41_upload [PACK_DIR]
#include "banz/bnzw_loader.hpp"
#include "banz/dsv41_upload.hpp"
#include "banz/weight_upload.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace dw  = banz::dsv41;
namespace bw  = banz::weights;
using Strings = std::vector<std::string>;
using Shape   = std::vector<int64_t>;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

const char* const kPieces[] = {"w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"};

dw::CardUpload window(uint32_t rank) {
    dw::CardUpload up;
    up.pack   = "/packs/dsv41_tp4";
    up.rank   = rank;
    up.layers = {0, 1};
    return up;
}

void check_prefixes() {
    check(dw::own_prefixes({0, 1}) == Strings{"layers.0.", "layers.1.", "embed.weight", "norm.weight", "head.weight"},
          "own prefixes: the window layers, then the embedding, final norm and head");
    check(dw::shared_prefixes({0, 1}) == Strings{"layers.0.ffn.shared_experts.", "layers.1.ffn.shared_experts."},
          "shared prefixes: one per window layer");
    check(dw::piece_ranks(window(2)) == std::vector<uint32_t>{0u, 1u, 3u}, "piece ranks: all but the own, in order");
    check(dw::piece_name("layers.0.ffn.shared_experts.w1.weight", 3) == "layers.0.ffn.shared_experts.w1.weight@r3",
          "piece name");
}

void check_requests() {
    dw::CardUpload up   = window(2);
    up.n_routed_experts = 384u;
    const std::vector<bw::PlanRequest> reqs = dw::card_requests(up);
    check(reqs.size() == 4u, "4 plan requests at TP4");
    if (reqs.size() != 4u) return;
    const uint32_t want_rank[] = {2u, 0u, 1u, 3u};
    for (size_t i = 0; i < reqs.size(); ++i) {
        const bw::PlanRequest& r  = reqs[i];
        const std::string      at = "request " + std::to_string(i);
        check(r.pack == up.pack && r.sidecar_dirs.empty(), at + ": the pack folder, no sidecar");
        check(r.sharding.rank == want_rank[i] && r.sharding.world_size == 4u, at + ": checked as its file's rank");
        check(r.sharding.ep_mode == "ep_local_experts" && r.sharding.n_routed_experts == 384u, at + ": EP rules");
        check(r.only_prefixes == (i == 0 ? dw::own_prefixes(up.layers) : dw::shared_prefixes(up.layers)),
              at + ": own prefixes first, then shared expert prefixes only");
    }
}

// A report holding the 6 piece tensors of layers 0 and 1, each view at its own address.
bw::UploadReport piece_report(uint64_t base) {
    bw::UploadReport rep;
    uint64_t         i = 0;
    for (int L = 0; L < 2; ++L) {
        for (const char* t : kPieces) {
            const std::string name = "layers." + std::to_string(L) + ".ffn.shared_experts." + t;
            rep.weights.by_name[name] = ge::BnzwTensorView{base + 0x1000u * ++i, 64u, ge::BnzwDType::U8, {8, 8}};
        }
    }
    return rep;
}

// A rank 2 card's reports: its own file (pieces plus 2 other tensors), then ranks 0, 1 and 3.
std::vector<bw::UploadReport> card_reports() {
    std::vector<bw::UploadReport> reps = {piece_report(0x20000000u), piece_report(0x100000u), piece_report(0x1100000u),
                                          piece_report(0x3100000u)};
    reps[0].weights.by_name["embed.weight"] = ge::BnzwTensorView{0x30000000u, 64u, ge::BnzwDType::BF16, {4, 8}};
    reps[0].weights.by_name["layers.0.attn.wq_a.weight"] = ge::BnzwTensorView{0x30001000u, 64u, ge::BnzwDType::U8, {8, 8}};
    return reps;
}

void check_merge() {
    const std::vector<bw::UploadReport> reps = card_reports();
    ge::BnzwWeightMap                   w;
    std::string                         err;
    const bool                          ok = dw::merge_card_weights(window(2), reps, w, &err);
    check(ok, "merge of 4 reports: " + err);
    check(w.rank == 2u && w.world_size == 4u, "the map carries the card's rank and world");
    check(w.by_name.size() == 14u + 48u, "the own file's 14 names plus 48 pieces");
    const std::string n       = "layers.1.ffn.shared_experts.w2.scale";
    const size_t      from[]  = {1u, 2u, 0u, 3u};  // rank r's piece comes from report from[r]
    for (uint32_t r = 0; r < 4u; ++r) {
        const ge::BnzwTensorView* v   = w.find(dw::piece_name(n, r));
        const ge::BnzwTensorView* src = reps[from[r]].weights.find(n);
        check(v != nullptr && src != nullptr && v->addr == src->addr, "rank " + std::to_string(r) + "'s piece view");
    }
    const ge::BnzwTensorView* own = w.find(n);
    check(own != nullptr && own->addr == reps[0].weights.find(n)->addr, "the own piece keeps its plain name too");
    check(w.find("embed.weight") != nullptr && w.find("embed.weight@r2") == nullptr, "own tensors keep their names");
}

void check_refusals() {
    const dw::CardUpload          up = window(2);
    ge::BnzwWeightMap             w;
    std::string                   err;
    std::vector<bw::UploadReport> reps = card_reports();
    reps.pop_back();
    bool ok = dw::merge_card_weights(up, reps, w, &err);
    check(!ok && err.find("3 upload reports for TP4") != std::string::npos, "3 reports at TP4 refused: " + err);
    reps = card_reports();
    reps[1].weights.by_name["layers.0.attn.wq_a.weight"] = ge::BnzwTensorView{0x5000u, 64u, ge::BnzwDType::U8, {8, 8}};
    ok = dw::merge_card_weights(up, reps, w, &err);
    check(!ok && err.find("rank 0") != std::string::npos && err.find("layers.0.attn.wq_a.weight") != std::string::npos,
          "a piece report holding a non shared tensor refused: " + err);
    reps = card_reports();
    reps[3].weights.by_name.erase("layers.1.ffn.shared_experts.w2.scale");
    ok = dw::merge_card_weights(up, reps, w, &err);
    check(!ok && err.find("layers.1.ffn.shared_experts.w2.scale@r3") != std::string::npos, "a missing piece refused: " + err);
    check(w.by_name.empty(), "a refused merge leaves an empty map");
}

// Owner ruling 12-16 11:5x PM ET: TP4, dual TP4 or TP8, nothing fixed to TP4. A rank 5 card at TP8 plans 8 files
// (own first, then 0 to 4, 6 and 7) and merges 8 reports into 8 pieces per tensor.
void check_tp8() {
    dw::CardUpload up = window(5);
    up.world          = 8u;
    const std::vector<bw::PlanRequest> reqs = dw::card_requests(up);
    check(reqs.size() == 8u && reqs[0].sharding.rank == 5u && reqs[5].sharding.rank == 4u &&
              reqs[6].sharding.rank == 6u && reqs[7].sharding.world_size == 8u,
          "TP8: 8 plan requests, own rank 5 first, the others in rank order");
    std::vector<bw::UploadReport> reps;
    for (uint64_t r = 0; r < 8u; ++r) reps.push_back(piece_report(0x100000u * (r + 1u)));
    ge::BnzwWeightMap w;
    std::string       err;
    const bool        ok = dw::merge_card_weights(up, reps, w, &err);
    check(ok && w.world_size == 8u && w.by_name.size() == 12u + 8u * 12u, "TP8: 12 own names plus 96 pieces: " + err);
    const ge::BnzwTensorView* r7 = w.find("layers.0.ffn.shared_experts.w3.weight@r7");
    check(r7 != nullptr && r7->addr == reps[7].weights.find("layers.0.ffn.shared_experts.w3.weight")->addr,
          "TP8: rank 7's piece comes from the last report");
}

void check_own_plan(const bw::PlacementPlan& p) {
    size_t outside = 0, experts = 0;
    for (const auto& t : p.tensors) {
        const bool in = t.name.rfind("layers.0.", 0) == 0 || t.name.rfind("layers.1.", 0) == 0 ||
                        t.name == "embed.weight" || t.name == "norm.weight" || t.name == "head.weight";
        outside += in ? 0u : 1u;
        experts += (t.name.find(".ffn.experts.") != std::string::npos && t.name.ends_with(".w1.weight")) ? 1u : 0u;
        if (t.name == "layers.0.ffn.experts.1.w1.weight") check(t.shape == Shape{2304, 2560}, "rank 1's expert 1 FP4 w1");
    }
    check(!p.tensors.empty() && outside == 0u, "the own plan holds only the window layers and the globals");
    check(experts == 2u * 96u, "the own plan holds the 96 local experts of each window layer");
}

void upload_and_merge(const dw::CardUpload& up, const std::vector<bw::PlanRequest>& reqs) {
    bw::SimulatedHbm              hbm(0x1000000000ull, 1ull << 30, 16ull << 20, 2u);
    std::vector<bw::UploadReport> reps(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
        bw::PlacementPlan plan;
        std::string       err;
        const bool ok = bw::plan_rank_upload(reqs[i], plan, &err) && bw::upload_rank(plan, hbm.ops(), true, reps[i], &err);
        check(ok && reps[i].read_back_verified > 0u, "upload " + std::to_string(i) + ": " + err);
    }
    ge::BnzwWeightMap w;
    std::string       err;
    const bool        ok = dw::merge_card_weights(up, reps, w, &err);
    check(ok, "merge of the real pieces: " + err);
    const ge::BnzwTensorView* w2 = w.find("layers.1.ffn.shared_experts.w2.weight@r3");
    check(w2 != nullptr && w2->shape == Shape{5120, 576}, "rank 3's w2 piece is [5120, 576]");
    const ge::BnzwTensorView* s1 = w.find("layers.0.ffn.shared_experts.w1.scale@r0");
    check(s1 != nullptr && s1->shape == Shape{18, 160}, "rank 0's w1 scale piece is [18, 160]");
}

// B4's pack: the 4 plans of a rank 1 card, then the pieces (the own file limited to them) through the CPU stand-in.
void check_real(const std::string& pack) {
    dw::CardUpload up   = window(1);
    up.pack             = pack;
    up.n_routed_experts = 384u;
    up.budget           = bw::HbmBudget{94ull << 30, 0u};
    std::vector<bw::PlanRequest>   reqs = dw::card_requests(up);
    std::vector<bw::PlacementPlan> plans(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
        std::string err;
        const bool  ok = bw::plan_rank_upload(reqs[i], plans[i], &err);
        check(ok, "plan " + std::to_string(i) + ": " + err);
    }
    check_own_plan(plans[0]);
    for (size_t i = 1; i < plans.size(); ++i) {
        check(plans[i].tensors.size() == 12u, "piece plan " + std::to_string(i) + " holds the 12 shared tensors");
    }
    reqs[0].only_prefixes = dw::shared_prefixes(up.layers);
    upload_and_merge(up, reqs);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::printf("usage: test_dsv41_upload [PACK_DIR]\n");
        return 2;
    }
    check_prefixes();
    check_requests();
    check_merge();
    check_refusals();
    check_tp8();
    if (argc == 2) check_real(argv[1]);
    std::printf("test_dsv41_upload: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
