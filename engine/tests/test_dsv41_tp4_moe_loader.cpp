// SPDX-License-Identifier: Apache-2.0
// CPU test of the two routed expert layouts a DeepSeek V4.1 1214 pack can have, from the pack tag to the launches:
//   EP4          96 whole experts a rank at intermediate 2304, local l is expert 4 * l + rank (the pack as B4 writes it)
//   TP4-sharded  all 384 experts on every rank at intermediate 576, local l is expert l
//                (`tp4_shard_576_contig_w13`, tools/banz_dsv41_repack_tp4_moe.py)
//
// What it holds:
//   1. EP4 detection: tag and stored shape, the rank shard, the compiled graph's pieces and slots, the upload rule.
//   2. TP4 detection: the same for the sharded pack, the pack folder read back from manifest.json and from the TOCs,
//      the channel scale table at 384 x 576 (code stride 576, 18 scale blocks along w2's K), the swizzle's K rule.
//   3. Direct Decode on a TP4-sharded pack: the inline Vector-MoE layout and windows, the route sets of the RMW chain
//      (every expert planned once on every rank), the engine's plan and a 40 layer step on the CPU backend.
//   4. The double-buffered MoE chunk at intermediate 576: SRAM fit, tile sizes, the 64 wide tail, fail closed.
//   5. Math: the four ranks' slices of an MXFP4 expert sum to the whole expert, with the route weight applied once.
//   6. Boot: setup_rank's compile, step plan and MME cache succeed on a TP4-sharded pack (384 local experts through
//      banz_dsv4_moe_slots_f32, K = 576 tiles sized), CompactMoE plans its 384 x 576 shard (owner world, routing,
//      Tight-M packing, FP8 MME templates of every bucket, the tile addresses) and Direct Decode steps it. The one
//      thing no kernel can run, the dense BF16 unpack of a 576 wide w2, is refused by name at its live launch.
// EP4 runs through every check next to TP4, so a change that moves EP4 fails here too.
//
// Use: test_dsv41_tp4_moe_loader <tree root>   (BANZ_TEST_SCRATCH: a throwaway folder for the tiny pack files)
// Build: links banz_f1 like the other engine tests, with -I<tree>/tools.

#include "../../tools/banz_dsv41_compact_moe.hpp"
#include "../../tools/banz_dsv41_dd_4op_moe.hpp"
#include "../../tools/banz_dsv41_fp8_mme.hpp"

#include "banz/bnzw_loader.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_moe_layout.hpp"
#include "banz/dsv41_tile_records.hpp"
#include "banz/dsv41_upload.hpp"
#include "banz/dsv41_views.hpp"
#include "banz/dsv41_weights.hpp"
#include "banz/record_passes.hpp"
#include "banz/weight_upload.hpp"
#include "recording_port.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

namespace dw = banz::dsv41;
namespace bw = banz::weights;
namespace fs = std::filesystem;
using namespace banz::dsv41;

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, std::string(msg).c_str()); \
            ++g_failed;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RUN_TEST(fn, ...)                                                                          \
    do {                                                                                           \
        const int before_fail = g_failed;                                                          \
        fn(__VA_ARGS__);                                                                           \
        if (g_failed == before_fail) {                                                             \
            ++g_passed;                                                                            \
            std::printf("PASS: %s\n", #fn);                                                        \
        }                                                                                          \
    } while (0)

constexpr uint32_t kWorld   = 4u;
constexpr int64_t  kExperts = 384, kInter = 2304, kHidden = 5120, kLocalInter = 576;
constexpr const char* kTpTag = "tp4_shard_576_contig_w13";
constexpr const char* kEpTag = "ep4_contig_w13";

const MoeModelDims kModel{kWorld, kExperts, kInter, kHidden};

// ---------------------------------------------------------------- compiled graphs

// The 1214 backbone at TP4 rank `rank`, compiled for an EP pack or a TP-sharded one, through the driver's own
// compile (DriverOptions::tp_sharded_moe is what the session sets from the pack).
bool compile_backbone(const std::string& root, uint32_t rank, bool tp_sharded, KernelMode mode, ge::LayerGraph& out,
                      std::string& err) {
    DriverOptions o;
    o.spec_path      = root + "/models/deepseek_v4_1_flash_1214.json";
    o.world          = kWorld;
    o.rank           = rank;
    o.kernel_mode    = mode;
    o.tp_sharded_moe = tp_sharded;
    return compile_graph(o, out, &err);
}

const GemmSource* find_source(const std::vector<GemmSource>& all, const std::string& key) {
    const auto it = std::find_if(all.begin(), all.end(), [&](const GemmSource& g) { return g.key == key; });
    return it == all.end() ? nullptr : &*it;
}

std::map<std::string, std::vector<int64_t>> slot_shapes(const std::vector<WeightSlot>& slots) {
    std::map<std::string, std::vector<int64_t>> out;
    for (const WeightSlot& s : slots) {
        if (s.use == SlotUse::Source) out[s.tensor] = s.shape;
    }
    return out;
}

std::string expert_name(int64_t layer, int64_t gid, const char* part) {
    return "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(gid) + "." + part;
}

// One layer's routed expert pieces against a shard: `local` experts in l order named by their global id, w1 rows
// then w3 rows on the up projection and w2 on the down projection, each `inter` wide.
bool pieces_follow_shard(const std::vector<GemmSource>& all, const MoeRankShard& shard, std::string& why) {
    const GemmSource* up = find_source(all, "L0.dsv4_moe_up");
    const GemmSource* dn = find_source(all, "L0.dsv4_moe_down");
    const int64_t     E = shard.moe_local_experts, I = shard.moe_local_inter;
    if (up == nullptr || dn == nullptr) return (why = "the graph has no routed expert GEMMs", false);
    if (up->n != E * 2 * I || up->k != kHidden || dn->n != E * kHidden || dn->k != I) {
        return (why = "routed GEMM B is not [experts x 2 x inter, hidden] / [experts x hidden, inter]", false);
    }
    if (up->pieces.size() != size_t(2 * E) || dn->pieces.size() != size_t(E)) return (why = "piece count", false);
    for (int64_t l = 0; l < E; ++l) {
        const int64_t gid = shard.expert_id(l);
        const BPiece& w1 = up->pieces[size_t(2 * l)], &w3 = up->pieces[size_t(2 * l + 1)], &w2 = dn->pieces[size_t(l)];
        const bool names = w1.weight == expert_name(0, gid, "w1.weight") && w1.scale == expert_name(0, gid, "w1.scale") &&
                           w3.weight == expert_name(0, gid, "w3.weight") && w2.weight == expert_name(0, gid, "w2.weight");
        const bool up_ok = w1.row == l * 2 * I && w3.row == l * 2 * I + I && w1.rows == I && w3.rows == I &&
                           w1.cols == kHidden && w3.cols == kHidden && w1.col == 0;
        const bool dn_ok = w2.row == l * kHidden && w2.rows == kHidden && w2.cols == I && w2.col == 0;
        if (!names || !up_ok || !dn_ok) return (why = "local expert " + std::to_string(l) + " is not expert " +
                                                      std::to_string(gid) + " at this rank's width", false);
    }
    return true;
}

// The stored shapes the slots bind: MXFP4 weight [rows, K / 2] I8 and scale [rows, K / 32] E8M0.
bool slots_follow_shard(const std::vector<WeightSlot>& slots, const MoeRankShard& shard, std::string& why) {
    const auto    shapes = slot_shapes(slots);
    const int64_t I      = shard.moe_local_inter;
    const std::pair<const char*, std::vector<int64_t>> want[] = {
        {"w1.weight", {I, kHidden / 2}}, {"w1.scale", {I, kHidden / 32}}, {"w3.weight", {I, kHidden / 2}},
        {"w3.scale", {I, kHidden / 32}}, {"w2.weight", {kHidden, I / 2}}, {"w2.scale", {kHidden, I / 32}}};
    for (int64_t l = 0; l < shard.moe_local_experts; ++l) {
        for (const auto& [part, shape] : want) {
            const auto it = shapes.find(expert_name(1, shard.expert_id(l), part));
            if (it == shapes.end() || it->second != shape) {
                return (why = "slot of " + expert_name(1, shard.expert_id(l), part) + " is missing or misshaped", false);
            }
        }
    }
    // No slot may name an expert the rank does not hold.
    for (const auto& [name, shape] : shapes) {
        (void)shape;
        const size_t at = name.find(".ffn.experts.");
        if (name.rfind("layers.", 0) != 0 || at == std::string::npos) continue;
        const int64_t gid = std::strtoll(name.c_str() + at + 13u, nullptr, 10);
        if (shard.local_of(gid) < 0) return (why = name + " is bound on a rank that does not hold it", false);
    }
    return true;
}

// ---------------------------------------------------------------- 1. EP4

void test_ep4_pack_detection(const std::string& root) {
    std::string   err;
    MoePackLayout lay;
    CHECK(parse_moe_layout("", kModel, lay, &err) && !lay.tp_sharded_moe && !lay.contiguous_w13 &&
              lay.moe_local_inter == kInter && lay.moe_local_experts == 96 && std::string(lay.ep_mode()) == kEpLocalExperts,
          "a pack without a moe_layout tag is EP4: 96 x 2304 a rank");
    CHECK(parse_moe_layout(kEpTag, kModel, lay, &err) && !lay.tp_sharded_moe && lay.contiguous_w13 &&
              lay.moe_local_inter == kInter && lay.moe_local_experts == 96,
          "ep4_contig_w13 keeps the EP sharding and only says w1 and w3 are back to back");
    CHECK(moe_layout_from_w1_shape({kInter, kHidden / 2}, kModel, lay, &err) && !lay.tp_sharded_moe &&
              lay.moe_local_experts == 96,
          "a stored w1.weight of [2304, 2560] is a whole expert: EP4");

    for (uint32_t rank = 0u; rank < kWorld; ++rank) {
        const MoeRankShard s = MoeRankShard::make(false, kWorld, rank, kExperts, kInter);
        CHECK(!s.tp_sharded_moe && s.moe_local_experts == 96 && s.moe_local_inter == kInter && s.ranks_per_expert() == 1 &&
                  s.w2_bytes_k() == 1152 && s.w2_scales_k() == 72 && !s.k_tail64(),
              "EP4 shard: 96 experts, 2304 wide, 1152 w2 bytes and 72 scales a row");
        for (int64_t l = 0; l < 96; ++l) {
            CHECK(s.expert_id(l) == 4 * l + rank && s.local_of(4 * l + rank) == l, "EP4: gid = 4 * l + rank");
        }
        CHECK(s.local_of(int64_t(rank + 1u) % 4) == -1 && s.local_of(kExperts) == -1 && s.local_of(-1) == -1,
              "EP4: a rank holds only the experts e % 4 == rank");
    }
    // Every expert has exactly one owner across the four ranks.
    for (int64_t gid = 0; gid < kExperts; ++gid) {
        int owners = 0;
        for (uint32_t rank = 0u; rank < kWorld; ++rank) {
            owners += MoeRankShard::make(false, kWorld, rank, kExperts, kInter).local_of(gid) >= 0 ? 1 : 0;
        }
        CHECK(owners == 1, "EP4: one owner rank an expert");
    }

    for (const uint32_t rank : {0u, 3u}) {
        ge::LayerGraph g;
        CHECK(compile_backbone(root, rank, false, KernelMode::UnpackSram, g, err), "EP4 graph: " + err);
        const MoeRankShard shard = moe_rank_shard(g);
        CHECK(!shard.tp_sharded_moe && shard.rank == rank && shard.moe_local_experts == 96 &&
                  shard.moe_local_inter == kInter && g.spec().sharding.ep_mode == kEpLocalExperts,
              "the EP4 graph's shard is 96 x 2304");
        std::string why;
        CHECK(pieces_follow_shard(gemm_sources(g), shard, why), "EP4 pieces: " + why);
        CHECK(slots_follow_shard(weight_slots(g), shard, why), "EP4 slots: " + why);
    }
}

// ---------------------------------------------------------------- 2. TP4-sharded

void test_tp4_layout_tags() {
    std::string   err;
    MoePackLayout lay;
    CHECK(parse_moe_layout(kTpTag, kModel, lay, &err) && lay.tp_sharded_moe && lay.contiguous_w13 &&
              lay.moe_local_inter == kLocalInter && lay.moe_local_experts == kExperts && lay.tag == kTpTag &&
              std::string(lay.ep_mode()) == kTpShardedExperts,
          "tp4_shard_576_contig_w13 is TP-sharded: 384 x 576 a rank, contiguous w13: " + err);
    CHECK(parse_moe_layout("tp4_shard_576", kModel, lay, &err) && lay.tp_sharded_moe && !lay.contiguous_w13,
          "the tag without the suffix is TP-sharded and not contiguous");
    CHECK(moe_layout_from_w1_shape({kLocalInter, kHidden / 2}, kModel, lay, &err) && lay.tp_sharded_moe &&
              lay.moe_local_inter == kLocalInter && lay.moe_local_experts == kExperts,
          "a stored w1.weight of [576, 2560] is a quarter of an expert: TP4-sharded");
    for (const char* bad : {"tp8_shard_288_contig_w13", "tp4_shard_1152_contig_w13", "tp4_shard_600", "tp4_shard_",
                            "tp4_contig_w13", "ep4", "ep4_shard_576", "xp4_shard_576", "tp4_shard_576_extra"}) {
        CHECK(!parse_moe_layout(bad, kModel, lay, &err) && !lay.tp_sharded_moe && !err.empty(),
              std::string("a layout the runtime does not know must be refused, never read as EP: ") + bad);
    }
    CHECK(!moe_layout_from_w1_shape({500, kHidden / 2}, kModel, lay, &err) &&
              !moe_layout_from_w1_shape({kLocalInter, kHidden}, kModel, lay, &err),
          "a w1.weight that is no slice of the model's expert is refused");
    CHECK(swizzle_k_ok(576u) && swizzle_k_ok(5120u) && swizzle_k_ok(2304u) && !swizzle_k_ok(600u) && !swizzle_k_ok(32u) &&
              !swizzle_k_ok(640u),
          "the boot swizzle takes K = n x 256 and K = n x 256 + 64 (576: 288 bytes, 2 tiles + a 32 B linear tail)");
}

void test_tp4_rank_shard() {
    for (uint32_t rank = 0u; rank < kWorld; ++rank) {
        const MoeRankShard s = MoeRankShard::make(true, kWorld, rank, kExperts, kInter);
        CHECK(s.tp_sharded_moe && s.moe_local_experts == kExperts && s.moe_local_inter == kLocalInter &&
                  s.ranks_per_expert() == 4 && s.w2_bytes_k() == 288 && s.w2_scales_k() == 18 && s.k_tail64(),
              "TP4 shard: 384 experts, 576 wide, 288 w2 bytes and 18 scales a row, a 64 wide tail");
        for (int64_t l = 0; l < kExperts; ++l) {
            CHECK(s.expert_id(l) == l && s.local_of(l) == l, "TP4: gid = l on every rank");
        }
        CHECK(s.local_of(kExperts) == -1 && s.local_of(-1) == -1, "TP4: ids outside the model are not held");
    }
}

void test_tp4_graph_pieces_and_slots(const std::string& root) {
    std::string err;
    for (const uint32_t rank : {0u, 2u}) {
        ge::LayerGraph g;
        CHECK(compile_backbone(root, rank, true, KernelMode::UnpackSram, g, err), "TP4 graph: " + err);
        const MoeRankShard shard = moe_rank_shard(g);
        CHECK(shard.tp_sharded_moe && shard.moe_local_experts == kExperts && shard.moe_local_inter == kLocalInter &&
                  g.spec().sharding.ep_mode == kTpShardedExperts,
              "the TP4 graph's shard is 384 x 576");
        std::string why;
        CHECK(pieces_follow_shard(gemm_sources(g), shard, why), "TP4 pieces: " + why);
        CHECK(slots_follow_shard(weight_slots(g), shard, why), "TP4 slots: " + why);
        // The shared expert is not sharded by the layout: whole on every rank from the four rank pieces, as on EP4.
        const std::vector<GemmSource> all = gemm_sources(g);
        const GemmSource*             su  = find_source(all, "L0.dsv4_shared_up");
        CHECK(su != nullptr && su->n == 2 * kInter && su->pieces.size() == 8u && su->pieces[0].rows == kLocalInter,
              "the shared expert keeps its 2 x 2304 rows from 4 rank pieces");
    }
}

// The compact graph's expert windows and owner table follow the shard on both layouts.
void test_compact_windows_follow_shard(const std::string& root) {
    std::string err;
    for (const bool tp : {false, true}) {
        ge::LayerGraph g;
        CHECK(compile_backbone(root, 1u, tp, KernelMode::Rgemv, g, err), "compact graph: " + err);
        const MoeRankShard         shard = moe_rank_shard(g);
        const std::vector<int32_t> owner = expert_owner_table(g);
        CHECK(owner.size() == size_t(kExperts), "the owner table has one entry an expert");
        for (int64_t gid = 0; gid < kExperts; ++gid) {
            CHECK(owner[size_t(gid)] == shard.local_of(gid), "the owner table is the shard's local_of");
        }
        std::vector<WeightSlot> slots = expert_window_slots(g);
        for (WeightSlot& s : slots) {  // the helper checks layer 1; the window slots cover every compact layer
            if (s.tensor.rfind("layers.0.", 0) == 0) s.tensor.replace(0u, 9u, "layers.1.");
        }
        std::string why;
        CHECK(slots_follow_shard(slots, shard, why), "compact window slots: " + why);
    }
}

// The DSpark graphs keep whole experts on their owner rank whatever the layers' layout is.
void test_mtp_graph_stays_ep(const std::string& root) {
    DriverOptions mtp;
    mtp.spec_path      = root + "/models/deepseek_v4_1_flash_1214.json";
    mtp.world          = kWorld;
    mtp.rank           = 1u;
    mtp.graph          = GraphKind::MtpDraft;
    mtp.kernel_mode    = KernelMode::UnpackSram;
    mtp.tp_sharded_moe = true;
    ge::LayerGraph draft;
    std::string    err;
    CHECK(compile_graph(mtp, draft, &err) && !moe_rank_shard(draft).tp_sharded_moe, "the MTP block stays EP: " + err);
}

void test_chan_scale_table_geometry() {
    MoeChanScaleTable ep, tp;
    ep.set_geometry(96u, 5120u, 2304u, 40u);
    tp.set_geometry(384u, 5120u, 576u, 40u);
    CHECK(ep.w_up_code_stride == 2304u && ep.w2_k_blocks == 72u && ep.w_dn_code_stride == 5120u &&
              ep.up_scale_stride == 2u * 2304u * 4u && ep.layer_code_bytes == 96u * (2u * 2304u + 5120u),
          "EP4 table: code stride 2304 (as it was when rounded up to 256), 72 scale blocks along w2's K");
    CHECK(tp.w_up_code_stride == 576u && tp.w2_k_blocks == 18u && tp.w_dn_code_stride == 5120u &&
              tp.up_scale_stride == 2u * 576u * 4u && tp.dn_scale_stride == 5120u * 4u && tp.n_local == 384u,
          "TP4 table: 384 experts, code stride 576, 18 scale blocks along w2's K");
    CHECK(tp.total_code_bytes == ep.total_code_bytes * 4u - 40ull * 96u * 3u * 2u * 2304u,
          "TP4 holds 4 x the w2 codes and the same up codes as EP4");
    tp.code_base_va  = 0x1000000ULL;
    tp.scale_base_va = 0x9000000ULL;
    tp.ready         = true;
    tp.layer_slot[7] = 0;
    // The chains read one expert's codes as a dense U8 [2 x inter, E] tensor and its scales as F32 [2 x inter, E].
    CHECK(tp.w3_code_va(7, 5u) == tp.w1_code_va(7, 5u) + 576u && tp.w1_code_va(7, 6u) == tp.w1_code_va(7, 5u) + 1152u &&
              tp.w3_scale_va(7, 5u) == tp.w1_scale_va(7, 5u) + 576u * 4u &&
              tp.up_scale_va(7, 6u) == tp.up_scale_va(7, 5u) + 1152u * 4u &&
              tp.w2_code_va(7, 0u) == tp.w1_code_va(7, 0u) + 384ull * 1152u &&
              tp.w2_code_va(7, 383u) == tp.w2_code_va(7, 0u) + 383ull * 5120u,
          "TP4 table: w3 follows w1 with no gap, experts one stride apart");
    CHECK(fp8_chan_k_ok(576u) && fp8_chan_k_ok(2304u) && fp8_chan_k_ok(5120u) && !fp8_chan_k_ok(600u) && !fp8_chan_k_ok(0u),
          "the scan takes K = n x 256 and n x 256 + 64");
    CHECK(fp8_chan_scan_tiles_k(2304u) == 9u && fp8_chan_scan_tiles_k(5120u) == 20u && fp8_chan_scan_tiles_k(576u) == 0u,
          "K = 576 scans every scale block of the tensor (18), not 8 a tile (16): the tail's two must count");
    const ::ge::TpcLaunchParams w2 = make_fp8_chan_scale_params(1u, 2u, false, 0x100ULL, 0x200ULL, 0x300ULL, 576u, 5120u);
    CHECK(w2.srfs == (std::vector<uint32_t>{0u, 5120u, 0u}) && w2.tensors[1].dim_0_size == 18u &&
              w2.tensors[1].dim_1_size == 5120u,
          "the w2 scan of a TP4 expert binds scales U8 [18, 5120] and lets the kernel take K from the tensor");
    const ::ge::TpcLaunchParams ep_w2 = make_fp8_chan_scale_params(1u, 2u, false, 0x100ULL, 0x200ULL, 0x300ULL, 2304u, 5120u);
    CHECK(ep_w2.srfs == (std::vector<uint32_t>{9u, 5120u, 0u}) && ep_w2.tensors[1].dim_0_size == 72u,
          "the EP4 w2 scan is unchanged: 9 tiles, 72 scale blocks");
}

// Every slot at its own fake address, 256 MiB apart (a plan binds addresses, it reads nothing).
WeightAddrs fake_addrs(const ge::LayerGraph& graph) {
    WeightAddrs a;
    uint64_t    va = 0x0000005000000000ull;
    for (const WeightSlot& s : weight_slots(graph)) {
        auto& map = s.use == SlotUse::GemmB ? a.op_weight_vas : (s.use == SlotUse::Param ? a.params : a.sources);
        if (map.emplace(s.key, va).second) va += 0x10000000ull;
    }
    return a;
}

// ---------------------------------------------------------------- tiny packs on disk

struct PackTensor {
    std::string          name, dtype;
    std::vector<int64_t> shape, global;
    std::string          mode  = "rep";
    int                  axis  = -1;
    int                  index = -1;
    std::vector<uint8_t> data;
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

std::string dims_json(const std::vector<int64_t>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); ++i) s += (i ? "," : "") + std::to_string(d[i]);
    return s + "]";
}

std::string toc_entry(const PackTensor& t, uint64_t off) {
    char crc[16];
    std::snprintf(crc, sizeof(crc), "0x%08x", ge::bnzw_crc32_update(0u, t.data.data(), t.data.size()));
    return "{\"name\":\"" + t.name + "\",\"dtype\":\"" + t.dtype + "\",\"shape\":" + dims_json(t.shape) +
           ",\"global_shape\":" + dims_json(t.global.empty() ? t.shape : t.global) + ",\"offset\":" + std::to_string(off) +
           ",\"nbytes\":" + std::to_string(t.data.size()) + ",\"shard_mode\":\"" + t.mode + "\",\"shard_axis\":" +
           std::to_string(t.axis) + (t.index >= 0 ? ",\"shard_index\":" + std::to_string(t.index) : std::string()) +
           ",\"crc32\":\"" + crc + "\"}";
}

// A v2 rank file: 64 B header, 8 B extension (TOC CRC32), JSON TOC, 256 B aligned tensor data.
void write_rank_file(const std::string& path, const std::vector<PackTensor>& ts, uint32_t rank, const std::string& tag) {
    std::vector<uint64_t> offs;
    uint64_t              end = 0u;
    for (const PackTensor& t : ts) {
        offs.push_back(align_up(end, 256u));
        end = offs.back() + t.data.size();
    }
    std::string toc = "{\"format\":\"bnzw\",\"version\":2,\"model_id\":\"tp4-loader-test\",\"rank\":" + std::to_string(rank) +
                      ",\"world_size\":4,\"ep\":true," + (tag.empty() ? "" : "\"moe_layout\":\"" + tag + "\",") +
                      "\"align_bytes\":256,\"tensors\":[";
    for (size_t i = 0; i < ts.size(); ++i) toc += (i ? "," : "") + toc_entry(ts[i], offs[i]);
    toc += "]}";
    ge::BnzwHeader h{};
    std::memcpy(h.magic, ge::kBnzwMagic, 8);
    h.version      = 2u;
    h.rank         = rank;
    h.world_size   = 4u;
    h.align_bytes  = 256u;
    h.tensor_count = static_cast<uint32_t>(ts.size());
    h.toc_offset   = 72u;
    h.toc_len      = toc.size();
    h.data_offset  = align_up(72u + toc.size(), 256u);
    h.data_bytes   = align_up(end, 256u);
    const ge::BnzwHeaderV2Ext ext{ge::bnzw_crc32_update(0u, reinterpret_cast<const uint8_t*>(toc.data()), toc.size()), 0u};
    std::vector<uint8_t> file(h.data_offset + h.data_bytes, 0u);
    std::memcpy(file.data(), &h, sizeof(h));
    std::memcpy(file.data() + 64, &ext, sizeof(ext));
    std::memcpy(file.data() + 72, toc.data(), toc.size());
    for (size_t i = 0; i < ts.size(); ++i) {
        std::memcpy(file.data() + h.data_offset + offs[i], ts[i].data.data(), ts[i].data.size());
    }
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(file.data()),
                                                static_cast<std::streamsize>(file.size()));
}

// A model small enough to write whole: 8 experts of [256, 64], so a TP4 slice is 64 wide (one 64 wide tail).
constexpr int64_t  kTinyExperts = 8, kTinyInter = 256, kTinyHidden = 64;
const MoeModelDims kTiny{kWorld, kTinyExperts, kTinyInter, kTinyHidden};

PackTensor expert_part(int64_t gid, const char* part, bool tp_sharded, uint32_t rank, const char* prefix = "layers.0") {
    const bool    w2    = std::string(part).rfind("w2", 0) == 0, scale = std::string(part).find("scale") != std::string::npos;
    const int64_t per_k = scale ? 32 : 2;
    PackTensor    t;
    t.name   = std::string(prefix) + ".ffn.experts." + std::to_string(gid) + "." + part;
    t.dtype  = scale ? "F8_E8M0" : "I8";
    t.global = w2 ? std::vector<int64_t>{kTinyHidden, kTinyInter / per_k} : std::vector<int64_t>{kTinyInter, kTinyHidden / per_k};
    t.shape  = t.global;
    t.mode   = "ep";
    t.axis   = 0;
    t.index  = static_cast<int>(rank);
    if (tp_sharded) {
        t.mode = "shard";
        t.axis = w2 ? 1 : 0;
        t.shape[size_t(t.axis)] /= kWorld;
    }
    t.data.assign(size_t(t.shape[0] * t.shape[1]), static_cast<uint8_t>(0x11u * (gid + 1)));
    return t;
}

// One rank file of the tiny pack: the layer's experts as the layout stores them, plus one MTP expert that stays EP.
std::vector<PackTensor> tiny_rank_tensors(uint32_t rank, bool tp_sharded) {
    std::vector<PackTensor> ts;
    for (int64_t gid = 0; gid < kTinyExperts; ++gid) {
        if (!tp_sharded && gid % kWorld != rank) continue;
        for (const char* part : {"w1.weight", "w3.weight", "w1.scale", "w3.scale", "w2.weight", "w2.scale"}) {
            ts.push_back(expert_part(gid, part, tp_sharded, rank));
        }
    }
    ts.push_back(expert_part(rank, "w1.weight", false, rank, "mtp.0"));
    return ts;
}

void write_tiny_pack(const std::string& dir, bool tp_sharded, const std::string& toc_tag, const std::string& manifest_tag) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::string ranks;
    for (uint32_t rank = 0u; rank < kWorld; ++rank) {
        const std::string file = "rank" + std::to_string(rank) + ".bnzw";
        write_rank_file(dir + "/" + file, tiny_rank_tensors(rank, tp_sharded), rank, toc_tag);
        ranks += std::string(rank ? "," : "") + "{\"rank\":" + std::to_string(rank) + ",\"file\":\"" + file + "\"}";
    }
    std::ofstream(dir + "/manifest.json")
        << "{\"model_id\":\"tp4-loader-test\",\"world_size\":4,\"ep\":true,"
        << (manifest_tag.empty() ? "" : "\"moe_layout\":\"" + manifest_tag + "\",")
        << "\"moe_repack\":{\"mode\":\"tp_shard\",\"layers\":[0],\"part_bytes\":{\"w1.weight\":2048}},\"ranks\":[" << ranks
        << "]}";
}

bw::PlanRequest tiny_request(const std::string& dir, uint32_t rank, bool tp_rules) {
    bw::PlanRequest r;
    r.pack                      = dir;
    r.sharding.world_size       = kWorld;
    r.sharding.rank             = rank;
    r.sharding.ep_mode          = kEpLocalExperts;
    r.sharding.n_routed_experts = static_cast<uint32_t>(kTinyExperts);
    r.sharding.tp_sharded_moe   = tp_rules;
    r.budget.capacity_bytes     = 1ull << 30u;
    return r;
}

constexpr const char* kTinyTpTag = "tp4_shard_64_contig_w13";

// The four tiny packs: EP, TP-sharded with tags, TP-sharded without, and a folder mixing two builds.
struct TinyPacks {
    std::string ep, tp, tp_bare, mixed;

    static TinyPacks write(const std::string& scratch) {
        const TinyPacks p{scratch + "/ep4_pack", scratch + "/tp4_pack", scratch + "/tp4_untagged", scratch + "/mixed_pack"};
        write_tiny_pack(p.ep, false, "", "");
        write_tiny_pack(p.tp, true, kTinyTpTag, kTinyTpTag);
        write_tiny_pack(p.tp_bare, true, "", "");
        write_tiny_pack(p.mixed, true, "", "");  // rank 0 from the EP build, the others TP-sharded
        write_rank_file(p.mixed + "/rank0.bnzw", tiny_rank_tensors(0u, false), 0u, "");
        return p;
    }
};

void test_pack_folder_detection(const std::string& scratch) {
    const TinyPacks packs = TinyPacks::write(scratch);
    std::string     err;
    MoePackLayout   lay;
    CHECK(read_moe_pack_layout(packs.ep, kTiny, lay, &err) && !lay.tp_sharded_moe && lay.moe_local_inter == kTinyInter &&
              lay.moe_local_experts == 2,
          "an untagged EP pack reads as EP from its rank files: " + err);
    CHECK(read_moe_pack_layout(packs.tp, kTiny, lay, &err) && lay.tp_sharded_moe && lay.contiguous_w13 &&
              lay.moe_local_inter == 64 && lay.moe_local_experts == kTinyExperts && lay.tag == kTinyTpTag,
          "manifest.json's moe_layout names the TP-sharded pack (nested moe_repack block skipped): " + err);
    CHECK(read_moe_pack_layout(packs.tp_bare, kTiny, lay, &err) && lay.tp_sharded_moe && lay.moe_local_inter == 64 &&
              lay.moe_local_experts == kTinyExperts,
          "with no tag anywhere, w1.weight of a quarter expert on all 4 ranks is TP-sharded: " + err);
    for (uint32_t rank = 0u; rank < kWorld; ++rank) {
        CHECK(read_moe_pack_layout(packs.tp_bare, kTiny, lay, &err, int32_t(rank)) && lay.tp_sharded_moe &&
                  read_moe_pack_layout(packs.ep, kTiny, lay, &err, int32_t(rank)) && !lay.tp_sharded_moe,
              "a card reading only its own rank file reaches the same layout");
    }
    CHECK(!read_moe_pack_layout(packs.mixed, kTiny, lay, &err) && err.find("mixes two pack builds") != std::string::npos,
          "ranks that disagree on the layout are refused");
    MoeModelDims tp8 = kTiny;
    tp8.world        = 8;
    CHECK(!read_moe_pack_layout(packs.tp, tp8, lay, &err), "a pack read at another TP world is refused");

    // The TOC's own tag, as the upload sees it.
    ge::BnzwLoader loader;
    CHECK(loader.open(packs.tp + "/rank2.bnzw", false, &err) && loader.manifest().moe_layout == kTinyTpTag &&
              moe_layout_of_toc(loader.manifest(), kTiny, lay, &err) && lay.tp_sharded_moe,
          "the rank file's TOC carries moe_layout: " + err);
    loader.close();
}

// The upload rule: sliced layer experts bind only under the TP-sharded rule, whole ones only under EP.
void test_upload_rule_follows_layout(const std::string& scratch) {
    const TinyPacks   packs = TinyPacks::write(scratch);
    std::string       err;
    bw::PlacementPlan plan;
    for (uint32_t rank = 0u; rank < kWorld; ++rank) {
        CHECK(bw::plan_rank_upload(tiny_request(packs.tp, rank, true), plan, &err) && plan.tensors.size() == 49u,
              "the TP-sharded pack plans under the TP-sharded rule (48 slices and the EP MTP expert): " + err);
        CHECK(bw::plan_rank_upload(tiny_request(packs.ep, rank, false), plan, &err) && plan.tensors.size() == 13u,
              "the EP pack plans under the EP rule exactly as before: " + err);
    }
    CHECK(!bw::plan_rank_upload(tiny_request(packs.tp, 1u, false), plan, &err) && err.find("moe_layout") != std::string::npos,
          "a TP-sharded pack read as EP is refused by its TOC tag");
    CHECK(!bw::plan_rank_upload(tiny_request(packs.tp_bare, 1u, false), plan, &err) &&
              err.find("sliced by TP") != std::string::npos,
          "an untagged TP-sharded pack read as EP is refused by its sliced experts");
    CHECK(!bw::plan_rank_upload(tiny_request(packs.ep, 1u, true), plan, &err) && err.find("stored whole") != std::string::npos,
          "an EP pack read as TP-sharded is refused by its whole experts");
}

// The card upload carries the layout into every rank file's request.
void test_card_upload_carries_layout() {
    CardUpload up;
    up.pack   = "unread";
    up.rank   = 1u;
    up.world  = kWorld;
    up.layers = {0};
    std::string   err;
    MoePackLayout lay;
    CHECK(parse_moe_layout(kTinyTpTag, kTiny, lay, &err), err);
    const CardUpload tp_up = with_moe_layout(up, lay);
    CHECK(tp_up.tp_sharded_moe && tp_up.moe_local_inter == 64 && tp_up.moe_local_experts == kTinyExperts,
          "with_moe_layout sets the three fields");
    for (const bw::PlanRequest& req : card_requests(tp_up)) {
        CHECK(req.sharding.tp_sharded_moe && req.sharding.ep_mode == kEpLocalExperts,
              "every rank file of a TP-sharded pack is checked under the TP-sharded rule");
    }
    for (const bw::PlanRequest& req : card_requests(up)) {
        CHECK(!req.sharding.tp_sharded_moe, "an EP card upload is unchanged");
    }
}

// ---------------------------------------------------------------- 3. Direct Decode

DirectDecodeKernelBank synthetic_kernels() {
    DirectDecodeKernelBank kb{};
    uint64_t               va = 0x0000100020000000ULL;
    for (DirectDecodeKernelEntry* e :
         {&kb.hc_fused_fp8, &kb.attn_glue_bf16, &kb.dq_pcie_send_bf16, &kb.mla_pv_oq_bf16, &kb.route_rmw_i32,
          &kb.rmw_2op_f8, &kb.bf16_to_f8_row, &kb.hc_sinkhorn_f32, &kb.shared_mid_f8, &kb.router_f32, &kb.csa_pool_f32,
          &kb.kv_write_bf16, &kb.engram_gate_bf16, &kb.kv_prep_fused_bf16, &kb.hc_norm_q32}) {
        e->hbm_va    = va;
        e->code_hash = va ^ 0xA5A5A5A55A5A5A5AULL;
        e->small_vlm = true;
        va += 0x10000ULL;
    }
    return kb;
}

::ge::MmeDescriptorTemplate synthetic_tmpl(uint32_t m, uint32_t k, uint32_t n, ::ge::MmeDType dt, int64_t delta_b = 0) {
    ::ge::MmeDescriptorTemplate t{};
    t.key.m         = m;
    t.key.k         = k;
    t.key.n         = n;
    t.key.dtype     = dt;
    t.key.out_dtype = ::ge::MmeDType::BF16;
    t.delta_b       = delta_b;
    t.dwords.fill(0x12340000u | (m & 0xFFFFu));
    return t;
}

// The MME bank the session compiles: the routed MoE templates at the rank's intermediate.
DirectDecodeMmeBank synthetic_mme_bank(uint32_t rows, const DirectDecodeDims& d) {
    const auto          f8 = ::ge::MmeDType::FP8_143, bf = ::ge::MmeDType::BF16;
    const uint32_t      H = d.hidden_size, I = d.rank_moe_inter();
    DirectDecodeMmeBank mb{};
    mb.qkv_a            = synthetic_tmpl(rows, H, 1792u, f8);
    mb.q_b              = synthetic_tmpl(rows, 1280u, 8192u, f8);
    mb.o_a              = synthetic_tmpl(rows, 4096u, 1024u, f8);
    mb.o_b              = synthetic_tmpl(rows, 2048u, H, f8);
    mb.shared_up        = synthetic_tmpl(rows, H, 2u * d.shared_inter, f8);
    mb.shared_down      = synthetic_tmpl(rows, d.shared_inter, H, f8);
    mb.hc_proj_bf16     = synthetic_tmpl(24u, 4u * H, rows, bf);
    mb.router_bf16      = synthetic_tmpl(rows, H, d.num_routed_experts, bf);
    mb.mla_qk_w256_bf16 = synthetic_tmpl(rows * 16u, 512u, 256u, bf, 4096);
    mb.mla_pv_w256_bf16 = synthetic_tmpl(rows * 16u, 256u, 512u, bf, 8192);
    mb.mla_qk_w512_bf16 = synthetic_tmpl(rows * 16u, 512u, 512u, bf, 4096);
    mb.mla_pv_w512_bf16 = synthetic_tmpl(rows * 16u, 512u, 512u, bf, 8192);
    mb.moe_w13_cap8     = synthetic_tmpl(8u, H, 2u * I, f8);
    mb.moe_w2_cap8      = synthetic_tmpl(8u, I, H, f8);
    mb.moe_w13_cap32    = synthetic_tmpl(32u, H, 2u * I, f8);
    mb.moe_w2_cap32     = synthetic_tmpl(32u, I, H, f8);
    return mb;
}

// The repacked expert block of one layer in HBM: [w1.weight][w3.weight][w1.scale][w3.scale][w2.weight][w2.scale],
// one stride from expert to expert (tools/banz_dsv41_repack_tp4_moe.py).
struct ExpertBlock {
    uint64_t w1 = 0u, s1 = 0u, w2 = 0u, s2 = 0u, stride = 0u;

    static ExpertBlock of(const DirectDecodeDims& d) {
        const uint64_t H = d.hidden_size, I = d.rank_moe_inter();
        ExpertBlock    b;
        b.w1     = I * (H / 2u);
        b.s1     = I * (H / 32u);
        b.w2     = H * (I / 2u);
        b.s2     = H * (I / 32u);
        b.stride = 2u * b.w1 + 2u * b.s1 + b.w2 + b.s2;
        return b;
    }
};

// Layer weights as the session fills them from a contiguous pack of `d`'s layout.
std::vector<DirectDecodeLayerWeights> synthetic_layers(const DirectDecodeDims& d) {
    std::vector<DirectDecodeLayerWeights> layers(d.num_layers);
    const ExpertBlock blk = ExpertBlock::of(d);
    uint64_t          va  = 0x0000100100000000ULL;
    const auto        alloc = [&](uint64_t bytes = 0x100000ULL) {
        const uint64_t at = va;
        va += dd_align_up(bytes, 0x100000ULL);
        return at;
    };
    for (DirectDecodeLayerWeights& w : layers) {
        for (uint64_t* p : {&w.attn_norm_va, &w.q_norm_va, &w.kv_norm_va, &w.attn_sink_va, &w.qkv_a_w_va, &w.qkv_a_s_va,
                            &w.q_b_w_va, &w.q_b_s_va, &w.o_a_w_va, &w.o_a_s_va, &w.o_b_w_va, &w.o_b_s_va, &w.hc_attn_fn_va,
                            &w.hc_attn_scale_va, &w.hc_attn_base_va, &w.hc_ffn_fn_va, &w.hc_ffn_scale_va,
                            &w.hc_ffn_base_va, &w.ffn_norm_va, &w.gate_weight_va, &w.gate_bias_va, &w.gate_bias_vl_va,
                            &w.shared_up_w_va, &w.shared_up_s_va, &w.shared_down_w_va, &w.shared_down_s_va,
                            &w.win_kv_base_va, &w.comp_kv_base_va, &w.comp_kv_state_va, &w.comp_sc_state_va}) {
            *p = alloc();
        }
        const uint32_t E     = d.rank_experts();
        const uint64_t block = alloc(uint64_t(E) * blk.stride);
        w.expert_start_idx   = d.expert_id(0u, 0u);
        w.local_n_experts    = E;
        w.fp4_contiguous_w13 = true;
        w.fp4_pk13_va        = block;
        w.fp4_st13_va        = block + 2u * blk.w1;
        w.fp4_pk2_va         = block + 2u * blk.w1 + 2u * blk.s1;
        w.fp4_st2_va         = w.fp4_pk2_va + blk.w2;
        w.fp4_w13_stride = w.fp4_s13_stride = w.fp4_w2_stride = w.fp4_s2_stride = static_cast<uint32_t>(blk.stride);
        for (uint32_t l = 0u; l < E; ++l) {
            w.w1_pk_va[l] = w.fp4_pk13_va + l * blk.stride;
            w.w3_pk_va[l] = w.w1_pk_va[l] + blk.w1;
            w.w1_st_va[l] = w.fp4_st13_va + l * blk.stride;
            w.w3_st_va[l] = w.w1_st_va[l] + blk.s1;
            w.w2_pk_va[l] = w.fp4_pk2_va + l * blk.stride;
            w.w2_st_va[l] = w.fp4_st2_va + l * blk.stride;
        }
        w.fp4_cc13_va = alloc(uint64_t(E) * 2u * d.rank_moe_inter());
        w.fp4_cs13_va = alloc(uint64_t(E) * 2u * d.rank_moe_inter() * 4u);
        w.fp4_cc2_va  = alloc(uint64_t(E) * d.hidden_size);
        w.fp4_cs2_va  = alloc(uint64_t(E) * d.hidden_size * 4u);
    }
    return layers;
}

volatile uint32_t g_mailbox[4] = {0u, 0u, 0u, 0u};

DirectDecodeWorkspaceVas synthetic_workspace() {
    DirectDecodeWorkspaceVas ws{};
    uint64_t                 va = 0x0000100800000000ULL;
    for (uint64_t* p : {&ws.x_res_va, &ws.hc_raw_mixes_va, &ws.hc_ms_va, &ws.pre_mix_va, &ws.attn_hc_pre_va,
                        &ws.attn_hc_post_va, &ws.attn_hc_comb_va, &ws.ffn_hc_post_va, &ws.ffn_hc_comb_va, &ws.rope_pos_va,
                        &ws.kv_pos_va, &ws.row_slots_va, &ws.is_image_va, &ws.rope_base_tab_va, &ws.rope_yarn_tab_va,
                        &ws.win_mask_va, &ws.comp_mask_r1_va, &ws.comp_mask_r2_va, &ws.ffn_x_fp8_va, &ws.ffn_x_scale_va,
                        &ws.se_out_hbm_va, &ws.se_hs_hbm_va, &ws.topk_idx_va, &ws.topk_w_va, &ws.rmw_meta_cap8_va,
                        &ws.rmw_w_cap8_va, &ws.rmw_meta_cap32_va, &ws.rmw_w_cap32_va, &ws.dev_route_meta_va,
                        &ws.comm_acc_f32_va, &ws.comm_tx_hbm_va, &ws.comm_rx_hbm_va}) {
        *p = va;
        va += 0x100000ULL;
    }
    ws.host_n_used_ptr     = &g_mailbox[0];
    ws.host_n_used_dev_va  = 0x0000200000010000ULL;
    ws.host_n_used_c32_ptr = &g_mailbox[1];
    ws.host_n_used_c32_va  = 0x0000200000010004ULL;
    ws.host_route_abi_ptr  = &g_mailbox[2];
    return ws;
}

struct DdFixture {
    DirectDecodeDims                      dims{};
    DirectDecodeKernelBank                kb = synthetic_kernels();
    std::vector<DirectDecodeLayerWeights> layers;
    DirectDecodeWorkspaceVas              ws = synthetic_workspace();

    explicit DdFixture(bool tp_sharded) {
        dims.moe_tp_sharded = tp_sharded;
        kb.rmw_inter_tail64 = true;
        layers              = synthetic_layers(dims);
    }
};

std::vector<const ::ge::ChainOpSpec*> ops_of(const std::vector<::ge::ChainOpSpec>& ops, uint64_t kernel_va) {
    std::vector<const ::ge::ChainOpSpec*> out;
    for (const ::ge::ChainOpSpec& op : ops) {
        if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kernel_va) out.push_back(&op);
    }
    return out;
}

void test_direct_decode_dims() {
    const DdFixture ep(false), tp(true);
    CHECK(ep.dims.rank_moe_inter() == 2304u && ep.dims.rank_experts() == 96u && ep.dims.route_sets() == 1u &&
              ep.dims.ranks_per_expert() == 1u && !ep.dims.moe_inter_tail64() &&
              ep.dims.rmw_matrix_bytes() == 2304ull * 5120u && ep.dims.expert_id(3u, 7u) == 31u,
          "EP4 dims: 96 x 2304, one route set, expert 4 * l + rank");
    CHECK(tp.dims.rank_moe_inter() == 576u && tp.dims.rank_experts() == 384u && tp.dims.route_sets() == 4u &&
              tp.dims.ranks_per_expert() == 4u && tp.dims.moe_inter_tail64() && tp.dims.moe_inter == 2304u &&
              tp.dims.rmw_matrix_bytes() == 576ull * 5120u && tp.dims.expert_id(3u, 7u) == 7u,
          "TP4 dims: 384 x 576, four route sets of 96, expert l on every rank");
}

void test_vmoe_layout_follows_pack() {
    const DdFixture    ep(false), tp(true);
    const DdVmoeLayout lay = DdVmoeLayout::tp4(ep.dims);
    CHECK(lay.kind == DdVmoeLayoutKind::kTp4 && lay.n_local == 384u && lay.inter == 576u && lay.groups() == 1u &&
              lay.group_experts() == 384u && lay.is_tp4() && lay.expert_stride() == 1u && lay.expert_start(2u) == 0u &&
              std::string(lay.name()) == "tp4",
          "DdVmoeLayout::tp4: 384 experts, inter 576, ep_stride 1, ep_offset 0, single-launch set of 384");
    const DdVmoeLayout of_tp = DdVmoeLayout::of(tp.dims), of_ep = DdVmoeLayout::of(ep.dims);
    CHECK(of_tp.kind == DdVmoeLayoutKind::kTp4 && of_tp.n_local == 384u && of_tp.inter == 576u &&
              of_ep.kind == DdVmoeLayoutKind::kEp4 && of_ep.n_local == 96u && of_ep.inter == 2304u &&
              of_ep.expert_stride() == 4u && of_ep.expert_start(2u) == 2u && !of_ep.is_tp4(),
          "DdVmoeLayout::of follows the pack: tp4 on a TP4-sharded one, ep4 (stride 4, offset rank) otherwise");
    using detail_dag::dd_vmoe_layout_blocker;
    CHECK(dd_vmoe_layout_blocker(of_tp, tp.dims, true, /*k_tail64=*/true) == nullptr &&
              dd_vmoe_layout_blocker(of_tp, tp.dims, true, false) != nullptr &&
              dd_vmoe_layout_blocker(of_tp, tp.dims, false, true) != nullptr &&
              dd_vmoe_layout_blocker(of_ep, ep.dims, true, false) == nullptr,
          "the TP4 layout runs only with f8_k_tail64 (K = 576 on the down projection) and swizzled weights");
}

// The windows over the repacked block: every expert the rank holds, 576 wide, w3 right behind w1.
void test_vmoe_windows_over_repacked_block() {
    const DdFixture              ep(false), tp(true);
    const DdVmoeLayout           of_tp = DdVmoeLayout::of(tp.dims);
    const ExpertBlock            blk   = ExpertBlock::of(tp.dims);
    DirectDecodeVmoeLayerWeights vw{};
    std::string                  err;
    CHECK(detail_dag::build_vmoe_layer_weights(tp.layers[3], tp.dims, of_tp, vw, &err), "TP4 vmoe windows: " + err);
    CHECK(dd_tensor_va(vw.up_w) == tp.layers[3].fp4_pk13_va && vw.up_w.dim_0_size == 2560u && vw.up_w.dim_1_size == 576u &&
              vw.up_w.dim_2_size == 2u && vw.up_w.dim_3_size == 384u && vw.up_w.dim_2_stride == 576u * 2560u &&
              vw.up_w.dim_3_stride == blk.stride && vw.up_sc.dim_0_size == 160u && vw.up_sc.dim_3_size == 384u &&
              vw.dn_w.dim_0_size == 288u && vw.dn_w.dim_1_size == 5120u && vw.dn_w.dim_3_size == 384u &&
              vw.dn_sc.dim_0_size == 18u && vw.dn_sc.dim_3_stride == blk.stride,
          "TP4 windows: up U8 [2560, 576, 2, 384], down U8 [288, 5120, 1, 384], scales [160 | 18], one expert stride");
    CHECK(!detail_dag::build_vmoe_layer_weights(ep.layers[3], ep.dims, of_tp, vw, &err),
          "EP4 layer weights do not make TP4 windows");
    CHECK(detail_dag::build_vmoe_ep4_layer_weights(ep.layers[3], ep.dims, vw, &err) && vw.up_w.dim_1_size == 2304u &&
              vw.up_w.dim_3_size == 96u && vw.dn_w.dim_0_size == 1152u && vw.dn_sc.dim_0_size == 72u,
          "the EP4 windows are unchanged: " + err);
}

// Planner set g of the inline Vector-MoE is the experts e % 4 == g: together the four sets read every expert of the
// block exactly once (local l of set g sits at expert 4 * l + g).
void test_vmoe_planner_sets_cover_once() {
    const DdFixture              tp(true);
    const DdVmoeLayout           lay = DdVmoeLayout::of(tp.dims);
    const ExpertBlock            blk = ExpertBlock::of(tp.dims);
    DirectDecodeVmoeLayerWeights vw{};
    std::string                  err;
    CHECK(detail_dag::build_vmoe_layer_weights(tp.layers[3], tp.dims, lay, vw, &err), err);
    std::vector<int> seen(384u, 0);
    for (uint32_t g = 0u; g < lay.groups(); ++g) {
        const ::ge::BlockTpcTensor w = detail_dag::dd_vmoe_group_window(vw.up_w, g, lay.groups(), lay.group_experts());
        for (uint32_t l = 0u; l < w.dim_3_size; ++l) {
            const uint64_t at = dd_tensor_va(w) + uint64_t(l) * w.dim_3_stride - tp.layers[3].fp4_pk13_va;
            CHECK(at % blk.stride == 0u && at / blk.stride == lay.groups() * l + g, "planner set window addresses expert groups * l + g");
            ++seen[size_t(at / blk.stride)];
        }
    }
    CHECK(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }),
          "the four planner sets cover all 384 experts once each");
}

// The route op of every set against the kernel's own mapping (kernels/src/banz_dsv4_dec_route_rmw_i32.c
// `rr_map_local_eid`): which local expert of the launch a global id lands on, -1 when the launch skips it.
int route_local_of(const std::vector<uint32_t>& srfs, int gid) {
    const int  n_local = int(srfs[2]), rank = int(srfs[3]), world = int(srfs[4]);
    const bool strided = (srfs[5] & 2u) != 0u;
    int        l       = gid - rank * n_local;
    if (strided) {
        if (gid % world != rank) return -1;
        l = gid / world;
    }
    return (l >= 0 && l < n_local) ? l : -1;
}

constexpr uint32_t kRouteRows = 24u;

// One route launch of a set: its SRFs and tables, and every expert it plans counted in `planned` after checking
// that the chain reads that expert's own block (local l of the set at `base + l x stride`).
void check_route_set_op(const DdFixture& fx, const ::ge::TpcLaunchParams& p, uint32_t rank, uint32_t set,
                        std::vector<int>& planned) {
    const bool                  tp    = fx.dims.moe_tp_sharded;
    const uint32_t              flags = 1u | (tp ? 0u : 2u) | 4u | kDirectDecodeRouteFlagTwoTier;
    const std::vector<uint32_t> want  = {kRouteRows, 6u, 96u, tp ? set : rank, 4u, flags};
    CHECK(p.srfs == want && p.tensors.size() == 11u, "route SRFs {rows, top_k, 96, rank | set, 4, flags}");
    CHECK(dd_tensor_va(p.tensors[3]) == fx.ws.set_meta_cap8_va(set) && dd_tensor_va(p.tensors[5]) == fx.ws.set_w_cap8_va(set) &&
              dd_tensor_va(p.tensors[7]) == fx.ws.set_route_counts_va(set) &&
              dd_tensor_va(p.tensors[8]) == fx.ws.set_meta_cap32_va(set) &&
              dd_tensor_va(p.tensors[10]) == fx.ws.set_w_cap32_va(set) && p.tensors[3].dim_1_size == 96u,
          "each set writes its own tile tables and counts");
    const DirectDecodeLayerWeights&   lw = fx.layers[5];
    const detail_dag::DdRouteSetBases at = detail_dag::dd_route_set_bases(lw, fx.dims, set);
    const uint64_t                    first = (at.pk13 - lw.fp4_pk13_va) / lw.fp4_w13_stride;
    for (int gid = 0; gid < 384; ++gid) {
        const int l = route_local_of(p.srfs, gid);
        if (l < 0) continue;
        CHECK(fx.dims.expert_id(rank, uint32_t(first) + uint32_t(l)) == uint32_t(gid),
              "a routed pick reads the weights of the expert it names");
        ++planned[size_t(gid)];
    }
}

// One rank's `ffn_prep` chain of layer 5: one route launch a set, the last TPC ops of the chain.
void check_rank_route_ops(const DdFixture& fx, uint32_t rank, std::vector<int>& planned) {
    DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.use_pcie_tpc_io = false;
    const DirectDecodeMmeBank  mb = synthetic_mme_bank(kRouteRows, fx.dims);
    DirectDecodeAttnSramLayout S{};
    std::string                err;
    CHECK(DirectDecodeAttnSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, kRouteRows, fx.dims, S,
                                            &err),
          err);
    const auto ops = detail_dag::build_ffn_prep_chain_ops(5u, kRouteRows, rank, fx.dims, cfg, S, fx.kb, mb, fx.layers[5],
                                                          fx.ws, fx.ws.comm_rx_hbm_va, /*host_pcie=*/false,
                                                          /*two_tier=*/true, rank == 0u);
    const auto route = ops_of(ops, fx.kb.route_rmw_i32.hbm_va);
    CHECK(route.size() == fx.dims.route_sets() && route.back() == &ops.back(), "one route launch a set, last in the chain");
    for (uint32_t set = 0u; set < fx.dims.route_sets(); ++set) check_route_set_op(fx, route[set]->tpc, rank, set, planned);
}

// EP4: one rank runs an expert whole. TP4-sharded: all four ranks run their 576 wide slice of it, each once.
void test_route_sets_cover_every_expert_once() {
    for (const bool tp_sharded : {false, true}) {
        const DdFixture  fx(tp_sharded);
        std::vector<int> planned(384u, 0);
        for (uint32_t rank = 0u; rank < kWorld; ++rank) check_rank_route_ops(fx, rank, planned);
        const int want_ranks = int(fx.dims.ranks_per_expert());
        CHECK(std::all_of(planned.begin(), planned.end(), [&](int n) { return n == want_ranks; }),
              tp_sharded ? "TP4: every expert is planned once on every rank" : "EP4: every expert is planned on one rank");
    }
}

void test_route_set_tables_and_bases() {
    const DdFixture                 fx(true);
    const DirectDecodeLayerWeights& lw = fx.layers[5];
    CHECK(fx.ws.set_meta_cap8_va(1u) - fx.ws.set_meta_cap8_va(0u) == dd_align_up(9u * 96u * 4u, 256u) &&
              fx.ws.set_w_cap32_va(3u) - fx.ws.set_w_cap32_va(0u) == 3u * 32u * 96u * 4u &&
              fx.ws.set_route_counts_va(3u) == fx.ws.dev_route_meta_va + 48u,
          "set tables are one table size apart, counts 16 B apart");
    const detail_dag::DdRouteSetBases s2  = detail_dag::dd_route_set_bases(lw, fx.dims, 2u);
    const ExpertBlock                 blk = ExpertBlock::of(fx.dims);
    CHECK(s2.pk13 == lw.fp4_pk13_va + 192u * blk.stride && s2.pk2 == lw.w2_pk_va[192] && s2.st13 == lw.w1_st_va[192] &&
              s2.st2 == lw.w2_st_va[192] && s2.cc13 == lw.fp4_cc13_va + 192u * 1152u &&
              s2.cs13 == lw.fp4_cs13_va + 192u * 4608u && s2.cc2 == lw.fp4_cc2_va + 192u * 5120u &&
              s2.cs2 == lw.fp4_cs2_va + 192u * 20480u,
          "route set 2 starts at expert 192 in the weights and in all four channel tables");
    const DdFixture                   ep(false);
    const detail_dag::DdRouteSetBases s0 = detail_dag::dd_route_set_bases(ep.layers[5], ep.dims, 0u);
    CHECK(s0.pk13 == ep.layers[5].fp4_pk13_va && s0.st2 == ep.layers[5].fp4_st2_va && s0.cc13 == ep.layers[5].fp4_cc13_va &&
              s0.cs2 == ep.layers[5].fp4_cs2_va,
          "EP4 patches the layer's own bases, as before");
}

struct PendingImages {
    std::vector<uint64_t> pending;
    std::vector<uint64_t> layer_enders; // the images that end a layer's FFN: every Mode 2 final and the zero send
    uint32_t              relaunched = 0u, launches = 0u, waits = 0u, layer_ends = 0u;

    void launch(const ::ge::PreparedChain& ch) {
        if (std::find(pending.begin(), pending.end(), ch.tpc_exec_dev_va) != pending.end()) ++relaunched;
        if (std::find(layer_enders.begin(), layer_enders.end(), ch.tpc_exec_dev_va) != layer_enders.end()) ++layer_ends;
        pending.push_back(ch.tpc_exec_dev_va);
        ++launches;
    }
    void note_layer_enders(const DirectDecodeBucketState& bs) {
        layer_enders = {bs.zero_expert_send.prepared.tpc_exec_dev_va};
        for (const auto* finals : {&bs.rmw_cap8_final, &bs.rmw_cap32_final}) {
            for (const PatchedHostEcbChain& ch : *finals) {
                if (ch.valid) layer_enders.push_back(ch.prepared.tpc_exec_dev_va);
            }
        }
    }
    void wait() {
        pending.clear();
        ++waits;
    }
};

using RouteCounts = std::array<DirectDecodeBackend::RouteSetCounts, kDirectDecodeMaxRouteSets>;

// A 40 layer step on the CPU backend with `counts` published by every layer's route sets.
bool run_step(const DdFixture& fx, uint32_t rows, const RouteCounts& counts, bool double_buf, PendingImages& log,
              DirectDecodeStepStats& stats, uint32_t& sets_asked, std::string& err) {
    DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.use_pcie_tpc_io = false;
    cfg.max_rows        = 96u;
    cfg.rmw_double_buf  = double_buf;
    auto backend = DirectDecodeBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, std::string*) { log.launch(ch); return true; },
        [&](double, std::string*) { log.wait(); return true; });
    backend.collective_orders_after_chains = true;
    backend.read_route_meta_fn = [&](const DirectDecodeBackend::RouteReadRequest& rq, DirectDecodeBackend::RoutePublish& pub,
                                     std::string*) {
        sets_asked  = rq.sets;
        pub.n_cap8  = counts[0].n_cap8;
        pub.n_cap32 = counts[0].n_cap32;
        pub.abi_tag = counts[0].abi_tag;
        for (uint32_t g = 1u; g < kDirectDecodeMaxRouteSets; ++g) pub.more[g - 1u] = counts[g];
        return true;
    };
    const auto          roce = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    DirectDecodeEngine  eng;
    if (!eng.init(cfg, fx.dims, backend, fx.kb, synthetic_mme_bank(rows, fx.dims), fx.layers, fx.ws, {}, roce, {rows},
                  &err)) {
        return false;
    }
    log.note_layer_enders(*eng.bucket_state(rows));
    DirectDecodeStepRequest req{};
    req.bucket_rows = rows;
    req.active_rows = rows;
    req.world_size  = kWorld;
    return eng.try_step(req, &stats, &err);
}

constexpr uint32_t kAbi = kDirectDecodeRouteAbiTwoTier;

struct StepResult {
    PendingImages         log;
    DirectDecodeStepStats st{};
    uint32_t              asked = 0u;
    std::string           err;
    bool                  ok = false;
};

// One 24 row step with every layer publishing `counts`.
StepResult step24(const DdFixture& fx, const RouteCounts& counts, bool double_buf = false) {
    StepResult r;
    r.ok = run_step(fx, 24u, counts, double_buf, r.log, r.st, r.asked, r.err);
    return r;
}

// A TP4-sharded geometry needs the 64 wide tail ELF, contiguous experts and all 384 of them a layer.
void test_engine_tp4_fails_closed() {
    DdFixture old_elf(true);
    old_elf.kb.rmw_inter_tail64 = false;
    const StepResult no_tail = step24(old_elf, RouteCounts{});
    CHECK(!no_tail.ok && no_tail.err.find("64 wide tail") != std::string::npos,
          "an ELF without the 64 wide tail must refuse the 576 wide intermediate: " + no_tail.err);
    DdFixture ragged(true);
    ragged.layers[9].fp4_contiguous_w13 = false;
    const StepResult not_contig = step24(ragged, RouteCounts{});
    CHECK(!not_contig.ok && not_contig.err.find("contiguous") != std::string::npos,
          "TP4-sharded experts that are not one contiguous grid are refused: " + not_contig.err);
    DdFixture short_layer(true);
    short_layer.layers[2].local_n_experts = 96u;
    CHECK(!step24(short_layer, RouteCounts{}).ok, "a layer that does not hold all 384 experts is refused");
}

// Sets 0 and 2 routed: 5 cap=8 tiles | 30 cap=8 tiles (22 + 8) and 3 cap=32 tiles. Only the last chunk of the last
// routed set may end the layer.
void test_engine_tp4_step_over_two_sets() {
    for (const bool double_buf : {false, true}) {
        const DdFixture   fx(true);
        const RouteCounts counts = {{{5u, 0u, kAbi}, {0u, 0u, kAbi}, {30u, 3u, kAbi}, {0u, 0u, kAbi}}};
        const StepResult  r      = step24(fx, counts, double_buf);
        CHECK(r.ok, "TP4 step failed: " + r.err);
        CHECK(r.asked == 4u, "the route read asks for all four sets");
        CHECK(r.st.layers_executed == 40u && r.st.rmw_moe_chains_run == 4u * 40u && r.st.route_reads == 40u &&
                  r.st.n_used_sum == 38u * 40u && r.st.n_used_max == 38u,
              "a layer runs 1 + 2 + 1 RMW-MoE chains over its two routed sets");
        CHECK(r.st.rmw_mid_drains == 0u && r.log.relaunched == 0u, "distinct exact-K images need no drain between sets");
        CHECK(r.log.layer_ends == 40u, "exactly one chain a layer ends it: the last chunk of the last routed set");
    }
}

// Sets 0, 1 and 3 each route 5 cap=8 tiles: the same exact-K image three times in one layer. An image a pending
// chain still reads must never be patched, so the engine waits before the reuse.
void test_engine_tp4_reused_image_waits() {
    const DdFixture   fx(true);
    const RouteCounts counts = {{{5u, 0u, kAbi}, {5u, 0u, kAbi}, {0u, 0u, kAbi}, {5u, 0u, kAbi}}};
    const StepResult  r      = step24(fx, counts);
    CHECK(r.ok, "TP4 reuse step failed: " + r.err);
    CHECK(r.st.rmw_moe_chains_run == 3u * 40u && r.st.rmw_mid_drains == 40u && r.log.relaunched == 0u &&
              r.log.layer_ends == 40u,
          "set 1 reuses set 0's mid image behind one drain; set 3 alone ends the layer on the final image");
}

void test_engine_tp4_empty_sets_and_overflow() {
    // No set routed anything: the one launch epilogue sends the shared expert alone.
    const DdFixture   fx(true);
    const RouteCounts counts = {{{0u, 0u, kAbi}, {0u, 0u, kAbi}, {0u, 0u, kAbi}, {0u, 0u, kAbi}}};
    const StepResult  empty  = step24(fx, counts);
    CHECK(empty.ok && empty.st.rmw_moe_chains_run == 40u && empty.st.n_used_sum == 0u && empty.log.layer_ends == 40u,
          "four empty sets run the zero expert send once a layer: " + empty.err);
    RouteCounts bad = counts;
    bad[3].n_cap8   = 97u;
    const StepResult over = step24(fx, bad);
    CHECK(!over.ok && over.err.find("route set 3") != std::string::npos,
          "a set that publishes more tiles than its table holds is a hard fault naming the set: " + over.err);
}

// EP4 through the same engine: one set, the counts of set 0 only (what sets 1..3 would hold is never read).
void test_engine_ep4_step_unchanged() {
    const DdFixture   fx(false);
    const RouteCounts counts = {{{30u, 3u, kAbi}, {77u, 77u, 0u}, {77u, 77u, 0u}, {77u, 77u, 0u}}};
    const StepResult  r      = step24(fx, counts);
    CHECK(r.ok, "EP4 step failed: " + r.err);
    CHECK(r.asked == 1u && r.st.rmw_moe_chains_run == 3u * 40u && r.st.n_used_sum == 33u * 40u &&
              r.st.rmw_mid_drains == 0u && r.log.relaunched == 0u && r.log.layer_ends == 40u,
          "EP4 reads one set and runs 22 + 8 cap=8 tiles and 3 cap=32 tiles as before");
}

// What the session's attach binds: the pack's layout, its windows, a scratch slab for the planner sets.
bool tp4_vmoe_binding(const DdFixture& fx, DirectDecodeVmoeBinding& b, std::string& err) {
    b.active_plan.hbm_va = 0x0000100020F20000ULL;
    b.vmoe_f8.hbm_va     = 0x0000100020F30000ULL;
    b.layout             = DdVmoeLayout::of(fx.dims);
    b.weights_swz        = true;
    b.f8_k_tail64        = true;
    b.scratch_va         = 0x0000100900000000ULL;
    b.scratch_bytes      = detail_dag::dd_vmoe_scratch_bytes(b.layout, detail_dag::kDdVmoeMaxRows, fx.dims.topk);
    b.layers.resize(fx.dims.num_layers);
    for (uint32_t li = 0u; li < fx.dims.num_layers; ++li) {
        if (!detail_dag::build_vmoe_layer_weights(fx.layers[li], fx.dims, b.layout, b.layers[li], &err)) return false;
    }
    return true;
}

void test_engine_tp4_inline_vmoe() {
    DdFixture          fx(true);
    DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.use_pcie_tpc_io = false;
    cfg.inline_vmoe     = true;
    PendingImages log;
    uint32_t      route_reads = 0u;
    auto backend = DirectDecodeBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, std::string*) { log.launch(ch); return true; },
        [&](double, std::string*) { log.wait(); return true; });
    backend.collective_orders_after_chains = true;
    backend.read_route_meta_fn = [&](const DirectDecodeBackend::RouteReadRequest&, DirectDecodeBackend::RoutePublish&,
                                     std::string*) { ++route_reads; return true; };
    const auto         roce = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    DirectDecodeEngine eng;
    std::string        err;
    CHECK(eng.init(cfg, fx.dims, backend, fx.kb, synthetic_mme_bank(8u, fx.dims), fx.layers, fx.ws, {}, roce, {8u}, &err),
          "TP4 b=8 init: " + err);
    DirectDecodeVmoeBinding b{};
    CHECK(tp4_vmoe_binding(fx, b, err), "TP4 vmoe windows: " + err);
    CHECK(b.scratch_bytes == b.layout.groups() * detail_dag::DdVmoeScratchLayout::compute(16u, 6u, b.layout.group_experts(), 576u).total_bytes,
          "the scratch slab holds one planner set slab a set");
    DirectDecodeVmoeBinding no_tail = b;
    no_tail.f8_k_tail64             = false;
    CHECK(!eng.attach_vmoe(no_tail, &err) && err.find("64-wide") != std::string::npos,
          "without f8_k_tail64 the 576 wide down projection is refused: " + err);
    CHECK(eng.attach_vmoe(b, &err), "TP4 attach_vmoe: " + err);
    CHECK(eng.vmoe_active(8u) && std::string(eng.vmoe_layout_name()) == "tp4", "the 8 row bucket runs the tp4 layout");

    DirectDecodeStepRequest req{};
    req.bucket_rows = 8u;
    req.active_rows = 8u;
    req.world_size  = kWorld;
    DirectDecodeStepStats st{};
    CHECK(eng.try_step(req, &st, &err), "TP4 inline vmoe step: " + err);
    CHECK(st.vmoe_layers == 40u && st.rmw_moe_chains_run == 0u && route_reads == 0u && log.relaunched == 0u,
          "all 40 layers run the inline chain: no route read, no RMW-MoE chain");
}

// ---------------------------------------------------------------- 3b. a TP4-sharded pack boots

constexpr uint64_t kArenaVa = 0x0000004000000000ull;
constexpr uint32_t kBootLayers = 2u;

// Fake device addresses for every view setup_rank allocates before it plans: the RoPE tables, the paged KV pool
// with its tables, the compressor tails of 4 chat slots.
StepViews fake_views(const ge::LayerGraph& graph) {
    StepViews v;
    uint64_t  va = 0x0000006000000000ull;
    for (const ge::RopeTableKey& k : rope_keys(graph)) {
        v.rope.push_back({k, 128u, 4096u, va});
        va += 0x1000000ull;
    }
    std::vector<DenseKvVa> kv = sink_layers(graph);
    KvPoolLayout           pool;
    std::string            err;
    if (!kv_pool_layout(kv, 4u, false, pool, &err)) std::fprintf(stderr, "fake views: %s\n", err.c_str());
    const uint64_t pool_va = va;
    va += 0x10000000ull;
    for (size_t i = 0; i < kv.size() && i < pool.read.size(); ++i) {
        DenseKvVa& k   = kv[i];
        k.ring         = 128u;
        k.pool_rows    = pool.rows;
        k.pool_va      = pool_va;
        k.cache_va     = pool_va + uint64_t(pool.ring_row[i]) * k.kv_row * 2u;
        k.read_blocks  = static_cast<uint32_t>(pool.read[i].size());
        k.write_blocks = static_cast<uint32_t>(pool.write[i].size());
        k.table_rows   = 64u;
        k.block_va     = va + 0x100000ull;
        k.meta_va      = va + 0x200000ull;
        k.mask_va      = va + 0x300000ull;
        k.table_va     = va + 0x400000ull;
        v.kv.push_back(k);
        va += 0x1000000ull;
    }
    for (CompressorTailsVa t : compressor_layers(graph)) {
        t.ring           = 36u;
        t.slots          = 4u;
        t.kv_state_va    = va;
        t.score_state_va = va + 0x800000ull;
        v.tails.push_back(t);
        va += 0x1000000ull;
    }
    return v;
}

// The driver options the session gives setup_rank (session::options): the card's 48 MiB window, the auto tile
// buffer, the unpack_sram kernels, the pack's layout. Two layers keep the test short; every layer plans alike.
DriverOptions serving_options(const std::string& root, uint32_t rank, bool tp_sharded) {
    DriverOptions o;
    o.spec_path           = root + "/models/deepseek_v4_1_flash_1214.json";
    o.world               = kWorld;
    o.rank                = rank;
    o.rows                = 1u;
    o.kernel_mode         = KernelMode::UnpackSram;
    o.tp_sharded_moe      = tp_sharded;
    o.sram_base           = 0x0000001000000000ull;
    o.sram_bytes          = 48ull << 20u;
    o.budget.buffer_bytes = 0u;
    for (uint32_t l = 0u; l < kBootLayers; ++l) o.layers.push_back(l);
    return o;
}

// What setup_rank holds for one rank once it has planned: the addresses it uploaded to and the views it allocated
// (the plan's binders read both for as long as the driver steps).
struct BootState {
    WeightAddrs addrs;
    StepViews   views;
};

// setup_rank's planning sequence on the CPU: compile, plan over the uploaded addresses and views, cache the MME
// templates.
bool boot_plan(const std::string& root, uint32_t rank, bool tp_sharded, RankDriver& d, BootState& st, std::string& err) {
    if (!d.compile(serving_options(root, rank, tp_sharded), &err)) return false;
    st.addrs = fake_addrs(d.graph());
    st.views = fake_views(d.graph());
    return d.plan(st.addrs, external_views(st.views), &err) && d.cache_mme(&err);
}

const banz::OpDispatchRecord* find_record(const banz::StepExecTrace& t, int32_t layer, const std::string& name) {
    for (const auto& op : t.ops) {
        if (op.layer_idx == layer && op.op_name == name) return &op;
    }
    return nullptr;
}

// One layer's routed expert tile records: MME tiles and expand launches of the up and the down projection, and
// whether every tile has exactly one expand (load 0).
struct TileCensus {
    uint32_t up_mme = 0u, up_expand = 0u, down_mme = 0u, down_expand = 0u;
    bool     single_load = true;

    static TileCensus of(const banz::StepExecTrace& t, int32_t layer) {
        TileCensus c;
        for (const auto& op : t.ops) {
            if (op.layer_idx != layer) continue;
            const bool up = op.op_name.rfind("dsv4_moe_up/", 0) == 0u, down = op.op_name.rfind("dsv4_moe_down/", 0) == 0u;
            if (!up && !down) continue;
            const bool mme = op.op_kind == banz::StepOpKind::MME;
            (up ? (mme ? c.up_mme : c.up_expand) : (mme ? c.down_mme : c.down_expand)) += 1u;
            if (!mme && op.op_name.size() >= 2u && op.op_name.compare(op.op_name.size() - 2u, 2u, ".0") != 0) {
                c.single_load = false;
            }
        }
        return c;
    }
};

bool register_trace_kernels(const banz::StepExecTrace& t, ge::TpcKernelRegistry& reg) {
    uint64_t va = 0x0000001800000000ull;
    for (const auto& op : t.ops) {
        const ge::TpcKernelSlot* slot = reg.find(op.tpc_kernel_name);
        if (op.op_kind != banz::StepOpKind::TPC || (slot != nullptr && slot->loaded)) continue;
        ge::TpcKernelImage img{};
        img.name     = op.tpc_kernel_name;
        img.raw_size = 256u;
        img.text_bytes.assign(256u, 0x90u);
        if (!reg.register_image(img, va)) return false;
        va += 512ull;
    }
    return true;
}

using BindFn = std::function<bool(const banz::OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*)>;

// The launch `bind` gives record `name` of layer 0, with its kernel image as the executor fills it.
bool bind_record(RankDriver& d, const BindFn& bind, const std::string& name, ::ge::TpcLaunchParams& p,
                 std::string& err) {
    const banz::OpDispatchRecord* rec = find_record(d.trace(), 0, name);
    if (rec == nullptr || !bind) return (err = "no record or binder for " + name, false);
    const ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec->tpc_kernel_name);
    p                             = ::ge::TpcLaunchParams{};
    p.kernel_text_hbm_va          = slot != nullptr ? slot->hbm_va : 0u;
    return bind(*rec, p, &err);
}

// The planned step through the live dispatch on a recording port. `overlay` skips the records CompactMoE and Direct
// Decode take over (CompactMoeCache::is_routed_skip_op), as the session's hooks do once either has planned.
bool run_live(RankDriver& d, bool overlay, std::string& err) {
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    banz::LiveStepBuffers bufs = d.buffers(kArenaVa);
    bufs.collective_cb         = [](const banz::OpDispatchRecord&, uint64_t, std::string*) { return true; };
    if (overlay) {
        bufs.op_hooks.skip = [](const banz::OpDispatchRecord& rec) { return CompactMoeCache::is_routed_skip_op(rec.op_name); };
    }
    const banz::StepExecTrace live = d.executor().execute_live_step(d.request(), bufs);
    d.executor().set_launch_port(nullptr);
    err = live.ok ? std::string() : (live.errors.empty() ? std::string("refused") : live.errors[0]);
    return live.ok;
}

// setup_rank's graph plan on both layouts: the plan is complete, every stored piece has its own tile, the slots
// launch takes every local expert, and the dense w2 unpack of a 576 wide slice is sized but never launched.
void test_setup_rank_plan_boots_both_layouts(const std::string& root) {
    for (const bool tp : {false, true}) {
        for (const uint32_t rank : {0u, 3u}) {
            const std::string tag = std::string(tp ? "TP4-sharded" : "EP4") + " rank " + std::to_string(rank) + ": ";
            RankDriver        d;
            BootState         st;
            std::string       err;
            CHECK(boot_plan(root, rank, tp, d, st, err), tag + "compile, step plan and MME cache: " + err);
            const uint32_t E = tp ? 384u : 96u, I = tp ? 576u : 2304u;
            CHECK(d.local_experts() == E && d.activation_plan().complete() && d.activation_plan().arena_bytes > 0u,
                  tag + "the plan is complete over this rank's experts");
            for (uint32_t layer = 0u; layer < kBootLayers; ++layer) {
                const TileCensus c = TileCensus::of(d.trace(), static_cast<int32_t>(layer));
                CHECK(c.up_mme == 2u * E && c.up_expand == 2u * E && c.down_mme == E && c.down_expand == E && c.single_load,
                      tag + "one tile and one expand a stored w1, w3 and w2 (" + std::to_string(c.up_mme) + " up, " +
                          std::to_string(c.down_mme) + " down)");
            }
            CHECK(register_trace_kernels(d.trace(), d.registry()), tag + "kernels registered");
            const banz::LiveStepBuffers bufs = d.buffers(kArenaVa);
            ::ge::TpcLaunchParams       p;
            const uint32_t              top_k = d.graph().spec().ffn.moe.num_experts_per_tok;
            CHECK(bind_record(d, bufs.tpc_params_cb, "moe_slots", p, err) && p.tensors.size() == 4u &&
                      p.tensors[2].dim_0_size == E && p.tensors[3].dim_0_size == top_k &&
                      p.srfs == (std::vector<uint32_t>{top_k, tp ? 0u : rank, tp ? 0u : 2u}),
                  tag + "moe_slots binds route_w over every local expert (one owner world when TP-sharded): " + err);
            CHECK(bind_record(d, bufs.tpc_params_cb, "dsv4_moe_up/x0.0", p, err) && p.tensors[0].dim_0_size == 2560u &&
                      p.tensors[0].dim_1_size == I && p.tensors[1].dim_0_size == 160u,
                  tag + "a w1 tile unpacks [2560, inter] bytes: " + err);
            const bool live_down = bind_record(d, bufs.tpc_params_cb, "dsv4_moe_down/x0.0", p, err);
            if (!tp) {
                CHECK(live_down && p.tensors[0].dim_0_size == 1152u && p.tensors[1].dim_0_size == 72u &&
                          p.srfs[0] == 9u && !bufs.tpc_plan_bind_cb && dense_tail_blocker(d.graph()).empty(),
                      tag + "the dense w2 unpack launches as before (9 tiles, no refusal, no plan binder): " + err);
                CHECK(run_live(d, false, err), tag + "the dense step runs through the live dispatch: " + err);
                continue;
            }
            CHECK(!live_down && err.find("64 wide tail") != std::string::npos && err.find("CompactMoE") != std::string::npos &&
                      err == dense_tail_blocker(d.graph()),
                  tag + "the dense w2 unpack of a 576 wide slice is refused by name at its live bind: " + err);
            CHECK(bind_record(d, bufs.tpc_plan_bind_cb, "dsv4_moe_down/x0.0", p, err) && p.tensors[0].dim_0_size == 288u &&
                      p.tensors[0].dim_1_size == 5120u && p.tensors[1].dim_0_size == 18u && p.tensors[2].dim_0_size == 576u,
                  tag + "the plan binder still gives the tile's true shapes [288, 5120] and [18, 5120]: " + err);
            CHECK(!run_live(d, false, err) && err.find("64 wide tail") != std::string::npos,
                  tag + "a step no overlay took fails closed before the dense w2 tile, by name: " + err);
            CHECK(run_live(d, true, err), tag + "with the routed experts taken over the step runs to its end: " + err);
            FastPath fp;
            fp.copy = [](uint64_t, void*, uint64_t, bool, std::string*) { return true; };
            CHECK(d.enable_fast_path(fp, &err), tag + "the sparse expert mask holds 384 local experts: " + err);
        }
    }
}

// Random router picks of `rows` tokens, top_k distinct experts a token.
std::vector<int32_t> random_picks(uint32_t rows, uint32_t top_k, uint32_t seed) {
    std::mt19937         rng(seed);
    std::vector<int32_t> ids;
    std::vector<int32_t> all(static_cast<size_t>(kExperts));
    for (size_t i = 0; i < all.size(); ++i) all[i] = static_cast<int32_t>(i);
    for (uint32_t t = 0u; t < rows; ++t) {
        std::shuffle(all.begin(), all.end(), rng);
        ids.insert(ids.end(), all.begin(), all.begin() + top_k);
    }
    return ids;
}

// CompactMoE's routing of a 2048 row prefill chunk on one rank: every pick the rank holds lands on its local expert
// once with its weight, and the Tight-M packing fits the plan's cap. Returns the picks routed.
bool routes_as_the_shard(const CompactMoeOwner& own, const MoeRankShard& shard, uint32_t& routed_out, std::string& why) {
    constexpr uint32_t         kRows = 2048u, kTopK = 6u, kMExp = 128u;
    const std::vector<int32_t> ids = random_picks(kRows, kTopK, 20261221u);
    std::vector<float>         w(ids.size());
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.001f * static_cast<float>(i % 997u + 1u);
    std::vector<uint32_t>         counts(own.n_local, 0u);
    std::vector<TightMRoutedItem> routed(ids.size());
    routed_out = collect_tight_m_routed_into(ids.data(), w.data(), kRows, kTopK, own.rank, own.world, own.n_local,
                                             counts.data(), routed.data());
    uint32_t want = 0u;
    for (const int32_t e : ids) want += shard.local_of(e) >= 0 ? 1u : 0u;
    if (routed_out != want) return (why = "routed " + std::to_string(routed_out) + " picks of " + std::to_string(want), false);
    for (uint32_t i = 0u; i < routed_out; ++i) {
        const TightMRoutedItem& it = routed[i];
        if (int64_t(it.local_slot) != shard.local_of(ids[it.tk]) || it.w != w[it.tk] || it.tok != int32_t(it.tk / kTopK)) {
            return (why = "pick " + std::to_string(it.tk) + " is not on its local expert", false);
        }
    }
    TightMPackPlan plan;
    const uint32_t cap = own.n_local * kMExp;
    if (!build_tight_m_plan(own.n_local, cap, kTightMNoM4Mask, counts.data(), plan, own.n_local) ||
        plan.total_packed_rows < routed_out || plan.total_packed_rows > cap) {
        return (why = "the Tight-M packing does not fit " + std::to_string(cap) + " rows", false);
    }
    return true;
}

// The FP8 MME templates of every Tight-M bucket at this owner's shapes, from the dense tiles' shape keys.
bool fp8_templates_compile(const RankDriver& d, const CompactMoeOwner& own, std::string& why) {
    const banz::OpDispatchRecord* up = find_record(d.trace(), 0, "dsv4_moe_up/t0");
    const banz::OpDispatchRecord* dn = find_record(d.trace(), 0, "dsv4_moe_down/t0");
    if (up == nullptr || dn == nullptr) return (why = "no dense tile to take the shape from", false);
    for (const uint32_t m : kTightMBuckets) {
        const ::ge::MmeShapeKey uk = compact_moe_up_key(up->mme_shape, m, kHidden, own.inter);
        const ::ge::MmeShapeKey dk = compact_moe_down_key(dn->mme_shape, m, kHidden, own.inter);
        if (uk.m != m || uk.k != kHidden || uk.n != own.inter || uk.c_row_stride != 2u * own.inter || dk.m != m ||
            dk.k != own.inter || dk.n != kHidden || dk.c_row_stride != 0u) {
            return (why = "the compact shape keys are not [m, 5120] x [5120, inter] and [m, inter] x [inter, 5120]", false);
        }
        std::string e;
        if (!compile_fp8_mme_template(uk, false, ::ge::MmeMemorySpace::SRAM, &e).has_value() ||
            !compile_fp8_mme_template(dk, false, ::ge::MmeMemorySpace::SRAM, &e).has_value()) {
            return (why = "M = " + std::to_string(m) + ": " + e, false);
        }
    }
    return true;
}

// Tile 2 l and 2 l + 1 of the up projection are w1 and w3 of local expert l, tile l of the down projection its w2:
// the addresses CompactMoE reads off the plan are the stored tensors of the expert the shard names, in the two SRAM
// slot buffers.
bool tiles_name_the_shards_experts(RankDriver& d, const WeightAddrs& addrs, const MoeRankShard& shard,
                                   std::string& why) {
    const banz::LiveStepBuffers bufs = d.buffers(kArenaVa);
    const BindFn&               bind = bufs.tpc_plan_bind_cb ? bufs.tpc_plan_bind_cb : bufs.tpc_params_cb;
    const uint32_t              I = static_cast<uint32_t>(shard.moe_local_inter), E = static_cast<uint32_t>(shard.moe_local_experts);
    struct Part {
        const char* part;
        const char* op;
        uint32_t    tile, bytes_k, n;
    };
    for (const uint32_t l : {0u, 1u, 95u, E - 1u}) {
        const Part parts[] = {{"w1", "dsv4_moe_up", 2u * l, kHidden / 2u, I},
                              {"w3", "dsv4_moe_up", 2u * l + 1u, kHidden / 2u, I},
                              {"w2", "dsv4_moe_down", l, I / 2u, kHidden}};
        for (const Part& pt : parts) {
            const std::string     tile = std::string(pt.op) + "/x" + std::to_string(pt.tile) + ".0";
            const std::string     base = expert_name(0, shard.expert_id(l), pt.part);
            ::ge::TpcLaunchParams p;
            std::string           err;
            if (!bind_record(d, bind, tile, p, err)) return (why = tile + ": " + err, false);
            const auto wv = addrs.sources.find(base + ".weight"), sv = addrs.sources.find(base + ".scale");
            if (wv == addrs.sources.end() || sv == addrs.sources.end() || tpc_tensor_va(p.tensors[0]) != wv->second ||
                tpc_tensor_va(p.tensors[1]) != sv->second || p.tensors[0].dim_0_size != pt.bytes_k ||
                p.tensors[0].dim_1_size != pt.n || p.tensors[1].dim_0_size != pt.bytes_k / 16u) {
                return (why = tile + " does not read " + base, false);
            }
            const auto bank = bufs.op_weight_vas.find("L0." + std::string(pt.op) + "/t" + std::to_string(pt.tile));
            if (bank == bufs.op_weight_vas.end() || (bank->second != d.slots()[0] && bank->second != d.slots()[1])) {
                return (why = tile + " has no SRAM slot buffer", false);
            }
        }
    }
    return true;
}

// CompactMoE's plan on both layouts, as far as the CPU reaches (plan_for itself needs an open card): the owner world,
// the routing and packing of a prefill chunk, the FP8 MME templates, the tile addresses, the unpack launch.
void test_compact_moe_plans_tp4_shard(const std::string& root) {
    uint32_t tp_routed = 0u, ep_routed = 0u;
    for (const bool tp : {false, true}) {
        for (uint32_t rank = 0u; rank < kWorld; ++rank) {
            const std::string tag = std::string(tp ? "TP4-sharded" : "EP4") + " rank " + std::to_string(rank) + ": ";
            const MoeRankShard shard = MoeRankShard::make(tp, kWorld, rank, kExperts, kInter);
            RankDriver         d;
            BootState          st;
            std::string        err, why;
            if (rank == 1u) {  // one compiled plan a layout is enough for the plan-side checks
                CHECK(boot_plan(root, rank, tp, d, st, err), tag + "boot: " + err);
                CHECK(register_trace_kernels(d.trace(), d.registry()), tag + "kernels registered");
            } else {
                CHECK(d.compile(serving_options(root, rank, tp), &err), tag + "compile: " + err);
            }
            const CompactMoeOwner own = CompactMoeOwner::of(d.graph(), rank, kWorld);
            if (tp) {
                CHECK(own.tp_sharded && own.world == 1u && own.rank == 0u && own.n_local == 384u && own.inter == 576u &&
                          own.needs_fp8() && own.fp8_dims_ok(kHidden),
                      tag + "the plan owns all 384 experts at 576, one owner world, FP8 only");
            } else {
                CHECK(!own.tp_sharded && own.world == kWorld && own.rank == rank && own.n_local == 96u &&
                          own.inter == 2304u && !own.needs_fp8() && own.fp8_dims_ok(kHidden),
                      tag + "the plan owns the 96 whole experts e % 4 == rank at 2304, as before");
            }
            for (int32_t gid = -1; gid <= kExperts; ++gid) {
                CHECK(own.local_of(gid) == shard.local_of(gid), tag + "the owner maps expert ids as the shard does");
            }
            uint32_t routed = 0u;
            CHECK(routes_as_the_shard(own, shard, routed, why), tag + "prefill routing: " + why);
            (tp ? tp_routed : ep_routed) += routed;
            CHECK(!tp || routed == 2048u * 6u, tag + "a TP-sharded rank runs every pick of the chunk");
            if (rank != 1u) continue;
            CHECK(fp8_templates_compile(d, own, why), tag + "FP8 MME templates of every Tight-M bucket: " + why);
            const ::ge::MmeShapeKey uk = compact_moe_up_key({}, 128u, kHidden, own.inter);
            const ::ge::MmeShapeKey dk = compact_moe_down_key({}, 128u, kHidden, own.inter);
            CHECK(dual_mme_shape_eligible(dk) && dual_mme_shape_eligible(uk) == !tp,
                  tag + "the down GEMM stays Dual-MME eligible; a 576 wide up GEMM runs single (N off the 256 grid)");
            CHECK(tiles_name_the_shards_experts(d, st.addrs, shard, why), tag + "tile addresses: " + why);
            const ::ge::TpcLaunchParams w2 =
                make_fp8_unpack_sram_params(0x10u, 0x20u, true, 0x100u, 0x200u, 0x300u, 0x400u, 0x500u, own.inter, kHidden, true);
            CHECK(w2.tensors[0].dim_0_size == own.inter / 2u && w2.tensors[1].dim_0_size == own.inter / 32u &&
                      w2.tensors[2].dim_0_size == own.inter && w2.srfs[0] == own.inter / 256u &&
                      w2.tensors[0].dim_0_size == w2.srfs[0] * 128u + (tp ? 32u : 0u),
                  tag + "the w2 FP8 unpack binds its true K: whole tiles, plus the 32 tail bytes the kernel's tail "
                        "path keys on when TP-sharded");
        }
    }
    CHECK(ep_routed == 2048u * 6u && tp_routed == 4u * 2048u * 6u,
          "EP4 runs each pick on one rank, TP4 on all four (a quarter of the expert each)");
    ::setenv("BANZ_DSV41_EPLB", "1", 1);
    const bool ep_on = eplb_applies(false, kWorld), tp_off = !eplb_applies(true, 1u), one_off = !eplb_applies(false, 1u);
    ::unsetenv("BANZ_DSV41_EPLB");
    CHECK(ep_on && tp_off && one_off && !eplb_applies(false, kWorld),
          "EPLB follows its switch on an EP pack and is off on a TP-sharded one whatever the switch says");
}

// ---------------------------------------------------------------- 4. the double-buffered chunk at 576

::ge::MmeDescriptorTemplate moe_tmpl(uint32_t m, uint32_t k, uint32_t n) {
    return synthetic_tmpl(m, k, n, ::ge::MmeDType::FP8_143);
}

constexpr uint64_t kSramBase = 0x1000FFFFFD000000ULL;

void test_dd_4op_geometry_at_576() {
    const DdFixture     tp(true), ep(false);
    const Dd4OpGeometry g = Dd4OpGeometry::route_set(tp.dims), g_ep = Dd4OpGeometry::route_set(ep.dims);
    constexpr uint64_t  kMiB16 = 1ull << 16u; // sizes below are in 1 / 16 MiB
    CHECK(g.valid() && g.inter == 576u && g.local_experts == 96u && g.tp_sharded && g.inter_tail64() &&
              g.w13_fp8_bytes() == 2ull * 576u * 5120u && g.w13_fp8_bytes() == 90u * kMiB16 /* 5.625 MiB */ &&
              g.w13_bf16_bytes() == 180u * kMiB16 /* 11.25 MiB */ && g.w2_fp8_bytes() == 45u * kMiB16 /* 2.8125 MiB */,
          "TP4 chunk geometry: tiles sized by the rank's intermediate 576, a 64 wide tail (576 % 256 == 64)");
    CHECK(g_ep.inter == 2304u && g_ep.local_experts == 96u && !g_ep.tp_sharded && !g_ep.inter_tail64() &&
              g_ep.w1_fp8_bytes() == 2304ull * 5120u,
          "EP4 chunk geometry is unchanged: 2304, no tail");
    const Dd4OpGeometry whole_rank = Dd4OpGeometry::tp4(ep.dims);
    CHECK(whole_rank.inter == 576u && whole_rank.local_experts == 384u && whole_rank.tp_sharded,
          "Dd4OpGeometry::tp4 keeps naming the whole rank: 384 experts x 576");
    const Dd4OpKernelCaps caps = Dd4OpKernelCaps::of(tp.dims, tp.kb), ep_caps = Dd4OpKernelCaps::of(ep.dims, ep.kb);
    CHECK(caps.mode1_inter_tail64 && caps.tp_channel_tables && !ep_caps.tp_channel_tables,
          "the engine vouches for the tail ELF and, on a TP4-sharded pack only, for TP channel tables");
}

// SRAM fit: at 576 the two w13 banks AND two w2 banks of their own fit under the cap with the tiles.
void check_4op_sram_fit(uint32_t cap) {
    const DdFixture     tp(true), ep(false);
    const Dd4OpGeometry g = Dd4OpGeometry::route_set(tp.dims), g_ep = Dd4OpGeometry::route_set(ep.dims);
    std::string         err;
    Dd4OpSramLayout     own{}, ep_own{};
    CHECK(Dd4OpSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, cap, g, own, &err), "576 SRAM: " + err);
    CHECK(!own.w2_overlays_w13 && own.total_bytes <= kDirectDecodeMaxSramBytes &&
              own.w13_bank[1] == own.w13_bank[0] + g.w13_fp8_bytes() && own.w2_bank[1] == own.w2_bank[0] + g.w2_fp8_bytes() &&
              own.w2_bank[0] >= own.w13_bank[1] + g.w13_fp8_bytes() && own.x_tile[0] >= own.w2_bank[1] + g.w2_fp8_bytes(),
          "at 576 both w13 banks and both w2 banks fit");
    CHECK(Dd4OpSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, cap, g_ep, ep_own, &err) &&
              ep_own.w2_overlays_w13 && ep_own.total_bytes <= kDirectDecodeMaxSramBytes,
          "at 2304 w2 still shares the w13 banks");
    DirectDecodeRmwSramLayout rmw{};
    CHECK(DirectDecodeRmwSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, cap, tp.dims, rmw, &err), err);
    CHECK(rmw.rmw_slot[1] == rmw.rmw_slot[0] + 576ull * 5120u &&
              rmw.hq_tile[1] - rmw.hq_tile[0] == dd_align_up(cap * 576u, 256u) && rmw.total_bytes <= kDirectDecodeMaxSramBytes,
          "the engine's RMW slots and tiles are sized by the rank's intermediate");
}

// The chunk on banks of its own: Mode 0 and Mode 1 tensors at 576, and every missing voucher blocks it.
void check_4op_chunk_at_576(uint32_t cap) {
    const DdFixture                   tp(true);
    const Dd4OpGeometry               g   = Dd4OpGeometry::route_set(tp.dims);
    const ::ge::MmeDescriptorTemplate w13 = moe_tmpl(cap, 5120u, 1152u), w2 = moe_tmpl(cap, 576u, 5120u);
    const Dd4OpKernelCaps             caps = Dd4OpKernelCaps::of(tp.dims, tp.kb);
    std::string                       err;
    Dd4OpSramLayout                   own{};
    CHECK(Dd4OpSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, cap, g, own, &err), err);
    Dd4OpChunkRequest rq{};
    rq.k_exp = 5u;
    rq.cap   = cap;
    rq.rows  = 48u;
    Dd4OpChunk chunk{};
    CHECK(Dd4OpDoubleBufMoe::emit_double_buf_rmw_chunk(rq, g, own, tp.kb.rmw_2op_f8, &w13, &w2, tp.ws,
                                                       Dd4OpLayerVas::sentinels(), chunk, &err, caps),
          "576 chunk: " + err);
    CHECK(chunk.ops.size() == chunk.steps.size() && !chunk.ops.empty(), "one launch a step");
    for (size_t i = 0u; i < chunk.steps.size(); ++i) {
        const auto&         t    = chunk.ops[i].tpc.tensors;
        const Dd4OpStepKind kind = chunk.steps[i].kind;
        CHECK(kind != Dd4OpStepKind::kUnpackW13 ||
                  (t[0].dim_0_size == 2560u && t[0].dim_1_size == 1152u && t[0].dim_2_size == 96u &&
                   t[1].dim_0_size == 160u && t[2].dim_0_size == 1152u && t[3].dim_1_size == 1152u),
              "Mode 0 unpacks w1 || w3 of [5120, 2 x 576] for the 96 experts of a route set");
        CHECK(kind != Dd4OpStepKind::kSwigluUnpackW2 ||
                  (t[0].dim_0_size == 288u && t[0].dim_1_size == 5120u && t[1].dim_0_size == 18u &&
                   t[3].dim_0_size == 576u && t[8].dim_0_size == 1152u && t[10].dim_0_size == 576u),
              "Mode 1 activates 576 and unpacks w2 of 288 bytes and 18 scales a row (2 tiles + the tail)");
    }
    const Dd4OpKernelCaps no_tail{false, true}, no_tables{true, false};
    CHECK(!Dd4OpDoubleBufMoe::can_emit(rq, g, own, tp.kb.rmw_2op_f8, &w13, &w2, no_tail, false, &err) &&
              err.find("64-wide") != std::string::npos,
          "no tail ELF, no 576 chunk");
    CHECK(!Dd4OpDoubleBufMoe::can_emit(rq, g, own, tp.kb.rmw_2op_f8, &w13, &w2, no_tables, false, &err) &&
              !Dd4OpDoubleBufMoe::can_emit(rq, g, own, tp.kb.rmw_2op_f8, &w13, &w2, caps, true, &err),
          "no TP channel tables or a ragged pack, no 576 chunk");
}

// The engine's two chains on its own 4-slot layout: the double-buffered drop-in and its single-buffer chain.
void check_engine_chains_at_576(uint32_t cap) {
    const DdFixture                   tp(true);
    const ::ge::MmeDescriptorTemplate w13 = moe_tmpl(cap, 5120u, 1152u), w2 = moe_tmpl(cap, 576u, 5120u);
    const auto                        st  = static_cast<uint32_t>(ExpertBlock::of(tp.dims).stride);
    std::string                       err, why;
    DirectDecodeRmwSramLayout         rmw{};
    CHECK(DirectDecodeRmwSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, cap, tp.dims, rmw, &err), err);
    const auto ops = emit_double_buf_rmw_chunk(6u, cap, 96u, 0u, 48u, true, tp.dims, rmw, tp.kb, &w13, &w2, tp.ws, st, st,
                                               st, st, false, true, &why);
    CHECK(!ops.empty(), "the engine drop-in builds the 576 chunk: " + why);
    DirectDecodeKernelBank old_elf = tp.kb;
    old_elf.rmw_inter_tail64       = false;
    const auto declined = emit_double_buf_rmw_chunk(6u, cap, 96u, 0u, 48u, true, tp.dims, rmw, old_elf, &w13, &w2, tp.ws,
                                                    st, st, st, st, false, true, &why);
    CHECK(declined.empty() && why.find("64-wide") != std::string::npos,
          "the drop-in declines on an ELF without the tail, so the engine keeps its own chain");
    const auto own_ops = detail_dag::build_rmw_moe_chain_ops(6u, cap, 96u, 0u, 48u, true, false, tp.dims, rmw, tp.kb, &w13,
                                                             &w2, tp.ws, st, st, st, st);
    const auto mode1   = std::find_if(own_ops.begin(), own_ops.end(), [](const ::ge::ChainOpSpec& op) {
        return op.engine_group == ::ge::kScalGroupTpc && op.tpc.srfs[0] == 1u;
    });
    CHECK(mode1 != own_ops.end() && mode1->tpc.tensors[0].dim_0_size == 288u && mode1->tpc.tensors[1].dim_0_size == 18u &&
              mode1->tpc.tensors[0].dim_2_size == 96u,
          "the engine's chain reads w2 as [288, 5120, 96] with 18 scale blocks");
}

void test_dd_4op_plan_at_inter_576() {
    for (const uint32_t cap : {8u, 32u}) {
        check_4op_sram_fit(cap);
        check_4op_chunk_at_576(cap);
        check_engine_chains_at_576(cap);
    }
}

// ---------------------------------------------------------------- 5. math

// MXFP4 as the pack stores it: E2M1 values two a byte (even value in the low nibble) with one E8M0 scale per 32
// values along the input dim K.
struct Mxfp4 {
    int64_t              rows = 0, k = 0;
    std::vector<uint8_t> weight; // [rows, k / 2]
    std::vector<uint8_t> scale;  // [rows, k / 32]

    static Mxfp4 random(int64_t rows, int64_t k, std::mt19937& rng) {
        Mxfp4 m{rows, k, std::vector<uint8_t>(size_t(rows * k / 2)), std::vector<uint8_t>(size_t(rows * k / 32))};
        for (uint8_t& b : m.weight) b = static_cast<uint8_t>(rng());
        for (uint8_t& s : m.scale) s = static_cast<uint8_t>(121u + rng() % 5u); // 2^-6 .. 2^-2
        return m;
    }
    double at(int64_t row, int64_t col) const {
        static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
        const uint8_t byte   = weight[size_t(row * (k / 2) + col / 2)];
        const uint8_t nibble = (col % 2 == 0) ? (byte & 0xFu) : (byte >> 4u);
        const double  value  = (nibble & 8u) ? -kMag[nibble & 7u] : kMag[nibble & 7u];
        return std::ldexp(value, int(scale[size_t(row * (k / 32) + col / 32)]) - 127);
    }
    // Rows [first, first + count): what rank r keeps of w1 and w3 (a plain byte range).
    Mxfp4 row_slice(int64_t first, int64_t count) const {
        return Mxfp4{count, k, {weight.begin() + first * (k / 2), weight.begin() + (first + count) * (k / 2)},
                     {scale.begin() + first * (k / 32), scale.begin() + (first + count) * (k / 32)}};
    }
    // K columns [first, first + count): what rank r keeps of w2 (bytes [first / 2, ...) and scales [first / 32, ...)).
    Mxfp4 k_slice(int64_t first, int64_t count) const {
        Mxfp4 out{rows, count, {}, {}};
        for (int64_t r = 0; r < rows; ++r) {
            const auto w = weight.begin() + r * (k / 2) + first / 2;
            const auto s = scale.begin() + r * (k / 32) + first / 32;
            out.weight.insert(out.weight.end(), w, w + count / 2);
            out.scale.insert(out.scale.end(), s, s + count / 32);
        }
        return out;
    }
};

double swiglu(double gate, double up, double limit) {
    const double g = std::min(gate, limit), u = std::clamp(up, -limit, limit);
    return g / (1.0 + std::exp(-g)) * u;
}

// One expert on one row: w2 (SiLU(w1 x) * (w3 x)), [hidden] outputs. w1, w3 are [inter, hidden], w2 is [hidden, inter].
std::vector<double> expert_out(const Mxfp4& w1, const Mxfp4& w3, const Mxfp4& w2, const std::vector<double>& x) {
    const int64_t       inter = w1.rows, hidden = w1.k;
    std::vector<double> h(size_t(inter), 0.0), y(size_t(hidden), 0.0);
    for (int64_t i = 0; i < inter; ++i) {
        double gate = 0.0, up = 0.0;
        for (int64_t c = 0; c < hidden; ++c) {
            gate += w1.at(i, c) * x[size_t(c)];
            up += w3.at(i, c) * x[size_t(c)];
        }
        h[size_t(i)] = swiglu(gate, up, 10.0);
    }
    for (int64_t o = 0; o < hidden; ++o) {
        for (int64_t i = 0; i < inter; ++i) y[size_t(o)] += w2.at(o, i) * h[size_t(i)];
    }
    return y;
}

constexpr int64_t kMathHidden = 64, kMathInter = 2304, kMathLocal = kMathInter / kWorld; // the real intermediate

struct ExpertWeights {
    Mxfp4 w1, w3, w2;
};

// The four ranks' partials of one routed row, each with the route weight applied to its own slice once: the sum in
// FP64, and in FP32 as the AllReduce reduces them. The slices are the repack's byte slices: rows of w1 and w3, the
// matching K columns of w2 (288 bytes, 18 scales a row).
void sum_rank_slices(const ExpertWeights& e, const std::vector<double>& x, double route_w, std::vector<double>& sum,
                     std::vector<float>& sum_f32) {
    for (int64_t r = 0; r < kWorld; ++r) {
        const int64_t first = r * kMathLocal;
        const Mxfp4   w1_r = e.w1.row_slice(first, kMathLocal), w3_r = e.w3.row_slice(first, kMathLocal);
        const Mxfp4   w2_r = e.w2.k_slice(first, kMathLocal);
        CHECK(w2_r.weight.size() == size_t(kMathHidden * 288) && w2_r.scale.size() == size_t(kMathHidden * 18) &&
                  w1_r.weight.size() == size_t(kMathLocal * kMathHidden / 2),
              "a rank's slice of w2 is 288 bytes and 18 scales a row");
        // 576 r starts on a byte and on a scale group: a byte slice holds the expert's own values, none recomputed.
        for (int64_t i = 0; i < kMathLocal; i += 13) {
            CHECK(w2_r.at(i % kMathHidden, i) == e.w2.at(i % kMathHidden, first + i) &&
                      w1_r.at(i, i % kMathHidden) == e.w1.at(first + i, i % kMathHidden),
                  "a rank's slice holds the expert's own values");
        }
        const std::vector<double> part = expert_out(w1_r, w3_r, w2_r, x);
        for (int64_t o = 0; o < kMathHidden; ++o) {
            sum[size_t(o)] += route_w * part[size_t(o)];
            sum_f32[size_t(o)] += static_cast<float>(route_w * part[size_t(o)]);
        }
    }
}

void test_tp4_slices_sum_to_the_whole_expert() {
    std::mt19937 rng(1214u);
    CHECK(MoeRankShard::make(true, kWorld, 0, kExperts, kMathInter).moe_local_inter == 576, "four slices of 576");
    double worst = 0.0, worst_f32 = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        const ExpertWeights e{Mxfp4::random(kMathInter, kMathHidden, rng), Mxfp4::random(kMathInter, kMathHidden, rng),
                              Mxfp4::random(kMathHidden, kMathInter, rng)};
        std::vector<double> x(static_cast<size_t>(kMathHidden), 0.0);
        for (double& v : x) v = (double(rng() % 2001u) - 1000.0) / 250.0;
        const double              route_w = 0.05 + double(rng() % 900u) / 1000.0;
        const std::vector<double> whole   = expert_out(e.w1, e.w3, e.w2, x);
        std::vector<double>       sum(size_t(kMathHidden), 0.0);
        std::vector<float>        sum_f32(size_t(kMathHidden), 0.0f);
        sum_rank_slices(e, x, route_w, sum, sum_f32);
        double scale = 0.0;
        for (const double v : whole) scale = std::max(scale, std::fabs(route_w * v));
        CHECK(scale > 1e-3, "the expert's output is not degenerate");
        for (size_t o = 0u; o < whole.size(); ++o) {
            worst     = std::max(worst, std::fabs(sum[o] - route_w * whole[o]) / scale);
            worst_f32 = std::max(worst_f32, std::fabs(double(sum_f32[o]) - route_w * whole[o]) / scale);
        }
    }
    std::printf("  sum of 4 rank slices vs the whole expert: max rel diff %.3e (FP64), %.3e (FP32 reduce)\n", worst, worst_f32);
    CHECK(worst < 1e-12, "sum over ranks of w * w2_r(SwiGLU(w1_r x, w3_r x)) equals w * w2(SwiGLU(w1 x, w3 x))");
    CHECK(worst_f32 < 1e-5, "the same holds through an FP32 reduction of the four partials");
    // The plan matches the math: every expert runs on 4 ranks, once each (see the route set and planner set tests).
    const DdFixture tp(true);
    CHECK(tp.dims.ranks_per_expert() == 4u && tp.dims.route_sets() * tp.dims.local_experts == 384u,
          "the plan runs each expert on 4 ranks, once each");
}

// The replicated shared expert is added once, on rank 0, on both layouts: the routed sharding does not touch it.
void test_shared_expert_added_once() {
    for (const bool tp_sharded : {false, true}) {
        const DdFixture fx(tp_sharded);
        uint32_t        adders = 0u;
        for (uint32_t rank = 0u; rank < kWorld; ++rank) {
            DirectDecodeRmwSramLayout rmw{};
            std::string               err;
            CHECK(DirectDecodeRmwSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 8u, fx.dims, rmw, &err),
                  err);
            // The engine's rule (`adds_shared_expert`): rank 0 adds it, ranks 1..3 skip it.
            const auto ops = detail_dag::build_zero_expert_send_ops(8u, fx.dims, rmw, fx.kb, fx.ws, rank == 0u);
            CHECK(ops.size() == 1u && ops[0].tpc.srfs[0] == 2u, "the epilogue is one Mode 2 launch");
            const uint32_t flags = ops[0].tpc.srfs[6];
            CHECK(((flags & 32u) != 0u) != ((flags & 16u) != 0u), "the epilogue either adds or skips the shared expert");
            adders += (flags & 32u) != 0u ? 1u : 0u;
            CHECK(ops[0].tpc.tensors[0].dim_0_size == fx.dims.rank_moe_inter() / 2u, "the epilogue's idle tensors follow the width");
        }
        CHECK(adders == 1u, "exactly one rank adds the shared expert before the FFN AllReduce");
    }
}

// The whole boot of one TP4-sharded rank in one place: setup_rank's plan, CompactMoE's plan of the prefill chunk and
// Direct Decode's 40 layer step all succeed on 384 x 576, and the step runs once the routed experts are taken over.
void test_tp4_pack_boots_end_to_end(const std::string& root) {
    RankDriver  d;
    BootState   st;
    std::string err, why;
    CHECK(boot_plan(root, 2u, true, d, st, err), "setup_rank's graph plan on a TP4-sharded pack: " + err);
    const MoeRankShard    shard = moe_rank_shard(d.graph());
    const CompactMoeOwner own   = CompactMoeOwner::of(d.graph(), 2u, kWorld);
    uint32_t              routed = 0u;
    CHECK(shard.tp_sharded_moe && d.local_experts() == 384u && own.n_local == 384u && own.inter == 576u,
          "the graph, the driver and CompactMoE agree on 384 x 576");
    CHECK(register_trace_kernels(d.trace(), d.registry()), "kernels registered");
    CHECK(routes_as_the_shard(own, shard, routed, why) && fp8_templates_compile(d, own, why) &&
              tiles_name_the_shards_experts(d, st.addrs, shard, why),
          "CompactMoE's plan of the prefill chunk: " + why);
    CHECK(run_live(d, true, err), "the step runs with the routed experts taken over: " + err);
    const DdFixture   fx(true);
    const RouteCounts counts = {{{5u, 0u, kAbi}, {0u, 0u, kAbi}, {30u, 3u, kAbi}, {0u, 0u, kAbi}}};
    const StepResult  dd     = step24(fx, counts);
    CHECK(dd.ok && dd.asked == 4u && dd.st.layers_executed == 40u, "Direct Decode's plan and 40 layer step: " + dd.err);
}

} // namespace

int main(int argc, char** argv) {
    const std::string root    = argc > 1 ? argv[1] : ".";
    const char*       scratch = std::getenv("BANZ_TEST_SCRATCH");
    if (scratch == nullptr || *scratch == '\0') {
        std::fprintf(stderr, "test_dsv41_tp4_moe_loader: set BANZ_TEST_SCRATCH to a throwaway folder for its pack files\n");
        return 2;
    }
    const std::string dir = std::string(scratch) + "/tp4_moe_loader_tmp";
    fs::remove_all(dir);
    fs::create_directories(dir);

    RUN_TEST(test_ep4_pack_detection, root);
    RUN_TEST(test_tp4_layout_tags);
    RUN_TEST(test_tp4_rank_shard);
    RUN_TEST(test_tp4_graph_pieces_and_slots, root);
    RUN_TEST(test_compact_windows_follow_shard, root);
    RUN_TEST(test_mtp_graph_stays_ep, root);
    RUN_TEST(test_chan_scale_table_geometry);
    RUN_TEST(test_pack_folder_detection, dir);
    RUN_TEST(test_upload_rule_follows_layout, dir);
    RUN_TEST(test_card_upload_carries_layout);
    RUN_TEST(test_direct_decode_dims);
    RUN_TEST(test_vmoe_layout_follows_pack);
    RUN_TEST(test_vmoe_windows_over_repacked_block);
    RUN_TEST(test_vmoe_planner_sets_cover_once);
    RUN_TEST(test_route_sets_cover_every_expert_once);
    RUN_TEST(test_route_set_tables_and_bases);
    RUN_TEST(test_engine_tp4_fails_closed);
    RUN_TEST(test_engine_tp4_step_over_two_sets);
    RUN_TEST(test_engine_tp4_reused_image_waits);
    RUN_TEST(test_engine_tp4_empty_sets_and_overflow);
    RUN_TEST(test_engine_ep4_step_unchanged);
    RUN_TEST(test_engine_tp4_inline_vmoe);
    RUN_TEST(test_setup_rank_plan_boots_both_layouts, root);
    RUN_TEST(test_compact_moe_plans_tp4_shard, root);
    RUN_TEST(test_dd_4op_geometry_at_576);
    RUN_TEST(test_dd_4op_plan_at_inter_576);
    RUN_TEST(test_tp4_slices_sum_to_the_whole_expert);
    RUN_TEST(test_shared_expert_added_once);
    RUN_TEST(test_tp4_pack_boots_end_to_end, root);

    fs::remove_all(dir);
    std::printf("\n%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
