// The DeepSeek V4.1 1214 weight slots and their binding (see banz/dsv41_weights.hpp).
#include "banz/dsv41_weights.hpp"

#include "banz/dsv41_upload.hpp"
#include "banz/weight_upload.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <variant>

namespace banz::dsv41 {
namespace {

using DT = ge::BnzwDType;

constexpr int64_t kHcScales = 3;  // model.py hc_*_scale: the pre, post and comb scales of one mHC stage
constexpr int64_t kBlock    = 32; // values per E8M0 scale along each blocked dim

// The 1214 dims the slots need, from the compiled graph's spec, TP world and rank.
struct Dims {
    int64_t hidden = 0, hc = 1, streams = 0, mixes = 0, q_lora = 0, kv_lora = 0, heads = 0, experts = 0, vocab = 0;
    int64_t index_hd = 0; // the indexer head dim (k_norm width)
    int64_t world = 1, rank = 0, local = 0; // local: the routed experts this rank holds
    bool    tp_sharded_moe    = false;      // every rank holds a slice of every routed expert (MoeRankShard)
    int64_t moe_local_inter   = 0;          // intermediate width this rank holds of an expert
    int64_t moe_local_experts = 0;          // == local
    MoeRankShard shard;                     // the three fields above with the expert id mapping
};

Dims dims_of(const ge::LayerGraph& g) {
    const ge::ModelGraphSpec& s  = g.spec();
    const int64_t             hc = std::max<uint32_t>(1u, s.residual.hc_mult);
    Dims                      d;
    d.world   = std::max<uint32_t>(1u, g.world_size());
    d.rank    = g.options().rank;
    d.hidden  = s.hidden_size;
    d.hc      = hc;
    d.streams = hc * d.hidden;
    d.mixes   = (2 + hc) * hc;
    d.q_lora  = s.attention.q_lora_rank;
    d.kv_lora = s.attention.kv_lora_rank;
    d.heads   = s.attention.num_attention_heads / d.world;
    d.experts = s.ffn.moe.n_routed_experts;
    d.shard   = moe_rank_shard(g);
    d.tp_sharded_moe    = d.shard.tp_sharded_moe;
    d.moe_local_inter   = d.shard.moe_local_inter;
    d.moe_local_experts = d.shard.moe_local_experts;
    d.local   = d.shard.moe_local_experts;
    d.vocab   = s.vocab_size;
    d.index_hd = s.attention.sparse_indexer.head_dim;
    return d;
}

WeightSlot tpc(const std::string& op, const std::string& param, const std::string& tensor, DT dt,
               std::vector<int64_t> shape) {
    return WeightSlot{op + "|" + param, tensor, dt, std::move(shape), SlotUse::Param};
}

bool has_op(const ge::LayerPlan& lp, const std::string& op) {
    return std::any_of(lp.ops.begin(), lp.ops.end(), [&op](const ge::LayerOpNode& n) { return n.name == op; });
}

// B's rows (n times the batch) and K of layer lp's GEMM `op`; false when the layer has none.
bool gemm_dims(const ge::LayerPlan& lp, const std::string& op, int64_t& n, int64_t& k) {
    for (const auto& node : lp.ops) {
        const auto* p = node.name == op ? std::get_if<ge::OpMmeGemmPayload>(&node.payload) : nullptr;
        if (p == nullptr) continue;
        n = static_cast<int64_t>(p->shape.n) * std::max<uint32_t>(1u, p->shape.batch);
        k = static_cast<int64_t>(p->shape.k);
        return true;
    }
    return false;
}

// "<stem>.weight" and "<stem>.scale" at B rows [row, row + rows) and columns [col, col + cols); a `piece_rank` of 0
// or more names that rank file's shared expert piece (piece_name).
BPiece stored(const std::string& stem, int64_t piece_rank, int64_t row, int64_t col, int64_t rows, int64_t cols) {
    const auto name = [&](const char* what) {
        const std::string n = stem + what;
        return piece_rank < 0 ? n : piece_name(n, static_cast<uint32_t>(piece_rank));
    };
    return BPiece{name(".weight"), name(".scale"), row, col, rows, cols};
}

// qkv_a: wq_a rows then wkv rows (the fused N of one GEMM); q_b and wo_b: one piece each.
std::vector<BPiece> attn_pieces(const std::string& op, const std::string& pfx, const Dims& d, int64_t n, int64_t k) {
    if (op == "mla_qkv_a_proj") {
        return {stored(pfx + "attn.wq_a", -1, 0, 0, d.q_lora, k),
                stored(pfx + "attn.wkv", -1, d.q_lora, 0, d.kv_lora, k)};
    }
    if (op == "idx_wq_b") return {stored(pfx + "attn.indexer.wq_b", -1, 0, 0, n, k)}; // this rank's heads (column)
    return {stored(pfx + (op == "mla_q_b_proj" ? "attn.wq_b" : "attn.wo_b"), -1, 0, 0, n, k)};
}

// The shared expert whole, as model.py runs it on every rank: up is w1 then w3, each from every rank file's piece of
// n / 2 / world rows in rank order; down is w2 from every rank file's piece of k / world columns in rank order.
std::vector<BPiece> shared_pieces(bool up, const std::string& pfx, const Dims& d, int64_t n, int64_t k) {
    const std::string   stem = pfx + "ffn.shared_experts.";
    std::vector<BPiece> out;
    if (!up) {
        const int64_t cols = k / d.world;
        for (int64_t r = 0; r < d.world; ++r) out.push_back(stored(stem + "w2", r, 0, r * cols, n, cols));
        return out;
    }
    const int64_t inter = n / 2, rows = inter / d.world;
    for (const int64_t w : {0, 1}) {
        for (int64_t r = 0; r < d.world; ++r) {
            out.push_back(stored(stem + (w == 0 ? "w1" : "w3"), r, w * inter + r * rows, 0, rows, k));
        }
    }
    return out;
}

// This rank's experts in l order, n / local rows each: up is the expert's w1 rows then its w3 rows (the SwiGLU's gate
// rows then up rows), down its w2. EP: l = 0..95 is expert world * l + rank at the whole intermediate (w1 [2304, 5120],
// w2 [5120, 2304]). TP-sharded: l = 0..383 is expert l at this rank's slice (w1 [576, 5120], w2 [5120, 576]). The
// GEMM's n and k carry the width either way, so the pieces follow the graph.
std::vector<BPiece> expert_pieces(bool up, const std::string& pfx, const Dims& d, int64_t n, int64_t k) {
    const int64_t       per = n / std::max<int64_t>(1, d.local);
    std::vector<BPiece> out;
    for (int64_t l = 0; l < d.local; ++l) {
        const std::string e = pfx + "ffn.experts." + std::to_string(d.shard.expert_id(l)) + ".";
        if (!up) {
            out.push_back(stored(e + "w2", -1, l * per, 0, per, k));
            continue;
        }
        out.push_back(stored(e + "w1", -1, l * per, 0, per / 2, k));
        out.push_back(stored(e + "w3", -1, l * per + per / 2, 0, per / 2, k));
    }
    return out;
}

std::vector<BPiece> pieces_of(const std::string& op, const std::string& pfx, const Dims& d, int64_t n, int64_t k) {
    if (op == "engram_wkv") return {stored(pfx + "engram.wkv", -1, 0, 0, n, k)};  // replicated on every rank
    if (op == "dsv4_shared_up" || op == "dsv4_shared_down") return shared_pieces(op == "dsv4_shared_up", pfx, d, n, k);
    if (op == "dsv4_moe_up" || op == "dsv4_moe_down") return expert_pieces(op == "dsv4_moe_up", pfx, d, n, k);
    return attn_pieces(op, pfx, d, n, k);
}

// The GEMMs whose weights B4's pack stores in FP8 or FP4: their B is expanded on chip per tile.
constexpr std::pair<const char*, Expand> kExpanded[] = {
    {"mla_qkv_a_proj", Expand::Fp8Block32}, {"mla_q_b_proj", Expand::Fp8Block32},
    {"attn_o_b_proj", Expand::Fp8Block32},  {"dsv4_shared_up", Expand::Fp8Block32},
    {"dsv4_shared_down", Expand::Fp8Block32}, {"dsv4_moe_up", Expand::Fp4K32},
    {"dsv4_moe_down", Expand::Fp4K32},      {"engram_wkv", Expand::Fp8Block32},
    {"idx_wq_b", Expand::Fp8Block32}};

void add_layer_sources(const ge::LayerPlan& lp, const Dims& d, std::vector<GemmSource>& out) {
    const std::string L = std::to_string(lp.logical_layer_id), pfx = "layers." + L + ".";
    for (const auto& [op, expand] : kExpanded) {
        GemmSource g;
        if (!gemm_dims(lp, op, g.n, g.k)) continue;
        g.key    = "L" + L + "." + op;
        g.expand = expand;
        g.pieces = pieces_of(op, pfx, d, g.n, g.k);
        out.push_back(std::move(g));
    }
}

// The weight and scale slots of every piece, as stored (layouts in Expand).
void add_source_slots(const GemmSource& g, std::vector<WeightSlot>& out) {
    const bool fp4 = g.expand == Expand::Fp4K32;
    for (const BPiece& p : g.pieces) {
        std::vector<int64_t> w{p.rows, fp4 ? p.cols / 2 : p.cols};
        std::vector<int64_t> s{fp4 ? p.rows : p.rows / kBlock, p.cols / kBlock};
        out.push_back(WeightSlot{p.weight, p.weight, fp4 ? DT::I8 : DT::F8_E4M3, std::move(w), SlotUse::Source});
        out.push_back(WeightSlot{p.scale, p.scale, DT::F8_E8M0, std::move(s), SlotUse::Source});
    }
}

// Layer L's GEMMs whose B the pack stores in BF16: read as stored, [out, in] with trans_b. The compressor's wkv and
// wgate are replicated on every rank (shard_axis -1); at ratio 1 wkv alone projects into the latent (csa_wkv_r1).
void add_layer_gemms(const ge::LayerPlan& lp, std::vector<WeightSlot>& out) {
    const std::string L = std::to_string(lp.logical_layer_id), key = "L" + L + ".", pfx = "layers." + L + ".";
    const std::pair<const char*, const char*> list[] = {
        {"attn_o_a_proj", "attn.wo_a.weight"},          {"dsv4_moe_gate", "ffn.gate.weight"},
        {"csa_wkv", "attn.compressor.wkv.weight"},      {"csa_wgate", "attn.compressor.wgate.weight"},
        {"csa_wkv_r1", "attn.compressor.wkv.weight"},  {"idx_wk", "attn.indexer.wk.weight"},
        {"idx_wproj", "attn.indexer.weights_proj.weight"}};
    for (const auto& [op, tensor] : list) {
        int64_t n = 0, k = 0;
        if (!gemm_dims(lp, op, n, k)) continue;
        out.push_back(WeightSlot{key + op, pfx + tensor, DT::BF16, {n, k}, SlotUse::GemmB});
    }
}

// The layer's sink attention op: attn_causal_paged on the window layers, attn_mla_dsa_sparse on the compressed ones;
// empty when the layer has none.
std::string sink_attention_op(const ge::LayerPlan& lp) {
    for (const ge::LayerOpNode& node : lp.ops) {
        const auto* ap = std::get_if<ge::OpAttentionPayload>(&node.payload);
        if (ap != nullptr && ap->has_attn_sink) return node.name;
    }
    return {};
}

// Layer L's TPC weight parameters, read from the pack as stored.
void add_layer_params(const ge::LayerPlan& lp, const Dims& d, std::vector<WeightSlot>& out) {
    const std::string L = std::to_string(lp.logical_layer_id), key = "L" + L + ".", pfx = "layers." + L + ".";
    for (const std::string stage : {"attn", "ffn"}) {
        const std::string op = key + "mhc_pre_" + stage + "_collapse", hc = pfx + "hc_" + stage + "_";
        out.push_back(tpc(op, "fn", hc + "fn", DT::F32, {d.mixes, d.streams}));
        out.push_back(tpc(op, "scale", hc + "scale", DT::F32, {kHcScales}));
        out.push_back(tpc(op, "base", hc + "base", DT::F32, {d.mixes}));
        out.push_back(tpc(op, "weight", pfx + stage + "_norm.weight", DT::BF16, {d.hidden}));
    }
    out.push_back(tpc(key + "mla_q_norm", "weight", pfx + "attn.q_norm.weight", DT::BF16, {d.q_lora}));
    out.push_back(tpc(key + "mla_kv_norm", "weight", pfx + "attn.kv_norm.weight", DT::BF16, {d.kv_lora}));
    const std::string attn = sink_attention_op(lp);
    if (!attn.empty()) out.push_back(tpc(key + attn, "attn_sink", pfx + "attn.attn_sink", DT::F32, {d.heads}));
    out.push_back(tpc(key + "moe_route", "bias", pfx + "ffn.gate.bias", DT::F32, {d.experts}));
    out.push_back(tpc(key + "moe_route", "bias_vl", pfx + "ffn.gate.bias_vl", DT::F32, {d.experts}));
    if (has_op(lp, "engram_gate")) {
        out.push_back(tpc(key + "engram_gate", "qk_w", engram_qk_name(lp.logical_layer_id), DT::F32, {d.hc, d.hidden}));
    }
    if (has_op(lp, "csa_norm")) {
        out.push_back(tpc(key + "csa_norm", "weight", pfx + "attn.compressor.norm.weight", DT::BF16, {d.kv_lora}));
    }
    if (has_op(lp, "idx_k_norm")) { // the index keys' k_norm (a kv source that owns its keys), replicated
        out.push_back(tpc(key + "idx_k_norm", "weight", pfx + "attn.indexer.k_norm.weight", DT::BF16,
                          {d.index_hd}));
    }
}

float bf16_float(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16u;
    float          f    = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// One stored BF16 [hc, hidden] engram vector read back from the card, after its dtype and shape are checked.
bool read_engram_vector(weights::DmaOps& ops, const ge::BnzwWeightMap& map, const std::string& name, const Dims& d,
                        std::vector<uint16_t>& out, std::string* err) {
    const ge::BnzwTensorView* v = map.find(name);
    const std::vector<int64_t> want{d.hc, d.hidden};
    if (v == nullptr || !v->valid() || v->dtype != DT::BF16 || v->shape != want) {
        if (err != nullptr) *err = name + " is missing or not BF16 [hc, hidden] in the uploaded weights";
        return false;
    }
    out.resize(static_cast<size_t>(d.hc * d.hidden));
    return ops.read_back(v->addr, reinterpret_cast<uint8_t*>(out.data()), out.size() * sizeof(uint16_t), err);
}

// `values` uploaded into a new device buffer at `va` through staging slot 0.
bool upload_f32(weights::DmaOps& ops, const std::vector<float>& values, uint64_t& va, std::string* err) {
    const uint64_t bytes  = values.size() * sizeof(float);
    uint64_t       ticket = 0u;
    if (bytes > ops.chunk_bytes || !ops.alloc(bytes, va, err)) {
        if (err != nullptr && err->empty()) *err = "the engram qk_w buffer does not fit a staging chunk";
        return false;
    }
    std::memcpy(ops.staging(0u), values.data(), bytes);
    return ops.submit_h2d(0u, va, bytes, ticket, err) && ops.wait(ticket, err);
}

// Layer L's qk_w = q_weight * k_weight in FP32 (model.py Engram.forward; a BF16 product is exact in FP32).
bool derive_qk(weights::DmaOps& ops, ge::BnzwWeightMap& map, uint32_t layer, const Dims& d, uint64_t& va,
               std::string* err) {
    const std::string     pfx = "layers." + std::to_string(layer) + ".engram.";
    std::vector<uint16_t> q, k;
    if (!read_engram_vector(ops, map, pfx + "q_weight", d, q, err) ||
        !read_engram_vector(ops, map, pfx + "k_weight", d, k, err)) {
        return false;
    }
    std::vector<float> qk(q.size());
    for (size_t i = 0; i < qk.size(); ++i) qk[i] = bf16_float(q[i]) * bf16_float(k[i]);
    if (!upload_f32(ops, qk, va, err)) return false;
    map.by_name[engram_qk_name(layer)] =
        ge::BnzwTensorView{va, qk.size() * sizeof(float), DT::F32, {d.hc, d.hidden}};
    return true;
}

std::string shape_text(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + "]";
}

std::string slot_error(const WeightSlot& s, const ge::BnzwTensorView* v) {
    if (v == nullptr || !v->valid()) return "no uploaded tensor " + s.tensor;
    if (v->dtype != s.dtype) {
        return s.tensor + " has dtype " + std::to_string(static_cast<int>(v->dtype)) + ", the slot reads " +
               std::to_string(static_cast<int>(s.dtype));
    }
    if (v->shape != s.shape) {
        return s.tensor + " is " + shape_text(v->shape) + ", the slot reads " + shape_text(s.shape);
    }
    return {};
}

std::unordered_map<std::string, uint64_t>& addrs_for(WeightAddrs& a, SlotUse use) {
    if (use == SlotUse::GemmB) return a.op_weight_vas;
    return use == SlotUse::Param ? a.params : a.sources;
}

}  // namespace

std::string engram_qk_name(uint32_t layer) { return "layers." + std::to_string(layer) + ".engram.qk_w"; }

MoeRankShard moe_rank_shard(const ge::ModelGraphSpec& spec, uint32_t world, uint32_t rank) {
    const bool tp_sharded = spec.sharding.ep_mode == kTpShardedExperts && world > 1u;
    return MoeRankShard::make(tp_sharded, std::max<uint32_t>(1u, world), rank, spec.ffn.moe.n_routed_experts,
                              spec.ffn.moe.moe_intermediate_size);
}

MoeRankShard moe_rank_shard(const ge::LayerGraph& graph) {
    return moe_rank_shard(graph.spec(), graph.world_size(), graph.options().rank);
}

MoeModelDims moe_model_dims(const ge::ModelGraphSpec& spec, uint32_t world) {
    return MoeModelDims{std::max<uint32_t>(1u, world), spec.ffn.moe.n_routed_experts,
                        spec.ffn.moe.moe_intermediate_size, spec.hidden_size};
}

bool derive_engram_qk(const ge::LayerGraph& graph, weights::DmaOps& ops, ge::BnzwWeightMap& map,
                      std::vector<uint64_t>& made, std::string* err) {
    const Dims d = dims_of(graph);
    for (const ge::LayerPlan& lp : graph.layers()) {
        if (!has_op(lp, "engram_gate")) continue;
        uint64_t   va = 0u;
        const bool ok = derive_qk(ops, map, lp.logical_layer_id, d, va, err);
        if (va != 0u) made.push_back(va);  // the caller owns an allocation even when its upload failed
        if (!ok) return false;
    }
    return true;
}

std::vector<GemmSource> gemm_sources(const ge::LayerGraph& graph) {
    const Dims              d = dims_of(graph);
    std::vector<GemmSource> out;
    for (const ge::LayerPlan& lp : graph.layers()) add_layer_sources(lp, d, out);
    return out;
}

std::vector<WeightSlot> weight_slots(const ge::LayerGraph& graph) {
    const Dims              d = dims_of(graph);
    std::vector<WeightSlot> out;
    for (const ge::LayerPlan& lp : graph.layers()) {
        add_layer_gemms(lp, out);
        add_layer_params(lp, d, out);
    }
    for (const GemmSource& g : gemm_sources(graph)) add_source_slots(g, out);
    out.push_back(tpc("embedding_lookup", "emb_table", "embed.weight", DT::BF16, {d.vocab, d.hidden}));
    out.push_back(tpc("final_norm", "weight", "norm.weight", DT::BF16, {d.hidden}));
    out.push_back(WeightSlot{"lm_head_sram_shortlist", "head.weight", DT::BF16, {d.vocab / d.world, d.hidden},
                             SlotUse::GemmB});
    return out;
}

bool bind_slots(const std::vector<WeightSlot>& slots, const ge::BnzwWeightMap& weights, WeightAddrs& out,
                std::string* err) {
    out = WeightAddrs{};
    for (const WeightSlot& s : slots) {
        const ge::BnzwTensorView* v   = weights.find(s.tensor);
        const std::string         why = slot_error(s, v);
        if (!why.empty()) {
            if (err != nullptr) *err = "dsv41 weights: slot " + s.key + ": " + why + " (B4's pack, dsv41_upload)";
            out = WeightAddrs{};
            return false;
        }
        addrs_for(out, s.use)[s.key] = v->addr;
    }
    return true;
}

act::WeightVa weight_va(const WeightAddrs& addrs) {
    return [params = addrs.params](const OpDispatchRecord& rec, const std::string& param) -> uint64_t {
        const std::string op = rec.op_name.substr(0, rec.op_name.find('/'));
        const std::string at = rec.layer_idx >= 0 ? "L" + std::to_string(rec.layer_idx) + "." + op : op;
        const auto        it = params.find(at + "|" + param);
        return it == params.end() ? 0u : it->second;
    };
}

bool parse_nextn_enabled(const char* raw) {
    if (raw == nullptr) return false;
    std::string s(raw);
    size_t      begin = 0u;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin]))) ++begin;
    size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1u]))) --end;
    s = s.substr(begin, end - begin);
    if (s.empty()) return false;
    std::string lower = s;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower == "auto") return true;
    if (!std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    char*                    tail = nullptr;
    errno                         = 0;
    const unsigned long long val  = std::strtoull(s.c_str(), &tail, 10);
    return errno != ERANGE && tail != s.c_str() && *tail == '\0' && val > 0ull;
}

bool mtp_upload_enabled() { return parse_nextn_enabled(std::getenv("BANZ_DSV41_NEXTN")); }

std::vector<std::string> mtp_layer_prefixes(uint32_t nextn_layers) {
    std::vector<std::string> out;
    out.reserve(nextn_layers);
    for (uint32_t s = 0u; s < nextn_layers; ++s) out.push_back("mtp." + std::to_string(s) + ".");
    return out;
}

std::vector<std::string> mtp_shared_prefixes(uint32_t nextn_layers) {
    std::vector<std::string> out;
    out.reserve(nextn_layers);
    for (uint32_t s = 0u; s < nextn_layers; ++s) {
        out.push_back("mtp." + std::to_string(s) + ".ffn.shared_experts.");
    }
    return out;
}

size_t count_mtp_tensors(const ge::BnzwWeightMap& weights) {
    size_t count = 0u;
    for (const auto& [name, view] : weights.by_name) {
        (void)view;
        if (name.rfind("mtp.", 0u) == 0u) ++count;
    }
    return count;
}

}  // namespace banz::dsv41
