// SPDX-License-Identifier: Apache-2.0
// The External views of one DeepSeek V4.1 1214 step (dsv41_views.hpp).
#include "banz/dsv41_views.hpp"

#include "banz/dsv41_kv_quant.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <variant>

namespace banz::dsv41 {
namespace {

constexpr const char* kRopeTail = "rope_tail_bf16";
constexpr const char* kSinkAttn = "mla_dsa_attn_decode_sink_bf16";

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

std::string record_tag(const OpDispatchRecord& rec) {
    return "L" + std::to_string(rec.layer_idx) + " " + rec.op_name + "|" + rec.tpc_kernel_name;
}

// The rope key a node's rope_tail launch reads: its own (kv rope, inverse o rope) or its attention node's (q rope).
const ge::RopeTableKey* node_rope_key(const ge::LayerOpNode& node) {
    if (const auto* rp = std::get_if<ge::OpRopePayload>(&node.payload)) return &rp->table;
    if (const auto* ap = std::get_if<ge::OpAttentionPayload>(&node.payload)) return ap->has_rope ? &ap->rope_table : nullptr;
    return nullptr;
}

const ge::OpAttentionPayload* sink_attention(const ge::LayerOpNode& node) {
    const auto* ap = std::get_if<ge::OpAttentionPayload>(&node.payload);
    return ap != nullptr && ap->has_attn_sink ? ap : nullptr;
}

std::string key_text(const ge::RopeTableKey& k) {
    return "theta " + std::to_string(k.theta) + ", rotary_dim " + std::to_string(k.rotary_dim) + ", yarn factor " +
           std::to_string(k.yarn.factor);
}

bool provide_table(const StepViews& v, const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                   binders::TensorTable& table, std::string* err) {
    const ge::RopeTableKey* key = node_rope_key(node);
    if (key == nullptr) return fail(err, "dsv41 views: " + record_tag(rec) + " has no rope key on its node");
    for (const RopeTableVa& r : v.rope) {
        if (!same_rope_key(r.key, *key)) continue;
        table.view("table", binders::tensor_2d(r.va, ge::kTpcDtFp32, r.width, r.positions));
        return true;
    }
    return fail(err, "dsv41 views: no rope table for " + record_tag(rec) + " (" + key_text(*key) + ")");
}

// A compressed layer under P8's read split (DenseKvVa::read_split).
bool split_layer(const DenseKvVa& kv) noexcept {
    return kv.read_split && kv.list_width > 0u;
}

// The layer's window ring: BF16 {kv_row, ring, 1 kv head, chat slots} at cache_va, position p at row p % ring, slot s
// a slot's pool rows past slot 0 (one slot: the dense view).
binders::TensorArg ring_view(const DenseKvVa& kv) {
    if (kv.slots <= 1u) return binders::tensor_4d(kv.cache_va, ge::kTpcDtBf16, kv.kv_row, kv.ring, 1u, 1u);
    const uint32_t slot_elems = kv.pool_rows / kv.slots * kv.kv_row;
    return binders::tensor_4d_strided(kv.cache_va, ge::kTpcDtBf16, kv.kv_row, kv.ring, 1u, kv.slots, kv.kv_row,
                                      kv.kv_row * kv.ring, slot_elems);
}

// One kv source's blocks over the FP4 pages: U8 {256, lines, 1, pages}, `page_bytes` from one page to the next.
binders::TensorArg page_view(uint64_t va, uint32_t lines, uint32_t pages, uint32_t page_bytes) {
    return binders::tensor_4d_strided(va, ge::kTpcDtUint8, kKvqLine, lines, 1u, pages, kKvqLine, kKvqLine * lines,
                                      page_bytes);
}

// The compressed rows layer `kv` reads or writes, `rows` rows a block: its FP4 pages, or the whole BF16 pool.
binders::TensorArg latent_view(const DenseKvVa& kv, uint32_t rows) {
    if (kv.comp_va != 0u) return page_view(kv.comp_va, kvq_latent_lines(rows), kv.comp_pages, kv.page_bytes);
    return binders::tensor_4d(kv.pool_va, ge::kTpcDtBf16, kv.kv_row, rows, 1u, kv.pool_rows / rows);
}

bool provide_kv(const StepViews& v, const OpDispatchRecord& rec, uint32_t rows, binders::TensorTable& table,
                std::string* err) {
    for (const DenseKvVa& kv : v.kv) {
        if (kv.layer != rec.layer_idx) continue;
        const uint32_t block = read_block_rows(kv);
        if (kv.read_blocks == 0u || kv.table_rows < rows || kv.pool_rows == 0u || kv.pool_rows % block != 0u) {
            return fail(err, "dsv41 views: layer " + std::to_string(kv.layer) + "'s KV read needs read tables of " +
                                 std::to_string(rows) + " rows and a pool of " + std::to_string(block) +
                                 " row blocks (" + std::to_string(kv.table_rows) + " table rows, " +
                                 std::to_string(kv.pool_rows) + " pool rows)");
        }
        const binders::TensorArg cache = latent_view(kv, block);
        table.view("k_cache", cache).view("v_cache", cache).i32("flags", 1 << 18);
        table.view("block_tables", binders::tensor_2d(kv.block_va, ge::kTpcDtInt32, kv.read_blocks, rows));
        table.va("seq_meta", kv.meta_va).va("mask_or_indices", kv.mask_va);
        if (split_layer(kv)) table.view("win_cache", ring_view(kv));
        return true;
    }
    return fail(err, "dsv41 views: no dense KV for " + record_tag(rec));
}

bool provide_tails(const StepViews& v, const OpDispatchRecord& rec, binders::TensorTable& table, std::string* err) {
    for (const CompressorTailsVa& c : v.tails) {
        if (c.layer != rec.layer_idx) continue;
        table.view("kv_state", binders::tensor_4d(c.kv_state_va, ge::kTpcDtFp32, c.width, c.ring, 1u, c.slots));
        table.view("score_state", binders::tensor_4d(c.score_state_va, ge::kTpcDtFp32, c.width, c.ring, 1u, c.slots));
        return true;
    }
    return fail(err, "dsv41 views: no compressor tails for " + record_tag(rec));
}

template <typename Fn>
void each_node(const ge::LayerGraph& graph, Fn&& fn) {
    for (const ge::LayerPlan& layer : graph.layers()) {
        for (const ge::LayerOpNode& node : layer.ops) fn(node);
    }
}

// A KV write record's views on its layer's dense KV (kv_write_views).
bool provide_kv_write(const StepViews& v, const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                      binders::TensorTable& table, std::string* err) {
    const auto* kp = std::get_if<ge::OpKvWritePayload>(&node.payload);
    if (kp == nullptr) return fail(err, "dsv41 views: " + record_tag(rec) + " is not on a KV write node");
    for (const DenseKvVa& kv : v.kv) {
        if (kv.layer == rec.layer_idx) return kv_write_views(kv, *kp, std::max(1u, rec.rows), table, err);
    }
    return fail(err, "dsv41 views: no dense KV for " + record_tag(rec));
}

const IndexerVa* indexer_of(const StepViews& v, int32_t layer) {
    for (const IndexerVa& x : v.indexer) {
        if (x.layer == layer) return &x;
    }
    return nullptr;
}

// The index key pool and block tables of `x` under `pool` and `tables` (idx_k_write: dst and block_tables; K1: keys and
// block_tables), refused when the tables hold fewer rows than the launch.
bool key_views(const IndexerVa& x, uint32_t rows, const char* pool, binders::TensorTable& table, std::string* err) {
    const uint32_t per_block = x.ratio > 0u ? ge::kDsv41KvBlockTokens / x.ratio : 0u;
    if (per_block == 0u || x.blocks == 0u || x.keys_va == 0u || x.table_va == 0u || x.table_rows < rows) {
        return fail(err, "dsv41 views: layer " + std::to_string(x.layer) + "'s index keys need a pool and block " +
                             "tables of " + std::to_string(rows) + " rows (" + std::to_string(x.blocks) + " blocks, " +
                             std::to_string(x.table_rows) + " table rows)");
    }
    const uint32_t slice       = x.slice_blocks > 0u ? x.slice_blocks : x.blocks;
    const uint32_t pool_blocks = slice * std::max(1u, x.slots);  // every chat slot's blocks, slot-major
    table.view(pool, x.pages > 0u ? page_view(x.keys_va, kvq_key_lines(per_block), x.pages, x.page_bytes)
                                  : binders::tensor_4d(x.keys_va, ge::kTpcDtBf16, x.head_dim, per_block, 1u, pool_blocks));
    table.view("block_tables", binders::tensor_2d(x.table_va, ge::kTpcDtInt32, x.blocks, rows));
    return true;
}

// An indexer record's views on its layer's IndexerVa: the index key write's dst, K1's keys and candidate blocks, K3's
// list (the layer's own, or the candidate blocks under idx_cand_emit) and candidate blocks.
bool provide_indexer(const StepViews& v, const OpDispatchRecord& rec, uint32_t rows, binders::TensorTable& table,
                     std::string* err) {
    const IndexerVa* x = indexer_of(v, rec.layer_idx);
    if (x == nullptr) return fail(err, "dsv41 views: no indexer views for " + record_tag(rec));
    if (rec.tpc_kernel_name == ge::kDsv41KvWriteKernel) return key_views(*x, rows, "dst", table, err);
    if (x->cand_va == 0u || x->cand == 0u || (x->list_va == 0u && rec.tpc_kernel_name == ge::kDsv41IdxEmitKernel)) {
        return fail(err, "dsv41 views: layer " + std::to_string(x->layer) + "'s indexer has no list or candidates");
    }
    const binders::TensorArg cand = binders::tensor_2d(x->cand_va, ge::kTpcDtInt32, x->cand, rows);
    table.view("cand", cand);
    if (rec.tpc_kernel_name == ge::kDsv41IdxScoreKernel) return key_views(*x, rows, "keys", table, err);
    const bool candidates = rec.op_name == "idx_cand_emit";
    table.view("list", candidates ? cand : binders::tensor_2d(x->list_va, ge::kTpcDtInt32, x->list_width, rows));
    return true;
}

// Each sink layer's compressed write ratio from the layer's mode 1 KV write (kv source layers only).
void set_write_ratios(const ge::LayerGraph& graph, std::vector<DenseKvVa>& layers) {
    each_node(graph, [&layers](const ge::LayerOpNode& node) {
        const auto* kp = std::get_if<ge::OpKvWritePayload>(&node.payload);
        if (kp == nullptr || kp->mode != 1u) return;
        for (DenseKvVa& kv : layers) {
            if (kv.layer == node.layer_id) kv.ratio = kp->ratio;
        }
    });
}

// Each compressed layer's kv source (the last kv source layer at or before it) and read ratio (its compress ratio); a
// window layer (compress ratio 0) keeps neither.
void set_kv_sources(const ge::ModelGraphSpec& spec, std::vector<DenseKvVa>& layers) {
    for (DenseKvVa& kv : layers) {
        if (kv.list_width == 0u || kv.layer < 0) continue;
        kv.read_ratio = spec.compress_ratio(static_cast<uint32_t>(kv.layer));
        if (kv.read_ratio == 0u) continue;
        for (int32_t s = kv.layer; s >= 0 && kv.kv_source < 0; --s) {
            if (spec.is_kv_source_layer(static_cast<uint32_t>(s))) kv.kv_source = s;
        }
    }
}

// One pool region: a layer's ring or a kv source's compressed rows.
struct PoolRegion {
    size_t   layer = 0u;
    bool     ring  = true;
    uint32_t rows  = 0u;
};

std::vector<PoolRegion> pool_regions(const std::vector<DenseKvVa>& layers, uint32_t groups, KvRoom room) {
    std::vector<PoolRegion> out;
    for (size_t i = 0; i < layers.size(); ++i) {
        out.push_back({i, true, ge::kDsv41KvBlockTokens});
        const uint32_t ratio = layers[i].ratio;
        if (ratio == 0u) continue;
        const uint32_t rows = room == KvRoom::Tokens ? (groups + ratio - 1u) / ratio : groups;
        out.push_back({i, false, compressed_blocks(rows, ratio) * (ge::kDsv41KvBlockTokens / ratio)});
    }
    return out;
}

// The `block` row blocks of `rows` pool rows from row `first`, reversed when `permuted`.
std::vector<int32_t> region_blocks(uint32_t first, uint32_t rows, uint32_t block, bool permuted) {
    std::vector<int32_t> b(rows / block);
    for (size_t j = 0; j < b.size(); ++j) b[j] = static_cast<int32_t>(first / block + j);
    if (permuted) std::reverse(b.begin(), b.end());
    return b;
}

// Layer i's read table: its ring's blocks in order (none on a compressed layer under the read split, which reads the
// ring as win_cache; a window layer keeps them, unread there), then a compressed layer's kv source's compressed blocks
// (`comp` rows from pool row `at`, the source's write order). False when the source is missing or reads another ratio.
// One launch row's table over shared pages: entry j is page j's block, from the blocks `slice` of slot slice 0 and
// slices `stride` blocks apart; -1 past the slot's pages.
std::vector<int32_t> paged_table(const std::vector<int32_t>& slice, uint32_t stride, const SlotPages& paged) {
    std::vector<int32_t> out(paged.width, -1);
    const int32_t        n    = static_cast<int32_t>(slice.size());
    const size_t         used = n > 0 ? std::min<size_t>(paged.width, paged.pages.size()) : 0u;
    for (size_t j = 0; j < used; ++j) {
        const int32_t p = paged.pages[j];
        if (p >= 0) out[j] = slice[static_cast<size_t>(p % n)] + p / n * static_cast<int32_t>(stride);
    }
    return out;
}

// The tables of sink layer i (views.kv[i], pool index i) for `slot`: its read table, and a kv source's write table.
bool layer_slot_tables(const DenseKvVa& kv, const KvPoolLayout& pool, size_t i, uint32_t slot, const SlotPages* paged,
                       std::vector<TableWrite>& out, std::string* err) {
    const uint32_t read = read_block_rows(kv), write = kv.ratio > 0u ? ge::kDsv41KvBlockTokens / kv.ratio : 1u;
    if (slot >= std::max(1u, kv.slots) || i >= pool.read.size() || pool.rows % read != 0u || pool.rows % write != 0u) {
        return fail(err, "dsv41 views: layer " + std::to_string(kv.layer) + " has no slot " + std::to_string(slot) +
                             " of " + std::to_string(kv.slots) + " on a pool of " + std::to_string(pool.rows) +
                             " rows a slot");
    }
    const bool shared = paged != nullptr && reads_compressed(kv);
    if (shared && !split_layer(kv)) {
        return fail(err, "dsv41 views: layer " + std::to_string(kv.layer) + " reads shared pages only under the read split");
    }
    // Blocks from one slot's slice to the next: its share of the pool, or of the FP4 pages, whose tables name pages.
    const bool     fp4     = kv.comp_va != 0u;
    const uint32_t read_n  = fp4 ? static_cast<uint32_t>(pool.read[i].size()) : pool.rows / read;
    const uint32_t write_n = fp4 ? static_cast<uint32_t>(pool.write[i].size()) : pool.rows / write;
    out.push_back({kv.block_va, shared ? paged_table(pool.read[i], read_n, *paged)
                                       : slot_table(pool.read[i], slot, read_n, 1u)});
    if (kv.table_va != 0u && !pool.write[i].empty()) {
        out.push_back({kv.table_va, shared ? paged_table(pool.write[i], write_n, *paged)
                                           : slot_table(pool.write[i], slot, write_n, 1u)});
    }
    return true;
}

// The identity table of an owned index key pool `x` (its kv source's own) for `slot`.
bool key_slot_table(const IndexerVa& x, uint32_t slot, const SlotPages* paged, std::vector<TableWrite>& out,
                    std::string* err) {
    const uint32_t per_block = x.ratio > 0u ? ge::kDsv41KvBlockTokens / x.ratio : 0u;
    if (per_block == 0u || slot >= std::max(1u, x.slots)) {
        return fail(err, "dsv41 views: layer " + std::to_string(x.layer) + "'s index keys have no slot " +
                             std::to_string(slot) + " of " + std::to_string(x.slots));
    }
    const uint32_t       slice = x.slice_blocks > 0u ? x.slice_blocks : x.blocks;
    std::vector<int32_t> identity(slice);
    for (uint32_t b = 0; b < slice; ++b) identity[b] = static_cast<int32_t>(b);
    out.push_back({x.table_va, paged != nullptr ? paged_table(identity, slice, *paged)
                                                : slot_table(identity, slot, slice * per_block, per_block)});
    return true;
}

bool read_table(const std::vector<DenseKvVa>& layers, size_t i, const std::vector<uint32_t>& at,
                const std::vector<uint32_t>& comp, bool permuted, KvPoolLayout& out) {
    const DenseKvVa& kv    = layers[i];
    const uint32_t   block = read_block_rows(kv);
    if (!split_layer(kv) || !reads_compressed(kv)) {
        out.read[i] = region_blocks(out.ring_row[i], ge::kDsv41KvBlockTokens, block, false);
    }
    if (!reads_compressed(kv)) return true;
    for (size_t s = 0; s < layers.size(); ++s) {
        if (layers[s].layer != kv.kv_source || layers[s].ratio != kv.read_ratio) continue;
        const std::vector<int32_t> src = region_blocks(at[s], comp[s], block, permuted);
        out.read[i].insert(out.read[i].end(), src.begin(), src.end());
        return true;
    }
    return false;
}

} // namespace

bool same_rope_key(const ge::RopeTableKey& a, const ge::RopeTableKey& b) noexcept {
    return a.theta == b.theta && a.rotary_dim == b.rotary_dim && a.yarn.factor == b.yarn.factor &&
           a.yarn.original_seq_len == b.yarn.original_seq_len && a.yarn.beta_fast == b.yarn.beta_fast &&
           a.yarn.beta_slow == b.yarn.beta_slow;
}

std::vector<ge::RopeTableKey> rope_keys(const ge::LayerGraph& graph) {
    std::vector<ge::RopeTableKey> keys;
    each_node(graph, [&keys](const ge::LayerOpNode& node) {
        const ge::RopeTableKey* k = node_rope_key(node);
        if (k == nullptr) return;
        for (const ge::RopeTableKey& seen : keys) {
            if (same_rope_key(seen, *k)) return;
        }
        keys.push_back(*k);
    });
    return keys;
}

std::vector<DenseKvVa> sink_layers(const ge::LayerGraph& graph) {
    std::vector<DenseKvVa> out;
    each_node(graph, [&out](const ge::LayerOpNode& node) {
        if (const ge::OpAttentionPayload* ap = sink_attention(node)) {
            DenseKvVa kv;
            kv.layer      = node.layer_id;
            kv.kv_row     = ap->head_dim;
            kv.list_width = ap->mask_mode == ge::AttentionMaskMode::DSASparse ? ap->sparse_topk : 0u;
            kv.window     = ap->list_window;
            out.push_back(kv);
        }
    });
    set_write_ratios(graph, out);
    set_kv_sources(graph.spec(), out);
    return out;
}

uint32_t read_block_rows(const DenseKvVa& kv) noexcept {
    const bool paged = kv.read_ratio > 0u && ge::kDsv41KvBlockTokens % kv.read_ratio == 0u;
    return paged ? ge::kDsv41KvBlockTokens / kv.read_ratio : ge::kDsv41KvBlockTokens;
}

bool reads_compressed(const DenseKvVa& kv) noexcept {
    return kv.read_ratio > 0u;
}

bool kv_pool_layout(const std::vector<DenseKvVa>& layers, uint32_t groups, bool permuted, KvPoolLayout& out,
                    std::string* err, KvRoom room) {
    out = KvPoolLayout{};
    out.ring_row.assign(layers.size(), 0u);
    out.read.assign(layers.size(), {});
    out.write.assign(layers.size(), {});
    std::vector<uint32_t>   at(layers.size(), 0u), comp(layers.size(), 0u);
    std::vector<PoolRegion> regions = pool_regions(layers, groups, room);
    if (permuted) std::reverse(regions.begin(), regions.end());
    for (const PoolRegion& g : regions) {
        (g.ring ? out.ring_row[g.layer] : at[g.layer]) = out.rows;
        if (!g.ring) comp[g.layer] = g.rows;
        out.rows += (g.rows + ge::kDsv41KvBlockTokens - 1u) / ge::kDsv41KvBlockTokens * ge::kDsv41KvBlockTokens;
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        const DenseKvVa& kv = layers[i];
        if (kv.ratio > 0u && compressed_blocks(1u, kv.ratio) != 1u) {
            return fail(err, "dsv41 views: layer " + std::to_string(kv.layer) + "'s compress ratio " +
                                 std::to_string(kv.ratio) + " is off B12's token blocks");
        }
        if (kv.ratio > 0u) out.write[i] = region_blocks(at[i], comp[i], ge::kDsv41KvBlockTokens / kv.ratio, permuted);
        if (!read_table(layers, i, at, comp, permuted, out)) {
            return fail(err, "dsv41 views: layer " + std::to_string(kv.layer) + " reads layer " +
                                 std::to_string(kv.kv_source) + "'s compressed rows at ratio " +
                                 std::to_string(kv.read_ratio) + ", which the step's layers lack");
        }
    }
    return true;
}

std::vector<int32_t> repeat_rows(const std::vector<int32_t>& table, uint32_t rows) {
    std::vector<int32_t> out;
    for (uint32_t r = 0; r < rows; ++r) out.insert(out.end(), table.begin(), table.end());
    return out;
}

bool kv_page_layout(const std::vector<DenseKvVa>& layers, KvPageLayout& out, std::string* err) {
    out = KvPageLayout{};
    for (const DenseKvVa& kv : layers) {
        if (kv.ratio == 0u) continue;
        const uint32_t rows = ge::kDsv41KvBlockTokens / kv.ratio;
        if (kv.kv_row != 512u || kvq_latent_rows(kvq_latent_lines(rows)) != rows) {
            return fail(err, "dsv41 views: FP4 pages take rows of 512 at ratio 1 or 2, layer " +
                                 std::to_string(kv.layer) + " writes " + std::to_string(kv.kv_row) + " at ratio " +
                                 std::to_string(kv.ratio));
        }
        const uint32_t key = out.bytes + kvq_latent_lines(rows) * kKvqLine;
        out.sources.push_back({kv.layer, out.bytes, key});
        out.bytes = key + kvq_key_lines(rows) * kKvqLine;
    }
    return !out.sources.empty() || fail(err, "dsv41 views: FP4 pages need a kv source layer");
}

void page_tables(const std::vector<DenseKvVa>& layers, uint32_t pages, KvPoolLayout& pool) {
    std::vector<int32_t> in_order(pages);
    std::iota(in_order.begin(), in_order.end(), 0);
    for (size_t i = 0; i < layers.size(); ++i) {
        if (reads_compressed(layers[i])) pool.read[i] = in_order;
        if (layers[i].ratio > 0u) pool.write[i] = in_order;
    }
}

bool kv_write_views(const DenseKvVa& kv, const ge::OpKvWritePayload& kp, uint32_t rows, binders::TensorTable& table,
                    std::string* err) {
    const std::string tag = "dsv41 views: layer " + std::to_string(kv.layer) + "'s KV write";
    if (kv.ring == 0u) return fail(err, tag + " has no window ring rows");
    if (kp.mode == 0u) {
        table.view("dst", ring_view(kv));
        return true;
    }
    const bool     ratio_ok  = compressed_blocks(1u, kp.ratio) == 1u; // 1, 2, 4 or 8: whole rows a token block
    const uint32_t per_block = ratio_ok ? ge::kDsv41KvBlockTokens / kp.ratio : 1u;
    if (!ratio_ok || kp.ratio != kv.ratio || kv.write_blocks == 0u || kv.table_va == 0u || kv.table_rows < rows ||
        kv.pool_rows == 0u || kv.pool_rows % per_block != 0u) {
        return fail(err, tag + " at ratio " + std::to_string(kp.ratio) + " needs the layer's ratio (" +
                             std::to_string(kv.ratio) + "), write tables of " + std::to_string(rows) +
                             " rows and a pool of whole blocks (" + std::to_string(kv.write_blocks) + " entries, " +
                             std::to_string(kv.table_rows) + " table rows, " + std::to_string(kv.pool_rows) +
                             " pool rows)");
    }
    table.view("dst", latent_view(kv, per_block));
    table.view("block_tables", binders::tensor_2d(kv.table_va, ge::kTpcDtInt32, kv.write_blocks, rows));
    return true;
}

uint32_t compressed_blocks(uint32_t rows, uint32_t ratio) {
    if (ratio == 0u || ratio > 8u || ge::kDsv41KvBlockTokens % ratio != 0u) return 0u;
    const uint32_t per_block = ge::kDsv41KvBlockTokens / ratio;
    return (rows + per_block - 1u) / per_block;
}

std::vector<CompressorTailsVa> compressor_layers(const ge::LayerGraph& graph) {
    std::vector<CompressorTailsVa> out;
    each_node(graph, [&out](const ge::LayerOpNode& node) {
        if (const auto* cp = std::get_if<ge::OpCompressorPayload>(&node.payload)) {
            CompressorTailsVa t;
            t.layer = node.layer_id;
            t.width = cp->width;
            t.ratio = cp->ratio;
            out.push_back(t);
        }
    });
    return out;
}

binders::TensorProvider external_views(const StepViews& views) {
    const StepViews* v = &views;
    return [v](const OpDispatchRecord& rec, const ge::LayerOpNode& node, binders::OpBindInput& in,
               binders::TensorTable& table, std::string* err) {
        if (rec.tpc_kernel_name == kRopeTail) return provide_table(*v, rec, node, table, err);
        if (rec.tpc_kernel_name == kSinkAttn) return provide_kv(*v, rec, std::max(1u, in.seqs), table, err);
        if (rec.tpc_kernel_name == ge::kDsv41CsaPoolKernel) return provide_tails(*v, rec, table, err);
        const std::string& k = rec.tpc_kernel_name;
        if (rec.op_name == "idx_k_write" || k == ge::kDsv41IdxScoreKernel || k == ge::kDsv41IdxEmitKernel) {
            return provide_indexer(*v, rec, std::max(1u, in.seqs), table, err);
        }
        if (rec.tpc_kernel_name == ge::kDsv41KvWriteKernel) return provide_kv_write(*v, rec, node, table, err);
        return true;
    };
}

std::vector<IndexerVa> indexer_layers(const ge::LayerGraph& graph) {
    std::vector<IndexerVa> out;
    each_node(graph, [&out, &graph](const ge::LayerOpNode& node) {
        const auto* ip = std::get_if<ge::OpIndexerPayload>(&node.payload);
        if (ip == nullptr || node.name != "idx_score" || node.layer_id < 0) return;
        IndexerVa x;
        x.layer      = node.layer_id;
        x.key_source = graph.spec().kv_source_of(static_cast<uint32_t>(node.layer_id));
        x.head_dim   = ip->head_dim;
        x.ratio      = ip->ratio;
        x.cand       = ip->cand;
        out.push_back(x);
    });
    return out;
}

binders::TensorArg window_ring_view(const DenseKvVa& kv) {
    return ring_view(kv);
}

void page_slots(StepViews& views, uint32_t slots) {
    const uint32_t n = std::max(1u, slots);
    for (DenseKvVa& kv : views.kv) {
        kv.pool_rows = kv.pool_rows / std::max(1u, kv.slots) * n;
        kv.slots     = n;
    }
    for (IndexerVa& x : views.indexer) x.slots = n;
    for (CompressorTailsVa& t : views.tails) t.slots = n;
}

std::vector<int32_t> slot_table(const std::vector<int32_t>& table, uint32_t slot, uint32_t slot_rows,
                                uint32_t block_rows) {
    const int32_t        shift = static_cast<int32_t>(block_rows > 0u ? slot * (slot_rows / block_rows) : 0u);
    std::vector<int32_t> out(table);
    for (int32_t& e : out) e = e < 0 ? e : e + shift;
    return out;
}

bool slot_tables(const StepViews& views, const KvPoolLayout& pool, uint32_t slot, std::vector<TableWrite>& out,
                 std::string* err, const SlotPages* paged) {
    out.clear();
    std::unordered_set<uint64_t> seen_va;
    for (size_t i = 0; i < views.kv.size(); ++i) {
        const size_t before = out.size();
        if (!layer_slot_tables(views.kv[i], pool, i, slot, paged, out, err)) return false;
        size_t w = before;
        for (size_t k = before; k < out.size(); ++k) {
            if (out[k].va == 0u || seen_va.insert(out[k].va).second) {
                if (w != k) out[w] = std::move(out[k]);
                ++w;
            }
        }
        out.resize(w);
    }
    for (const IndexerVa& x : views.indexer) {
        const size_t before = out.size();
        if (x.key_source == x.layer && !key_slot_table(x, slot, paged, out, err)) return false;
        size_t w = before;
        for (size_t k = before; k < out.size(); ++k) {
            if (out[k].va == 0u || seen_va.insert(out[k].va).second) {
                if (w != k) out[w] = std::move(out[k]);
                ++w;
            }
        }
        out.resize(w);
    }
    return true;
}

bool batch_slot_tables(const StepViews& views, const KvPoolLayout& pool, const std::vector<int32_t>& row_slots,
                       std::vector<TableWrite>& out, std::string* err) {
    if (row_slots.empty()) {
        out.clear();
        return fail(err, "dsv41 views: a batched launch needs at least one row");
    }
    const size_t rows = row_slots.size();
    std::unordered_map<uint32_t, std::vector<TableWrite>> cache;
    int64_t last_sl = -1;
    const std::vector<TableWrite>* last_one = nullptr;
    auto get_slot = [&](uint32_t sl, const std::vector<TableWrite>*& ptr) -> bool {
        if (static_cast<int64_t>(sl) == last_sl && last_one != nullptr) {
            ptr = last_one;
            return true;
        }
        auto it = cache.find(sl);
        if (it == cache.end()) {
            std::vector<TableWrite> raw;
            if (!slot_tables(views, pool, sl, raw, err)) return false;
            it = cache.emplace(sl, std::move(raw)).first;
        }
        last_sl  = static_cast<int64_t>(sl);
        last_one = &it->second;
        ptr      = last_one;
        return true;
    };

    const std::vector<TableWrite>* first_one = nullptr;
    if (!get_slot(row_slots[0] < 0 ? 0u : static_cast<uint32_t>(row_slots[0]), first_one)) {
        out.clear();
        return false;
    }
    const size_t nt = first_one->size();
    bool reused = (out.size() == nt);
    for (size_t t = 0; reused && t < nt; ++t) {
        if (out[t].va != (*first_one)[t].va || out[t].values.size() != (*first_one)[t].values.size() * rows) {
            reused = false;
        }
    }
    if (!reused) {
        out.clear();
        out.reserve(nt);
        for (const TableWrite& w : *first_one) out.push_back({w.va, std::vector<int32_t>(w.values.size() * rows, -1)});
    }

    // Fill contiguous same-slot runs in table-major order so each 1-row template stays L1-resident.
    for (size_t r = 0; r < rows;) {
        const int32_t cur = row_slots[r];
        if (cur < 0) {
            size_t run_end = r + 1u;
            while (run_end < rows && row_slots[run_end] < 0) ++run_end;
            const std::vector<TableWrite>* pad_one = nullptr;
            if (!get_slot(0u, pad_one)) {
                out.clear();
                return false;
            }
            if (reused) {
                for (size_t t = 0; t < nt; ++t) {
                    const size_t n = (*pad_one)[t].values.size();
                    std::memset(out[t].values.data() + r * n, 0xFF, (run_end - r) * n * sizeof(int32_t));
                }
            }
            r = run_end;
        } else {
            size_t run_end = r + 1u;
            while (run_end < rows && row_slots[run_end] == cur) ++run_end;
            const std::vector<TableWrite>* one = nullptr;
            if (!get_slot(static_cast<uint32_t>(cur), one)) {
                out.clear();
                return false;
            }
            for (size_t t = 0; t < nt; ++t) {
                const auto&  vals = (*one)[t].values;
                const size_t n    = vals.size();
                if (n == 0u) continue;
                int32_t* dst = out[t].values.data() + r * n;
                const size_t row_bytes = n * sizeof(int32_t);
                for (size_t k = r; k < run_end; ++k, dst += n) {
                    std::memcpy(dst, vals.data(), row_bytes);
                }
            }
            r = run_end;
        }
    }
    return true;
}

std::vector<int32_t> window_ring_list(uint32_t window, int32_t position) {
    std::vector<int32_t> list(window, -1);
    if (window == 0u || position < 0) return list;
    const uint32_t oldest = static_cast<uint32_t>(position) % window + 1u;
    for (uint32_t i = 0; i < window; ++i) {
        const auto slot = static_cast<int32_t>((oldest + i) % window);
        list[i]         = slot > position ? -1 : slot;
    }
    return list;
}

std::vector<int32_t> compressed_list(uint32_t window, int32_t position, const std::vector<int32_t>& compressed,
                                     uint32_t width) {
    if (static_cast<size_t>(window) + compressed.size() > width) return {};
    std::vector<int32_t> list = window_ring_list(window, position);
    list.insert(list.end(), compressed.begin(), compressed.end());
    list.resize(width, -1);
    return list;
}

std::vector<int32_t> compressed_seq_meta(uint32_t window, uint32_t rows, int32_t position, uint32_t topk) {
    return {static_cast<int32_t>(window + rows), position, 0, static_cast<int32_t>(window + topk)};
}

bool decode_list(const DenseKvVa& kv, int32_t position, uint32_t rows, const std::vector<int32_t>& topk,
                 std::vector<int32_t>& meta, std::vector<int32_t>& list, std::string* err) {
    const std::string tag = "dsv41 views: layer " + std::to_string(kv.layer) + "'s decode list";
    if (kv.window == 0u || kv.list_width < kv.window) {
        return fail(err, tag + " needs a list window within its width (window " + std::to_string(kv.window) +
                             ", width " + std::to_string(kv.list_width) + ")");
    }
    if (!reads_compressed(kv) && (rows > 0u || !topk.empty())) {
        return fail(err, tag + ": a window layer reads no compressed rows (" + std::to_string(rows) + " given)");
    }
    list = compressed_list(kv.window, position, topk, kv.list_width);
    if (list.empty()) return fail(err, tag + " overflows its " + std::to_string(kv.list_width) + " entries");
    meta = compressed_seq_meta(kv.window, rows, position, static_cast<uint32_t>(topk.size()));
    return true;
}

} // namespace banz::dsv41
