// SPDX-License-Identifier: Apache-2.0
#pragma once

// The External views of one DeepSeek V4.1 1214 step (e2 HANDOFF C3, docs/plans/dsv41-step-driver.md steps 6 and 7):
// the RoPE table rope_tail_bf16 reads for each rope class, and a dense test KV for the sink attention in place of
// B12's paged 4-bit KV. The caller owns the device memory; this module names the layouts, builds the host bytes and
// gives the binders' External TensorProvider. Every count comes from the compiled graph, so any TP world works.
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace banz::dsv41 {

// One rope class's table on the device: FP32 {width, positions}, dim 0 fastest (banz/rope_table.hpp).
struct RopeTableVa {
    ge::RopeTableKey key{};
    uint32_t         width     = 0u;
    uint32_t         positions = 0u;
    uint64_t         va        = 0u;
};

// One sink attention layer's test KV (mla_dsa_attn_decode_bf16.c:272-283; e2 HANDOFF C3e7a): K = V = one BF16 latent
// row of `kv_row` values a position in a paged pool of pool_rows rows at pool_va shared by the step's layers
// (kv_pool_layout). The attention reads the pool in blocks of 128 / read_ratio rows (128 on a window layer) through
// each launch row's read table (block_va, I32 {read_blocks, table_rows}) listing the pool blocks of its logical rows:
// the window ring, then on a compressed layer its kv source's compressed rows, so logical row ring + ci is compressed
// row ci. Every layer (mode 3) reads model.py's [window ring | compressed rows] through an I32 list {list_width, rows}
// of logical rows (-1 skipped) with seq_meta {kv_len, q_pos, 0, the row's list length} (decode_list); a window layer
// (layers 0 and 1, no kv source) lists its ring alone, so any position reads its newest `window` rows.
// The KV writes (banz_dsv41_kv_write_bf16) follow B12's view rules (kv_write_views): the window ring is `ring`
// contiguous rows at cache_va (a chat slot's, row p % ring; the combined read takes the ring first, so ring = the
// window, 128; the read split reads it as win_cache, ring = the window plus a prefill chunk, window_ring_list); a kv
// source layer writes compressed row ci into entry ci / (128 / ratio) of its write table (table_va, I32
// {write_blocks, table_rows}), pool blocks of 128 / ratio rows.
// read_split (P8, the sink kernel's read split; off = the combined layout above): a compressed layer reads its list's
// window entries from its own ring (win_cache = the ring at cache_va, BF16 {kv_row, ring, 1, 1}, chat slot 0) and its
// read table lists only its kv source's compressed blocks, so logical row ring + ci is compressed row ci of block
// ci / (128 / read_ratio). A window layer reads its whole list from win_cache; its table keeps its ring block, unread.
struct DenseKvVa {
    int32_t  layer        = -1;
    int32_t  kv_source    = -1; // a compressed layer's kv source, the layer whose compressed rows it reads
    uint32_t kv_row       = 0u;
    uint32_t list_width   = 0u; // mode 3: list entries per row (the attention's sparse_topk); 0: the mask is unread
    uint32_t window       = 0u; // the list's window ring entries (OpAttentionPayload.list_window, model.py window_size)
    uint32_t ring         = 0u; // window ring rows the window write lands in
    uint32_t ratio        = 0u; // a kv source layer's compressed write ratio (sink_layers), 0 for no compressed write
    uint32_t read_ratio   = 0u; // a compressed layer's read ratio (its source's), 0 on a window layer
    uint32_t pool_rows    = 0u; // rows of the pool
    uint32_t read_blocks  = 0u; // read table entries a launch row
    uint32_t write_blocks = 0u; // write table entries a launch row (kv source layers)
    uint32_t table_rows   = 0u; // launch rows the read and write tables hold
    uint64_t pool_va      = 0u; // BF16 {kv_row, pool_rows}
    uint64_t cache_va     = 0u; // the window ring, `ring` contiguous pool rows
    uint64_t block_va     = 0u; // I32 {read_blocks, table_rows}: each launch row's read table
    uint64_t meta_va      = 0u; // I32 {4, rows}
    uint64_t mask_va      = 0u; // I32 {list_width or 4, rows}
    uint64_t table_va     = 0u; // I32 {write_blocks, table_rows}: each launch row's write table
    bool     read_split   = false; // P8 read split on a list layer (set before kv_pool_layout)
    uint32_t slots        = 1u; // chat slots (page_slots): the ring view's dim 3, slot s pool_rows / slots rows on
    uint64_t comp_va      = 0u; // FP4 pages (dsv41_kv_quant.hpp): its source's latent block of page 0; 0: rows in the pool
    uint32_t comp_pages   = 0u; // pages of every slot; a table entry is a page
    uint32_t page_bytes   = 0u; // from one page's block to the next
};

// Rows of one block of the pool as layer `kv`'s attention reads it: 128 / read_ratio, 128 on a window layer.
uint32_t read_block_rows(const DenseKvVa& kv) noexcept;

// True on a compressed layer (a read ratio, so its list holds its kv source's compressed rows after the ring).
bool reads_compressed(const DenseKvVa& kv) noexcept;

// A step's test KV pool (C3e7a): each sink layer's ring (128 rows) and each kv source layer's compressed blocks
// (enough for `groups` compressed rows, 128 / ratio rows a block), every region on a 128 row boundary. `permuted` lays
// the regions out in reverse order and each source's blocks reversed; only the tables change, so results must not.
struct KvPoolLayout {
    uint32_t                          rows = 0u; // pool rows
    std::vector<uint32_t>             ring_row;  // per input layer: the first pool row of its ring
    std::vector<std::vector<int32_t>> read;      // per input layer: one launch row's read table
    std::vector<std::vector<int32_t>> write;     // per input layer: one launch row's write table (kv sources only)
};

// One FP4 page (dsv41_kv_quant.hpp): the byte at which each kv source's latent and index key block starts.
struct KvPageLayout {
    struct Source {
        int32_t  layer  = -1;
        uint32_t latent = 0u;
        uint32_t key    = 0u;
    };
    std::vector<Source> sources; // in layer order
    uint32_t            bytes = 0u;

    // The blocks of kv source `layer`; nullptr for another layer, or for all without FP4 pages.
    const Source* find(int32_t layer) const noexcept {
        for (const Source& s : sources) {
            if (s.layer == layer) return &s;
        }
        return nullptr;
    }
};

// One kv source layer's compressor tails (B12 INTERFACE.md section 3: comp_kv_state, comp_score_state): FP32
// {width, ring, 1, slots} each, `ring` rows per chat slot (position p at row p % ring, at least the ratio; B12: 18),
// zeros and -inf at a sequence's start (model.py:453-455). The pool (banz_dsv41_csa_pool_f32) of `ratio` reads them.
struct CompressorTailsVa {
    int32_t  layer          = -1;
    uint32_t width          = 0u;
    uint32_t ratio          = 0u;
    uint32_t ring           = 0u;
    uint32_t slots          = 0u;
    uint64_t kv_state_va    = 0u;
    uint64_t score_state_va = 0u;
};

// One index source layer's indexer views (P9 INTERFACE.md sections 2 and 3; P9W): the index key pool of its kv source
// (BF16 {head_dim, 128 / ratio, 1, blocks} at keys_va, compressed row ci in block ci / (128 / ratio)) with each launch
// row's block table (I32 {blocks, table_rows} at table_va), the mode 3 list its top-k part goes to (list_va, I32
// {list_width, table_rows}: the layer's own list, which its readers share) and the step's candidate blocks (I32
// {cand, table_rows} at cand_va, one buffer for every layer). A kv source layer writes its own pool (idx_k_write).
struct IndexerVa {
    int32_t  layer      = -1;
    int32_t  key_source = -1; // the kv source whose index keys it scores (ModelGraphSpec::kv_source_of)
    uint32_t head_dim   = 0u;
    uint32_t ratio      = 0u;
    uint32_t blocks     = 0u; // key pool blocks (block table entries a row)
    uint32_t table_rows = 0u;
    uint32_t list_width = 0u;
    uint32_t cand       = 0u;
    uint64_t keys_va    = 0u;
    uint64_t table_va   = 0u;
    uint64_t list_va    = 0u;
    uint64_t cand_va    = 0u;
    uint32_t slots      = 1u; // chat slots of the key pool (page_slots): `blocks` blocks a slot, slot-major
    uint32_t slice_blocks = 0u; // blocks a slot slice holds under shared pages (SlotPages); 0: `blocks`
    uint32_t pages      = 0u; // FP4 pages of every slot, keys_va its source's key block of page 0; 0: BF16 blocks
    uint32_t page_bytes = 0u;
};

struct StepViews {
    std::vector<RopeTableVa>       rope;
    std::vector<DenseKvVa>         kv;
    std::vector<CompressorTailsVa> tails;
    std::vector<IndexerVa>         indexer; // empty unless the indexer runs on the card
};

// The graph's index source layers (their idx_score nodes) with their key source, head dim, ratio and candidate count;
// pools, lists and VAs unset.
std::vector<IndexerVa> indexer_layers(const ge::LayerGraph& graph);

// The distinct rope keys the graph's rope_tail records read (kv and inverse o ropes by their own node, the q rope by
// its attention node), in graph order.
std::vector<ge::RopeTableKey> rope_keys(const ge::LayerGraph& graph);
bool                          same_rope_key(const ge::RopeTableKey& a, const ge::RopeTableKey& b) noexcept;

// The graph's sink attention layers with their latent row width (the attention head_dim), list width and window, on
// a kv source layer the ratio of its compressed write, and on a compressed layer its kv source (the last kv source
// layer at or before it, B12 INTERFACE.md section 3) and read ratio; ring, pool, tables and VAs unset.
std::vector<DenseKvVa> sink_layers(const ge::LayerGraph& graph);

// What `groups` of kv_pool_layout counts: compressed rows of every kv source, or tokens (a source of ratio r keeps one
// row of r tokens, so ratio 2 sources take half the rows of a ratio 1 source).
enum class KvRoom { Rows, Tokens };

// `layers`' pool (KvPoolLayout) with room for `groups` compressed rows (or tokens, `room`) a kv source. Refuses a
// compressed layer whose kv source is not among `layers` or reads another ratio, and a ratio off B12's token blocks,
// naming the layer.
bool kv_pool_layout(const std::vector<DenseKvVa>& layers, uint32_t groups, bool permuted, KvPoolLayout& out,
                    std::string* err, KvRoom room = KvRoom::Rows);

// The FP4 page of `layers`' kv sources. Refuses rows of other than 512 values, a ratio other than 1 or 2, or no source.
bool kv_page_layout(const std::vector<DenseKvVa>& layers, KvPageLayout& out, std::string* err);

// Compressed tables over FP4 pages, into a layout that holds the rings alone (kv_pool_layout for 0 tokens): slot 0's
// `pages` pages in order for every layer that reads or writes compressed rows.
void page_tables(const std::vector<DenseKvVa>& layers, uint32_t pages, KvPoolLayout& pool);

// One launch row's `table` for `rows` launch rows (I32 {entries, rows}, every row the same).
std::vector<int32_t> repeat_rows(const std::vector<int32_t>& table, uint32_t rows);

// The views a KV write of `kp` binds on test KV `kv` for `rows` launch rows: mode 0 dst = the window ring BF16
// {kv_row, ring, 1, 1} at cache_va; mode 1 dst = the pool in BF16 blocks {kv_row, 128 / ratio, 1, pool_rows / (128 /
// ratio)} and block_tables = the write tables I32 {write_blocks, rows} at table_va. Refuses no ring, a ratio other
// than the layer's, no write table, tables of fewer rows than the launch or a pool off the block grid, naming the
// layer.
bool kv_write_views(const DenseKvVa& kv, const ge::OpKvWritePayload& kp, uint32_t rows, binders::TensorTable& table,
                    std::string* err);

// Blocks of 128 / ratio rows that hold `rows` compressed rows (0 when ratio is 0 or not 1, 2, 4 or 8).
uint32_t compressed_blocks(uint32_t rows, uint32_t ratio);

// The graph's compressor pools (OpCompressor nodes) with their layer, width and ratio; ring, slots and VAs unset.
std::vector<CompressorTailsVa> compressor_layers(const ge::LayerGraph& graph);

// The binders' External provider over `views`: rope_tail's `table` by its node's rope key, the sink attention's
// k_cache and v_cache (the pool in its read blocks), block_tables (its read tables), seq_meta and mask_or_indices by
// its layer (refused when its tables hold fewer rows than the launch), under read_split its win_cache (the layer's
// ring), the compressor pool's
// kv_state and score_state by its layer, the KV write's dst (and block_tables) by its layer (kv_write_views; the
// index key write idx_k_write into the layer's index key pool), the indexer's keys, block_tables, cand and list by
// its layer (IndexerVa; idx_cand_emit's list is the candidate blocks). Refuses
// a key or a layer `views` lacks, naming it; adds nothing for other kernels. `views` must outlive the provider.
binders::TensorProvider external_views(const StepViews& views);

// Chat slots (B = 1..32 sequences on one plan and one set of bound launches). The KV pool, every index key pool and
// every compressor tail hold `slots` slot-major slices of one slot's size. The kernels pick a launch row's slice by
// step.row_slots where the view has a slot dim (the window ring write and the split read's win_cache, dim 3; the
// compressor tails, dim 3), and by its block tables elsewhere (the compressed rows, the combined read, the index
// keys), which the host points at the slot before its step (slot_tables). One slot leaves every view as it was.

// The window ring view of `kv`: BF16 {kv_row, ring, 1, slots} at cache_va, slot s pool_rows / slots rows past slot 0.
binders::TensorArg window_ring_view(const DenseKvVa& kv);

// Views of one slot (pool rows, key pool blocks, tail slots as allocated for one) paged for `slots` chat slots: every
// sink layer's pool rows times `slots` and its ring view's slot dim, every key pool's and tail's slot count. The
// caller allocates `slots` slices of each.
void page_slots(StepViews& views, uint32_t slots);

// One launch row's `table` of pool blocks of `block_rows` rows, written for slot 0, moved to chat slot `slot` of
// slot-major slices of `slot_rows` rows (entry + slot * slot_rows / block_rows; -1 stays -1).
std::vector<int32_t> slot_table(const std::vector<int32_t>& table, uint32_t slot, uint32_t slot_rows,
                                uint32_t block_rows);

// One table the host writes before a slot's step: I32 `values` at `va`.
struct TableWrite {
    uint64_t             va = 0u;
    std::vector<int32_t> values;
};

// A chat slot's pages of the pool every slot shares: its token blocks in order, each a page id. Page p is block
// p % n of slot slice p / n, n the blocks a slice holds. `width` entries a table row, -1 past the slot's pages.
struct SlotPages {
    std::span<const int32_t> pages{};
    uint32_t                 width = 0u;
};

// The tables chat slot `slot` reads and writes through, from `pool` (slot 0's layout, the same order as views.kv):
// each sink layer's read table and a kv source's write table, and each owned index key pool's identity table. Slot 0
// gives the tables as first written. With `paged` the compressed rows and index keys are those pages' instead of the
// slot's own slice (read split only: a combined read table starts with the ring). Refuses a slot past a view's slots
// or a block size off its slot's rows.
bool slot_tables(const StepViews& views, const KvPoolLayout& pool, uint32_t slot, std::vector<TableWrite>& out,
                 std::string* err, const SlotPages* paged = nullptr);

// The tables of one batched launch of row_slots.size() rows (I32 {entries, rows} each, at the views' VAs, the same
// order as slot_tables): launch row r reads and writes through chat slot row_slots[r]'s tables (slot_tables), and a
// padding row (a slot below 0) gets -1 in every entry, so it reaches no pool or index key block. Refuses no rows and
// what slot_tables refuses for a real row's slot.
bool batch_slot_tables(const StepViews& views, const KvPoolLayout& pool, const std::vector<int32_t>& row_slots,
                       std::vector<TableWrite>& out, std::string* err);

// model.py get_window_topk_idxs at a decode step (model.py:421-424): the `window` ring slots oldest first (from the
// slot after `position`'s), -1 for a slot the ring has not reached yet (slot > position). Entries are window slots
// (p mod window) whatever the ring's rows: under the read split the ring holds ring >= window rows (window plus a
// chunk) with position p at row p mod ring (banz_dsv41_kv_write_bf16 mode 0), and the sink attention reads slot e of
// a row at position q from the position q - ((q - e) mod window) at its row mod ring (mla_dsa_attn_decode_bf16.c
// mla_dsv4_ring_key), so a row reads exactly its newest `window` positions at any position.
std::vector<int32_t> window_ring_list(uint32_t window, int32_t position);

// A compressed layer's attention list of one decode row (model.py Attention.forward :775-779): the ring list, then
// `compressed` (the indexer's rows with the window offset already added, -1 for none), then -1 up to `width`. Empty
// when the two lists hold more than `width` entries.
std::vector<int32_t> compressed_list(uint32_t window, int32_t position, const std::vector<int32_t>& compressed,
                                     uint32_t width);

// seq_meta of a compressed layer's decode row over [window ring | `rows` compressed rows]: {window + rows, position,
// 0, window + topk}, so the kernel walks the ring list and the `topk` indexer entries after it.
std::vector<int32_t> compressed_seq_meta(uint32_t window, uint32_t rows, int32_t position, uint32_t topk);

// Sink layer `kv`'s decode row at `position` (model.py Attention.forward :775-779): `list` = its window ring list (kv
// .window entries, oldest first), then on a compressed layer `topk`, the indexer's picks among its `rows` compressed
// rows (window offset included), then -1 up to kv.list_width; `meta` = compressed_seq_meta. A window layer takes no
// compressed rows, so any position lists its newest `window` ring rows. False, naming the layer, without a list
// window, for compressed rows on a window layer or when the lists overflow the width.
bool decode_list(const DenseKvVa& kv, int32_t position, uint32_t rows, const std::vector<int32_t>& topk,
                 std::vector<int32_t>& meta, std::vector<int32_t>& list, std::string* err);

} // namespace banz::dsv41
