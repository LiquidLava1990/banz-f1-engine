// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_probe: DeepSeek V4.1 1214 card parity of one layer at TP (e2 HANDOFF C3, docs/plans/dsv41-step-driver.md
// step 4): a thread and a card per rank in one process (rank r on the r-th module of BANZ_ALLOWED_MODULES; every
// DeepSeek run sets 0,1,2,3), teacher forced from P2's TP golden at one decode position. Each rank uploads its
// weights as stored, its RoPE tables and a dense test KV: the golden latent rows of the newest 128 positions (the
// window ring, slot = position % 128), RoPE'd and FP8 fake quantized on the card by the layer's own kv rope and fake
// quant records; every layer attends model.py's decode list (a window layer, 0 or 1, its ring alone, at any position;
// e2 HANDOFF C3e8a). The collectives sum in rank
// order on the host (banz::RankOrderReduce). The layer runs in windows (prefixes, and spans teacher forced from a
// golden intermediate such as the attention output), each ending on the buffers it reads,
// so no later record reuses their arena bytes; each read buffer goes raw to OUT/rank<r>/<window>/<buffer>.bin with a
// line in OUT/rank<r>/buffers.tsv (window, buffer, dtype, bytes, values per row).
//   banz_dsv41_probe REPO PACK ELF_DIR GOLDEN_RAW OUT WORLD LAYER POSITION [ONLY [ENGRAM]]
// The driver compiles and uploads LAYER alone; ONLY, a comma separated list of window names (or "-"), runs just those.
// GOLDEN_RAW (lane k/golden_raw.py and k/kv_rows.py) holds LNN.layer_in.f32, LNN.pre_mix_in.f32 of the step and
// LNN.kv_rows.f32, the layer's kv rows (before RoPE and fake quant) of positions 0 to at least POSITION, and for the
// teacher forced spans LNN.attn_core.f32, LNN.ffn_norm.f32 and LNN.ffn_norm_q8.f32 (k/fp8_q.py: model.py's act_quant).
// ENGRAM "golden" (the default): an engram layer's engram records (engram_wkv and engram_gate) stay out of every
// window but e1_engram: model.py applies the engram before the block (the golden's LNN.engram equals LNN.layer_in), so
// the block starts from LNN.layer_in with the engram already in it. e1_engram (run it by naming it in ONLY) starts from
// LNN.engram_in.f32, the streams before the engram (the layer before's output), with LNN.eg_rows.f32, the step's rows
// gathered by banz::dsv41::EngramHost (P6), and reads the gated streams back from step.hc. ENGRAM "chain" drops the
// golden engram feed: every window from the layer's start (e1_engram too) keeps the engram records and starts from
// LNN.engram_in and LNN.eg_rows, so the block runs on the card's own engram (layer 1: LNN.engram_in is the golden
// L00.layer_out; layer 14's has no true one until the 40 layer chain).
// A compressed layer (mode 3, layers 2 to 39) attends model.py's [128 window ring slots | compressed rows] through its
// decode list (ring oldest first, the indexer's top-k rows, -1 padding; dsv41_views): GOLDEN_RAW also holds
// LNN.csa_rows.f32 (the compressor latents of every complete group), LNN.csa_pos.i32 (each group's first position) and
// LNN.topk.i32 (the golden indexer_topk, window offset included; lane k/csa_rows.py). The latents go through the layer's
// own csa rope and FP4 quant records on the card into the rows after the ring, so the windows leave every compressed
// KV record (csa_*) out. The compressor window c1_compressor (C3e4, run it by naming it in ONLY) runs a kv source layer's
// compressor, wkv through norm, from LNN.attn_norm.f32 (the attention input rows model.py's Compressor reads) on tails
// of its own (zeros and -inf, B12's 18 ring rows, one chat slot); on a pooling layer (ratio 2) a warm step at POSITION
// - 1 from LNN.attn_norm_prev.f32 first leaves the group's earlier row in the tails. It reads the latent csa_lat back.
// The KV fill runs the layer's own write records (C3e6a, banz_dsv41_kv_write_bf16): kv_win_write puts each window row
// at ring row position % 128 and a kv source layer's csa_kv_write each compressed row into its pool blocks through its
// write table (B12's view rules; C3e7a: one paged pool, KV "permuted" reverses its regions and blocks); the logical
// rows read back through the read table must equal the host image of the rows the fill computed, bit for bit, and the
// windows then leave both writes out. ONLY k1_kv_bits instead runs P7's card gate alone:
// every BF16 bit pattern through the window write and a kv source layer's compressed write, read back bit for bit.
#include "banz_dsv41_card.hpp"

#include "banz/record_passes.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace act = banz::act;
namespace dw  = banz::dsv41;
namespace ct  = banz::dsv41::cardtool;

using ct::Bytes;
using ct::Card;
using ct::Inputs;
using ct::bf16_bytes;
using ct::iota_positions;
using ct::overwritten;
using ct::raw_bytes;
using ct::read_raw;

constexpr uint32_t kKvCapacity = 128u; // window ring slots of the dense test KV (the 1214's window size)
constexpr uint32_t kKvRow      = 512u; // values of a golden kv row (the 1214's latent head_dim)
constexpr uint32_t kFillRows   = 16u;  // rows of one KV fill step (from 32 rows on, a step's buffers plan half the rows)
constexpr uint32_t kTailRows   = 18u;  // compressor tail rows per chat slot (B12 INTERFACE.md section 3)
constexpr uint32_t kBitRows    = 128u; // rows of kKvRow values holding every BF16 bit pattern once
constexpr const char* kBitsWindow = "k1_kv_bits";

// A compressed layer's golden attention inputs at the step: each complete group's compressor latent (before RoPE and
// FP4 quant), its RoPE position (the group's first token) and the indexer's top-k rows (window offset included).
struct Compressed {
    std::vector<float>   rows;
    std::vector<int32_t> pos, topk;
    uint32_t             count() const noexcept { return static_cast<uint32_t>(pos.size()); }
};

struct Args {
    std::string repo, pack, elfs, golden, out;
    uint32_t    world = 4u, layer = 0u, position = 0u;
    std::string only;                 // comma separated window names to run; empty: every window
    bool        engram_chain = false; // ENGRAM "chain": the layer's block runs on the card's own engram
    bool        kv_permuted  = false; // KV "permuted": the test KV pool's regions and blocks reversed (C3e7a)
};

// A teacher forced input of a span window: buffer `local` from the golden raw file LNN.<file>.f32 (this rank's
// 1 / WORLD slice when `split`, the head split entries); an empty `file` is zeros of the planned size.
struct Forced {
    std::string local, file;
    bool        split = false;
};

// The engram's inputs (P6): the streams before it (LNN.engram_in, the layer before's output) into step.hc and the
// step's host gathered rows (LNN.eg_rows).
const std::vector<Forced>& engram_inputs() {
    static const std::vector<Forced> f = {{"step.hc", "engram_in", false}, {"eg_rows", "eg_rows", false}};
    return f;
}

// One window: the layer's records from op `first` (the layer's start when empty) through op `last` (its end when
// empty), the step's golden inputs plus `forced`, then the buffers read back. An `engram` window runs only when ONLY
// names it or under ENGRAM chain, keeps the layer's engram records (under ENGRAM golden every other window drops them:
// the golden LNN.layer_in already holds the engram) and takes step.eg_keep = 1 (text rows). A `compressor` window runs
// only when ONLY names it, keeps the compressor records and starts on fresh tails (warm_step).
struct Window {
    const char*              name;
    const char*              first;
    const char*              last;
    std::vector<std::string> reads;
    std::vector<Forced>      forced;
    bool                     engram     = false;
    bool                     compressor = false;
};

const std::vector<Window>& windows() {
    static const std::vector<Window> w = {
        // The attention input: the streams collapsed with the pre mix and normed (BF16 attn_in, its FP8 grid copy).
        {"w00_attn_in", "", "mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16", {"attn_in", "attn_in_q8"}, {}},
        {"w01_qkv_a", "", "mla_qkv_a_proj", {"qkv_a"}, {}},
        {"w02_kv", "", "mla_kv_norm", {"kv", "q_lat_q8"}, {}},
        {"w03_q", "", "mla_q_b_proj", {"q"}, {}},
        {"w04_attn", "", "attn_causal_paged", {"attn_o", "attn_lse"}, {}},
        {"w05_attn_out", "", "mixer_allreduce", {"attn_out"}, {}},
        {"w06_ffn_in", "", "mhc_pre_ffn_collapse", {"ffn_in", "attn_hc", "attn_pre"}, {}},
        {"w06b_pre_mix", "", "mhc_pre_ffn_collapse/mhc_sinkhorn_f32", {"ffn_pre"}, {}},
        {"w07_route", "", "moe_route", {"router_logits", "topk_ids", "topk_w"}, {}},
        {"w08_shared", "", "dsv4_shared_down", {"sh_out"}, {}},
        {"w09_moe_y", "", "ffn_allreduce", {"moe_y"}, {}},
        {"w10_layer", "", "", {"ffn_out", "hc"}, {}},
        {"t1_attn_tail", "attn_o_rope_inverse", "mixer_allreduce", {"attn_out"}, {{"attn_o", "attn_core", true}}},
        {"t2_ffn", "dsv4_moe_gate", "moe_combine_shared", {"topk_ids", "topk_w", "sh_out", "moe_y", "ffn_out"},
         {{"ffn_in", "ffn_norm", false}, {"ffn_in_q8", "ffn_norm_q8", false}}},
        // The engram before the block (P6): its inputs in, the gated streams and wkv's output back.
        {"e1_engram", "", "engram_gate", {"step.hc", "eg_kv"}, engram_inputs(), true},
        // The compressor (C3e4): the golden attention input rows through wkv, wgate, the pool and the norm; the norm
        // binds the pre mix it does not read (flags 2), so attn_pre is zeros.
        {"c1_compressor", "csa_wkv", "csa_norm", {"csa_lat"}, {{"attn_in", "attn_norm", false}, {"attn_pre", "", false}},
         false, true},
    };
    return w;
}

std::string layer_tag(const Args& a) {
    char buf[8];
    std::snprintf(buf, sizeof buf, "L%02u", a.layer);
    return buf;
}

// A layer buffer "L<layer>.<local>"; a step buffer ("step.hc") keeps its name.
std::string buffer_name(const Args& a, const std::string& local) {
    if (local.rfind("step.", 0) == 0u) return local;
    return "L" + std::to_string(a.layer) + "." + local;
}

const char* dtype_tag(ge::TpcTensorDataType dt) {
    if (dt == ge::kTpcDtFp32) return "f32";
    return dt == ge::kTpcDtInt32 ? "i32" : "bf16";
}

// One rank's state: its card, the weights as stored, the RoPE tables and test KV (its pool layout), and the shared
// collective.
struct Rank {
    const Args*            args   = nullptr;
    uint32_t               rank   = 0u;
    banz::RankOrderReduce* reduce = nullptr;
    Card                   card;
    ge::SramWindow         sram{};
    dw::WeightAddrs        addrs;
    dw::StepViews          views;
    dw::KvPoolLayout       pool;
    Compressed             csa;
    Inputs                 step;
    std::string            out;
};

dw::DriverOptions options(const Rank& r, banz::StepExecutor::RecordPass window, uint32_t rows,
                          std::vector<std::string> step_inputs) {
    dw::DriverOptions o;
    o.spec_path   = r.args->repo + "/models/deepseek_v4_1_flash_1214.json";
    o.world       = r.args->world;
    o.rank        = r.rank;
    o.rows        = rows;
    o.layers      = {r.args->layer};
    o.sram_base   = r.sram.base;
    o.sram_bytes  = r.sram.bytes;
    o.window      = std::move(window);
    o.step_inputs = std::move(step_inputs);
    return o;
}

dw::CardUpload upload_of(const Rank& r) {
    dw::CardUpload up;
    up.pack                  = r.args->pack;
    up.rank                  = r.rank;
    up.layers                = {static_cast<int32_t>(r.args->layer)};
    up.budget.capacity_bytes = ge::kGaudi2UsableHbmBytes;
    return up;
}

// The compressed layer's golden inputs, checked: one latent row of `kv_row` values per group, every top-k row inside
// the compressed rows.
bool load_compressed(Rank& r, uint32_t kv_row, std::string& err) {
    const std::string g = r.args->golden + "/" + layer_tag(*r.args);
    Compressed&       c = r.csa;
    if (!read_raw(g + ".csa_rows.f32", c.rows, err) || !read_raw(g + ".csa_pos.i32", c.pos, err) ||
        !read_raw(g + ".topk.i32", c.topk, err)) {
        return false;
    }
    if (c.count() == 0u || c.rows.size() != size_t(c.count()) * kv_row) {
        return (err = "csa_rows holds " + std::to_string(c.rows.size()) + " values for " + std::to_string(c.count()) +
                      " groups of " + std::to_string(kv_row),
                false);
    }
    const int32_t lo = int32_t(kKvCapacity), hi = lo + int32_t(c.count());
    const bool    inside = std::all_of(c.topk.begin(), c.topk.end(), [lo, hi](int32_t t) { return t == -1 || (t >= lo && t < hi); });
    return inside || (err = "a top-k row lies outside the " + std::to_string(c.count()) + " compressed rows", false);
}

// Sink layer i of the test KV pool on the card: its ring, read and write tables (kFillRows launch rows), seq_meta and
// model.py's decode list as the mask (dw::decode_list): a window layer lists its ring (any position, its newest
// kKvCapacity rows); a compressed layer [ring | compressed rows] in logical rows with the golden top-k.
bool alloc_layer_kv(Rank& r, dw::DenseKvVa kv, size_t i, uint64_t pool_va, std::string& err) {
    const auto                 p          = static_cast<int32_t>(r.args->position);
    const bool                 compressed = dw::reads_compressed(kv);
    const std::vector<int32_t> none;
    std::vector<int32_t>       meta, mask;
    if (!dw::decode_list(kv, p, compressed ? r.csa.count() : 0u, compressed ? r.csa.topk : none, meta, mask, &err)) {
        return false;
    }
    kv.ring         = kKvCapacity;
    kv.pool_va      = pool_va;
    kv.pool_rows    = r.pool.rows;
    kv.cache_va     = pool_va + uint64_t(r.pool.ring_row[i]) * kv.kv_row * 2u;
    kv.read_blocks  = static_cast<uint32_t>(r.pool.read[i].size());
    kv.write_blocks = static_cast<uint32_t>(r.pool.write[i].size());
    kv.table_rows   = kFillRows;
    const Bytes write = raw_bytes(dw::repeat_rows(r.pool.write[i], kFillRows));
    kv.block_va       = ct::put_new(r.card, raw_bytes(dw::repeat_rows(r.pool.read[i], kFillRows)), err);
    kv.table_va       = write.empty() ? 0u : ct::put_new(r.card, write, err);
    kv.meta_va        = ct::put_new(r.card, raw_bytes(meta), err);
    kv.mask_va        = ct::put_new(r.card, raw_bytes(mask), err);
    if (kv.block_va == 0u || kv.meta_va == 0u || kv.mask_va == 0u || (!write.empty() && kv.table_va == 0u)) {
        return (err = "test KV of layer " + std::to_string(kv.layer) + ": " + err, false);
    }
    r.views.kv.push_back(kv);
    return true;
}

// The test KV of every sink layer of the graph in one paged pool (C3e7a, dw::kv_pool_layout: room for the golden
// groups or the bit gate's kBitRows, the more; KV "permuted" reverses its regions and blocks), zeros at the start.
bool alloc_kv(Rank& r, const ge::LayerGraph& graph, std::string& err) {
    const std::vector<dw::DenseKvVa> layers = dw::sink_layers(graph);
    if (std::any_of(layers.begin(), layers.end(), dw::reads_compressed) && !load_compressed(r, kKvRow, err)) return false;
    if (!dw::kv_pool_layout(layers, std::max(r.csa.count(), kBitRows), r.args->kv_permuted, r.pool, &err)) return false;
    const uint64_t pool_va = ct::put_new(r.card, Bytes(size_t(r.pool.rows) * kKvRow * 2u, 0u), err);
    if (pool_va == 0u) return (err = "test KV pool of " + std::to_string(r.pool.rows) + " rows: " + err, false);
    for (size_t i = 0; i < layers.size(); ++i) {
        if (!alloc_layer_kv(r, layers[i], i, pool_va, err)) return false;
    }
    return true;
}

// The probe layer's dense KV once allocated (the first step), else nullptr.
const dw::DenseKvVa* layer_kv(const Rank& r) {
    for (const dw::DenseKvVa& c : r.views.kv) {
        if (c.layer == int32_t(r.args->layer)) return &c;
    }
    return nullptr;
}

// True when the probe layer pools (a kv source layer of ratio 2 to 8; its tails are allocated with the first step).
bool layer_pools(const Rank& r) {
    return std::any_of(r.views.tails.begin(), r.views.tails.end(),
                       [&r](const dw::CompressorTailsVa& t) { return t.layer == int32_t(r.args->layer); });
}

// The RoPE tables, dense KV and compressor tails of the graph, once (the first plan's views serve every step).
bool alloc_views(Rank& r, const ge::LayerGraph& graph, uint32_t positions, std::string& err) {
    if (!r.views.rope.empty()) return true;
    return ct::upload_rope(r.card, graph, positions, r.views.rope, err) && alloc_kv(r, graph, err) &&
           ct::alloc_tails(r.card, graph, kTailRows, r.views.tails, err);
}

// Compiles, plans and runs one driver step on the rank's card with `in` as its step inputs (the weights upload with
// the first step, the views with the first plan); `arena` gets the step's arena VA.
bool run_step(Rank& r, dw::RankDriver& d, const dw::DriverOptions& o, const Inputs& in, uint64_t& arena,
              std::string& err) {
    if (!d.compile(o, &err)) return false;
    if (r.addrs.sources.empty() &&
        !dw::upload_card_weights(r.card.dev(), upload_of(r), d.graph(), r.addrs, r.card.held(), &err)) {
        return false;
    }
    r.card.held().emplace_back();
    if (!dw::load_card_kernels(r.card.dev(), r.args->elfs, d.registry(), r.card.held().back(), &err)) return false;
    if (!alloc_views(r, d.graph(), o.context_len, err)) return false;
    if (!d.plan(r.addrs, dw::external_views(r.views), &err) || !d.cache_mme(&err)) return false;
    arena = r.card.alloc(d.activation_plan().arena_bytes, err);
    if (arena == 0u || !ct::fill_inputs(r.card, d.activation_plan(), arena, in, err)) return false;
    banz::LiveStepBuffers bufs = d.buffers(arena);
    bufs.collective_cb = dw::rank_order_collective(d.activation_plan(), arena, r.rank, *r.reduce, ct::host_copy(r.card));
    d.executor().set_card(&r.card.dev());
    const banz::StepExecTrace t = d.executor().execute_live_step(d.request(), bufs);
    d.executor().set_card(nullptr);
    if (!t.ok) return (err = "live step: " + (t.errors.empty() ? std::string("refused") : t.errors[0]), false);
    return true;
}

// A fill step of `n` rows keeping only the layer's `ops`, from `in` (plus the pre mix and image flags every plan
// declares) with buffer `name` a declared step input; `out` gets `name` after the step.
bool fill_step(Rank& r, std::vector<std::string> ops, uint32_t n, Inputs in, const std::string& name, Bytes& out,
               std::string& err) {
    in.emplace("step.ffn_pre", Bytes(size_t(n) * 16u, 0u));
    in.emplace("step.is_image", Bytes(size_t(n) * 4u, 0u));
    in.emplace("step.row_slots", Bytes(size_t(n) * 4u, 0u)); // every row in chat slot 0
    const auto     window = banz::passes::keep_layer_ops(int32_t(r.args->layer), std::move(ops));
    dw::RankDriver d;
    uint64_t       arena = 0u;
    if (!run_step(r, d, options(r, window, n, {name}), in, arena, err)) return false;
    return ct::read_buffer(r.card, d.activation_plan(), arena, name, out, err);
}

// A fill of `n` rows run kFillRows rows a step (its ops are row independent, so the cut is exact): every input of `in`
// holds n equal rows and is cut per step; `out` gets buffer `name`'s n rows in order.
bool run_fill(Rank& r, const std::vector<std::string>& ops, uint32_t n, const Inputs& in, const std::string& name,
              Bytes& out, std::string& err) {
    out.clear();
    for (const auto& [key, bytes] : in) {
        if (n == 0u || bytes.size() % n != 0u) return (err = key + " does not split into " + std::to_string(n) + " rows", false);
    }
    for (uint32_t first = 0; first < n; first += kFillRows) {
        const uint32_t m = std::min(kFillRows, n - first);
        Inputs         part;
        for (const auto& [key, bytes] : in) {
            const size_t row = bytes.size() / n;
            part.emplace(key, Bytes(bytes.begin() + std::ptrdiff_t(row * first), bytes.begin() + std::ptrdiff_t(row * (first + m))));
        }
        Bytes got;
        if (!fill_step(r, ops, m, std::move(part), name, got, err)) return false;
        out.insert(out.end(), got.begin(), got.end());
    }
    return true;
}

// `bytes` of the probe layer's logical KV rows from row `first` on (its ring, then its kv source's compressed rows),
// read back from the pool through its read table.
bool logical_rows(Rank& r, uint32_t first, size_t bytes, Bytes& out, std::string& err) {
    const dw::DenseKvVa* kv = layer_kv(r);
    if (kv == nullptr) return (err = "no test KV for layer " + std::to_string(r.args->layer), false);
    const std::vector<int32_t>& table = r.pool.read[size_t(kv - r.views.kv.data())];
    const size_t                row_b = size_t(kv->kv_row) * 2u, block = dw::read_block_rows(*kv);
    Bytes                       pool(size_t(kv->pool_rows) * row_b);
    if (!r.card.get(kv->pool_va, pool.data(), pool.size(), err)) return false;
    out.clear();
    for (size_t row = first; out.size() < bytes; ++row) {
        if (row / block >= table.size()) return (err = "row " + std::to_string(row) + " is past the table", false);
        const size_t at = (size_t(table[row / block]) * block + row % block) * row_b;
        out.insert(out.end(), pool.begin() + std::ptrdiff_t(at), pool.begin() + std::ptrdiff_t(at + row_b));
    }
    return true;
}

// The probe layer's logical KV rows from row `first` on, read back and compared with `want` bit for bit; `what` names
// them in the report.
bool cache_equal(Rank& r, uint32_t first, const Bytes& want, const std::string& what, std::string& err) {
    Bytes got;
    if (!logical_rows(r, first, want.size(), got, err)) return (err = what + ": " + err, false);
    const size_t row_b = size_t(kKvRow) * 2u;
    const auto   miss  = std::mismatch(got.begin(), got.end(), want.begin());
    if (miss.first != got.end()) {
        const size_t at = size_t(miss.first - got.begin());
        return (err = what + ": logical row " + std::to_string(first + at / row_b) + " value " +
                      std::to_string(at % row_b / 2u) + " differs from the rows written",
                false);
    }
    std::printf("[INFO] rank %u %s: %zu rows bit exact\n", r.rank, what.c_str(), want.size() / row_b);
    return true;
}

// The window ring: the golden kv rows of the newest min(POSITION + 1, kKvCapacity) positions through the layer's own kv
// rope, FP8 fake quant and window write records on the card (one decode row a position; the first step also allocates
// the dense KV). The ring read back must hold each row the fill computed at row position % kKvCapacity (model.py
// _window_kv) and zeros elsewhere, bit for bit.
bool window_rows(Rank& r, std::string& err) {
    const Args&        a     = *r.args;
    const uint32_t     end   = a.position + 1u, n = std::min(end, kKvCapacity), first = end - n;
    const size_t       row_b = size_t(kKvRow) * 2u;
    std::vector<float> rows;
    if (!read_raw(a.golden + "/" + layer_tag(a) + ".kv_rows.f32", rows, err)) return false;
    if (rows.size() < size_t(end) * kKvRow) return (err = "kv_rows holds fewer than " + std::to_string(end) + " rows", false);
    rows.erase(rows.begin() + std::ptrdiff_t(size_t(end) * kKvRow), rows.end());
    rows.erase(rows.begin(), rows.begin() + std::ptrdiff_t(size_t(first) * kKvRow));
    const std::string kv = buffer_name(a, "kv");
    const Inputs      in = {{kv, bf16_bytes(rows)}, {"step.positions", raw_bytes(iota_positions(first, n))}};
    Bytes             out;
    if (!run_fill(r, {"mla_kv_rope", "mla_kv_act_quant", "kv_win_write"}, n, in, kv, out, err)) {
        return (err = "kv fill: " + err, false);
    }
    if (out.size() != size_t(n) * row_b) return (err = "kv fill: " + kv + " holds " + std::to_string(out.size()) + " B", false);
    Bytes ring(size_t(kKvCapacity) * row_b, 0u);
    for (uint32_t i = 0; i < n; ++i) {
        std::memcpy(ring.data() + size_t((first + i) % kKvCapacity) * row_b, out.data() + size_t(i) * row_b, row_b);
    }
    return cache_equal(r, 0u, ring, "kv_win_write ring", err);
}

// Each group's last token, where B12 writes its compressed row ((p + 1) % ratio == 0, row p / ratio); refused unless
// group k starts at k * ratio, so its row lands at kKvCapacity + k where the golden top-k looks.
bool group_ends(const Compressed& c, uint32_t ratio, std::vector<int32_t>& last, std::string& err) {
    last.clear();
    for (uint32_t k = 0; k < c.count(); ++k) {
        if (ratio == 0u || c.pos[k] != int32_t(k * ratio)) {
            return (err = "group " + std::to_string(k) + " starts at " + std::to_string(c.pos[k]) + ", not " +
                          std::to_string(k * ratio) + " (ratio " + std::to_string(ratio) + ")",
                    false);
        }
        last.push_back(c.pos[k] + int32_t(ratio) - 1);
    }
    return true;
}

// A compressed layer's rows after the ring: the golden latents (in the layer buffer the compressor writes) through the
// layer's own csa rope (each at its group's first position), FP4 quant (blocks of 16, E4M3 scales) and compressed write
// (at its group's last token) records on the card; the compressed rows read back must equal the latents, bit for bit.
// A reader layer writes none (its source layer's rows, C3e7).
bool fill_compressed(Rank& r, const dw::DenseKvVa& c, std::string& err) {
    if (c.ratio == 0u) return (err = "layer " + std::to_string(c.layer) + " reads another layer's rows", false);
    std::vector<int32_t> last;
    if (!group_ends(r.csa, c.ratio, last, err)) return (err = "compressed fill: " + err, false);
    const std::string lat = buffer_name(*r.args, "csa_lat");
    const Inputs      in  = {{lat, bf16_bytes(r.csa.rows)},
                             {buffer_name(*r.args, "csa_positions"), raw_bytes(r.csa.pos)},
                             {"step.positions", raw_bytes(last)}};
    Bytes             out;
    if (!run_fill(r, {"csa_kv_rope", "csa_kv_fp4", "csa_kv_write"}, r.csa.count(), in, lat, out, err)) {
        return (err = "compressed fill: " + err, false);
    }
    return cache_equal(r, kKvCapacity, out, "csa_kv_write compressed rows", err);
}

// The layer's dense KV: the window rows, then a compressed layer's compressed rows, each through the layer's writes.
bool fill_kv(Rank& r, std::string& err) {
    if (!window_rows(r, err)) return false;
    const dw::DenseKvVa* kv = layer_kv(r);
    if (kv == nullptr) return (err = "no dense KV for layer " + std::to_string(r.args->layer), false);
    const dw::DenseKvVa c = *kv;
    return !dw::reads_compressed(c) || fill_compressed(r, c, err);
}

// Every BF16 bit pattern once: kBitRows rows of kKvRow values, value i the pattern i * 40503 mod 2^16 (odd, so each
// pattern exactly once).
Bytes all_bits() {
    std::vector<uint16_t> v(size_t(kBitRows) * kKvRow);
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint16_t>(i * 40503u);
    return raw_bytes(v);
}

// P7's card gate (ONLY k1_kv_bits, P7 INTERFACE.md): every BF16 bit pattern through the layer's window write at
// positions 0 to 127 (ring row p) and, on a kv source layer, through its compressed write at group k's last token
// (compressed row k after the ring, through the identity block tables), each read back bit for bit.
bool kv_bits(Rank& r, std::string& err) {
    const Bytes       bits = all_bits();
    const std::string kv   = buffer_name(*r.args, "kv"), lat = buffer_name(*r.args, "csa_lat");
    Bytes             out;
    const Inputs      win  = {{kv, bits}, {"step.positions", raw_bytes(iota_positions(0u, kBitRows))}};
    if (!run_fill(r, {"kv_win_write"}, kBitRows, win, kv, out, err)) return (err = "window write: " + err, false);
    if (!cache_equal(r, 0u, bits, std::string(kBitsWindow) + " window ring", err)) return false;
    const dw::DenseKvVa* c     = layer_kv(r);
    const uint32_t       ratio = c == nullptr ? 0u : c->ratio;
    if (ratio == 0u) return true;
    std::vector<int32_t> last(kBitRows);
    for (uint32_t k = 0; k < kBitRows; ++k) last[k] = int32_t((k + 1u) * ratio - 1u);
    const Inputs comp = {{lat, bits}, {"step.positions", raw_bytes(last)}};
    if (!run_fill(r, {"csa_kv_write"}, kBitRows, comp, lat, out, err)) return (err = "compressed write: " + err, false);
    return cache_equal(r, kKvCapacity, bits, std::string(kBitsWindow) + " compressed rows", err);
}

bool load_step(Rank& r, std::string& err) {
    const Args&        a = *r.args;
    const std::string  g = a.golden + "/" + layer_tag(a);
    std::vector<float> hc, pre;
    if (!read_raw(g + ".layer_in.f32", hc, err) || !read_raw(g + ".pre_mix_in.f32", pre, err)) return false;
    r.step = {{"step.hc", bf16_bytes(hc)},
              {"step.ffn_pre", raw_bytes(pre)},
              {"step.positions", raw_bytes(iota_positions(a.position, 1u))},
              {"step.row_slots", Bytes(4u, 0u)}, // the one chat slot of the compressor tails
              {"step.is_image", Bytes(4u, 0u)}};
    return true;
}

bool read_back(Rank& r, const act::ActivationPlan& plan, uint64_t arena, const Window& w, std::string& err) {
    const std::string dir = r.out + "/" + w.name;
    std::filesystem::create_directories(dir);
    std::ofstream tsv(r.out + "/buffers.tsv", std::ios::app);
    for (const std::string& local : w.reads) {
        const std::string         name = buffer_name(*r.args, local);
        const act::PlannedBuffer* b    = plan.find(name);
        if (b == nullptr || overwritten(plan, *b)) {
            std::printf("[WARN] rank %u %s: %s is %s\n", r.rank, w.name, name.c_str(),
                        b == nullptr ? "not planned" : "overwritten");
            continue;
        }
        Bytes bytes(b->bytes);
        if (!r.card.get(arena + b->offset, bytes.data(), bytes.size(), err)) return false;
        std::ofstream(dir + "/" + name + ".bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        tsv << w.name << '\t' << name << '\t' << dtype_tag(b->dtype) << '\t' << b->bytes << '\t' << b->row_elems << '\n';
    }
    return true;
}

// True when window `w` keeps the layer's engram records: an engram window, or under ENGRAM chain every window from the
// layer's start.
bool keeps_engram(const Args& a, const Window& w) {
    return w.engram || (a.engram_chain && *w.first == '\0');
}

// Golden input `f` of the step (`suffix` "_prev": its twin of the row before) as BF16 bytes: this rank's slice when
// split, empty (zeros of the planned size) without a file.
bool forced_bytes(const Rank& r, const Forced& f, const std::string& suffix, Bytes& out, std::string& err) {
    out.clear();
    if (f.file.empty()) return true;
    std::vector<float> v;
    if (!read_raw(r.args->golden + "/" + layer_tag(*r.args) + "." + f.file + suffix + ".f32", v, err)) return false;
    const size_t n = f.split ? v.size() / r.args->world : v.size();
    if (f.split) v = std::vector<float>(v.begin() + std::ptrdiff_t(n * r.rank), v.begin() + std::ptrdiff_t(n * (r.rank + 1u)));
    out = bf16_bytes(v);
    return true;
}

// The step's golden inputs plus the window's teacher forced buffers (BF16, from each file's `suffix` twin), each
// declared a step input (a forced step buffer replaces the golden one); a window keeping the engram also takes the
// engram's inputs and step.eg_keep, 1 (I32) for its one text row.
bool window_inputs(const Rank& r, const Window& w, const std::string& suffix, Inputs& in,
                   std::vector<std::string>& names, std::string& err) {
    const bool          engram = keeps_engram(*r.args, w);
    std::vector<Forced> forced = w.forced;
    if (engram && !w.engram) forced.insert(forced.begin(), engram_inputs().begin(), engram_inputs().end());
    in    = r.step;
    names = {"step.hc"};
    for (const Forced& f : forced) {
        const std::string name = buffer_name(*r.args, f.local);
        if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
        if (!forced_bytes(r, f, suffix, in[name], err)) return false;
    }
    if (engram) in["step.eg_keep"] = raw_bytes(std::vector<int32_t>{1});
    return true;
}

// Op `op` of a window on the probe's layer: a compressed layer's attention op is attn_mla_dsa_sparse; a compressor
// that does not pool (ratio 1) projects with csa_wkv_r1.
std::string layer_op(const Rank& r, const char* op) {
    const std::string    o          = op;
    const dw::DenseKvVa* kv         = layer_kv(r);
    const bool           compressed = kv != nullptr && dw::reads_compressed(*kv);
    if (compressed && o == "attn_causal_paged") return "attn_mla_dsa_sparse";
    return o == "csa_wkv" && !layer_pools(r) ? std::string("csa_wkv_r1") : o;
}

// The records a window leaves out: the engram records ("engram_wkv" with its tiles and "engram_gate", kept only by a
// window keeping the engram; "pdma_engram_prefetch" and the generic "engram_gate_fuse" of an older lowering always
// go), the window write (the fill wrote the step's row already) and, but for a compressor window, every compressed KV
// record (the fill teacher forces those rows).
std::vector<std::string> dropped(const Args& a, const Window& w) {
    std::vector<std::string> drop = keeps_engram(a, w) ? std::vector<std::string>{"pdma_engram_prefetch", "engram_gate_fuse"}
                                                       : std::vector<std::string>{"engram_"};
    drop.push_back("kv_win_write");
    if (!w.compressor) drop.push_back("csa_");
    return drop;
}

// A compressor window's start: fresh tails, then on a pooling layer (ratio 2) the row before POSITION through the
// same records (each forced file's _prev twin), which leaves that row in the tails and pools nothing.
bool warm_step(Rank& r, const Window& w, const banz::StepExecutor::RecordPass& pass, std::string& err) {
    if (!ct::reset_tails(r.card, r.views.tails, err)) return false;
    if (!layer_pools(r)) return true;
    if (r.args->position == 0u) return (err = "a pooling compressor window needs POSITION 1 or more", false);
    Inputs                   in;
    std::vector<std::string> names;
    if (!window_inputs(r, w, "_prev", in, names, err)) return false;
    in["step.positions"] = raw_bytes(iota_positions(r.args->position - 1u, 1u));
    dw::RankDriver d;
    uint64_t       arena = 0u;
    return run_step(r, d, options(r, pass, 1u, names), in, arena, err) || (err = "warm step: " + err, false);
}

// One window over the layer, its dropped records left out.
bool run_window(Rank& r, const Window& w, std::string& err) {
    const auto pass = banz::passes::compose(
        {banz::passes::drop_named(dropped(*r.args, w)),
         banz::passes::keep_layer_span(int32_t(r.args->layer), layer_op(r, w.first), layer_op(r, w.last))});
    if (w.compressor && !warm_step(r, w, pass, err)) return false;
    Inputs                   in;
    std::vector<std::string> names;
    if (!window_inputs(r, w, "", in, names, err)) return false;
    dw::RankDriver d;
    uint64_t       arena = 0u;
    if (!run_step(r, d, options(r, pass, 1u, names), in, arena, err)) return false;
    return read_back(r, d.activation_plan(), arena, w, err);
}

// True when the run keeps window `w`: those named in ONLY, else every window but the engram ones (every window under
// ENGRAM chain) and the compressor window.
bool wanted(const Args& a, const Window& w) {
    if (!a.only.empty()) return ("," + a.only + ",").find("," + std::string(w.name) + ",") != std::string::npos;
    return !w.compressor && (!w.engram || a.engram_chain);
}

bool rank_body(Rank& r, std::string& err) {
    const std::optional<ge::SramWindow> win = r.card.dev().query_sram_window();
    if (!win.has_value() || !win->valid()) return (err = "the card reports no SRAM window", false);
    r.sram = *win;
    if (r.args->only == kBitsWindow) return kv_bits(r, err);
    if (!load_step(r, err) || !fill_kv(r, err)) return false;
    for (const Window& w : windows()) {
        if (!wanted(*r.args, w)) continue;
        if (!run_window(r, w, err)) return (err = std::string(w.name) + ": " + err, false);
        std::printf("[INFO] rank %u %s done\n", r.rank, w.name);
    }
    return true;
}

// The rank's thread owns its card (DirectScalCard accepts launches only from the opening thread): opens it (one open
// at a time across ranks), runs, then closes it. A failed rank aborts the collective, so no other rank waits on it.
void rank_main(Rank& r, char& ok) {
    static std::mutex open_mu;
    std::string       err;
    bool              opened = false;
    {
        const std::lock_guard<std::mutex> lock(open_mu);
        opened = r.card.open(r.rank, err);
    }
    ok = opened && rank_body(r, err) ? 1 : 0;
    if (ok == 0) {
        r.reduce->abort();
        std::printf("[FAIL] rank %u: %s\n", r.rank, err.c_str());
    }
    r.card.shut();
}

// A thread per rank, each on its own card.
int run(const Args& a) {
    banz::RankOrderReduce              reduce(a.world);
    std::vector<std::unique_ptr<Rank>> ranks;
    for (uint32_t i = 0; i < a.world; ++i) {
        ranks.push_back(std::make_unique<Rank>());
        Rank& r  = *ranks.back();
        r.args   = &a;
        r.rank   = i;
        r.reduce = &reduce;
        r.out    = a.out + "/rank" + std::to_string(i);
    }
    std::vector<char>        ok(a.world, 0);
    std::vector<std::thread> threads;
    for (uint32_t i = 0; i < a.world; ++i) threads.emplace_back(rank_main, std::ref(*ranks[i]), std::ref(ok[i]));
    for (std::thread& t : threads) t.join();
    const bool all = std::all_of(ok.begin(), ok.end(), [](char c) { return c != 0; });
    std::printf("%s %u ranks, layer %u, position %u, buffers in %s\n", all ? "[DONE]" : "[FAIL]", a.world, a.layer,
                a.position, a.out.c_str());
    return all ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 9) {
        std::printf("usage: banz_dsv41_probe REPO PACK ELF_DIR GOLDEN_RAW OUT WORLD LAYER POS [ONLY [ENGRAM [KV]]]\n");
        return 2;
    }
    const std::string engram = argc > 10 ? argv[10] : "golden";
    if (engram != "golden" && engram != "chain") {
        std::printf("[FAIL] ENGRAM '%s': golden (the golden engram feed) or chain (the card's own engram)\n", engram.c_str());
        return 2;
    }
    const std::string kv = argc > 11 ? argv[11] : "identity";
    if (kv != "identity" && kv != "permuted") {
        std::printf("[FAIL] KV '%s': identity or permuted (the pool reversed)\n", kv.c_str());
        return 2;
    }
    const std::string only = argc > 9 && std::string(argv[9]) != "-" ? argv[9] : "";
    const auto        u    = [](const char* s) { return static_cast<uint32_t>(std::stoul(s)); };
    const Args        a{argv[1],    argv[2],    argv[3],    argv[4], argv[5],           u(argv[6]),
                 u(argv[7]), u(argv[8]), only,       engram == "chain", kv == "permuted"};
    if (a.world == 0u || a.world > 8u) {
        std::printf("[FAIL] world 1 to 8 only\n");
        return 2;
    }
    return run(a);
}
