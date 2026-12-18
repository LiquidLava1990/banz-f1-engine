// CTest test_dsv41_views (e2 HANDOFF C3): the External views of a DeepSeek V4.1 1214 step. The RoPE table of every
// rope class and a dense test KV per sink attention layer let a whole layer 0 step plan complete and run through the
// live dispatch on the recording port (both collectives reach the callback), and the KV fill window (layer 0's kv
// rope and FP8 fake quant over golden rows) plans with the rows a step input. TP generic: every TP4 rank and TP8
// rank 5 plan the whole layer. Missing views are refused by name. A compressed layer's decode list and seq_meta follow
// model.py, and its probe fill (csa rope and FP4 quant over golden latents) plans alone (C3e3b). A kv source layer
// runs its compressor over the provider's tails (C3e4: ratio 2 pools, ratio 1 projects). Every layer writes its window
// row and a kv source layer its compressed row before the attention, into the dense KV in B12's view rules (C3e6a).
// A window layer attends its ring list in mode 3, so any position reads its newest 128 rows (C3e8a). Past the window
// the read split's 160 (and 144) row rings give every row its newest 128 positions through the kernel's slot to ring
// row mapping, chunks crossing positions 128 and 160 included (Wave 8 long2k). No card.
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_views.hpp"
#include "banz/record_passes.hpp"
#include "recording_port.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace act = banz::act;
namespace dw  = banz::dsv41;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint64_t kArenaVa   = 0x0000004000000000ull;
constexpr uint32_t kCap       = 128u;
constexpr uint32_t kTailRows  = 18u; // B12's compressor tail rows per chat slot
constexpr uint32_t kGroups    = 128u; // compressed rows a fake kv source holds: 2 blocks at ratio 2
constexpr uint32_t kBlocks    = 2u;
constexpr uint32_t kTableRows = 64u; // launch rows of the fake read and write tables

// Layer 0 from its first record through `last` (whole when empty), without layer 1's engram prefetch.
banz::StepExecutor::RecordPass layer0(const std::string& last) {
    return banz::passes::compose(
        {banz::passes::drop_named({"pdma_engram_prefetch"}), banz::passes::keep_layer_span(0, "", last)});
}

dw::DriverOptions options(const std::string& repo, uint32_t world, uint32_t rank) {
    dw::DriverOptions o;
    o.spec_path   = repo + "/models/deepseek_v4_1_flash_1214.json";
    o.world       = world;
    o.rank        = rank;
    o.window      = layer0("");
    o.step_inputs = {"step.hc"};
    return o;
}

dw::WeightAddrs fake_addrs(const ge::LayerGraph& graph) {
    dw::WeightAddrs a;
    uint64_t        va = 0x0000005000000000ull;
    for (const dw::WeightSlot& s : dw::weight_slots(graph)) {
        auto& map = s.use == dw::SlotUse::GemmB ? a.op_weight_vas : (s.use == dw::SlotUse::Param ? a.params : a.sources);
        if (map.emplace(s.key, va).second) va += 0x10000000ull;
    }
    return a;
}

// Layer i of `pool` at fake addresses: the pool at `pool_va`, its tables and seq_meta from `va`.
void fake_kv(dw::DenseKvVa& kv, const dw::KvPoolLayout& pool, size_t i, uint64_t pool_va, uint64_t va) {
    kv.ring         = kCap;
    kv.pool_rows    = pool.rows;
    kv.pool_va      = pool_va;
    kv.cache_va     = pool_va + uint64_t(pool.ring_row[i]) * kv.kv_row * 2u;
    kv.read_blocks  = static_cast<uint32_t>(pool.read[i].size());
    kv.write_blocks = static_cast<uint32_t>(pool.write[i].size());
    kv.table_rows   = kTableRows;
    kv.block_va     = va + 0x100000ull;
    kv.meta_va      = va + 0x200000ull;
    kv.mask_va      = va + 0x300000ull;
    kv.table_va     = va + 0x400000ull;
}

// Fake device addresses for every rope class (4,096 positions), every sink layer in one paged pool (its ring of 128
// rows; a kv source layer's compressed blocks for kGroups rows; tables of 64 launch rows; P8's read split when
// `split`) and every compressor's tails (B12's 18 ring rows, 4 chat slots).
dw::StepViews fake_views(const ge::LayerGraph& graph, bool split = false) {
    dw::StepViews v;
    uint64_t      va = 0x0000006000000000ull;
    for (const ge::RopeTableKey& k : dw::rope_keys(graph)) {
        v.rope.push_back({k, 128u, 4096u, va});
        va += 0x1000000ull;
    }
    std::vector<dw::DenseKvVa> kv = dw::sink_layers(graph);
    for (dw::DenseKvVa& k : kv) k.read_split = split;
    dw::KvPoolLayout           pool;
    std::string                err;
    if (!dw::kv_pool_layout(kv, kGroups, false, pool, &err)) std::fprintf(stderr, "fake views: %s\n", err.c_str());
    const uint64_t pool_va = va;
    va += 0x10000000ull;
    for (size_t i = 0; i < kv.size() && i < pool.read.size(); ++i) {
        fake_kv(kv[i], pool, i, pool_va, va);
        v.kv.push_back(kv[i]);
        va += 0x1000000ull;
    }
    for (dw::CompressorTailsVa t : dw::compressor_layers(graph)) {
        t.ring           = kTailRows;
        t.slots          = 4u;
        t.kv_state_va    = va;
        t.score_state_va = va + 0x800000ull;
        v.tails.push_back(t);
        va += 0x1000000ull;
    }
    return v;
}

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

const banz::OpDispatchRecord* find_kernel(const banz::StepExecTrace& t, const std::string& kernel) {
    for (const auto& op : t.ops) {
        if (op.tpc_kernel_name == kernel) return &op;
    }
    return nullptr;
}

void check_graph_facts(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    check(d.compile(options(repo, 4u, 0u), &err), "the whole layer 0 window compiles: " + err);
    const std::vector<ge::RopeTableKey> keys = dw::rope_keys(d.graph());
    check(!keys.empty() && keys[0].rotary_dim == 64u, "the window rope class rotates 64 values");
    const std::vector<dw::DenseKvVa> kv = dw::sink_layers(d.graph());
    check(kv.size() == 2u && kv[0].layer == 0 && kv[1].layer == 1, "layers 0 and 1 are sink attention layers");
    check(!kv.empty() && kv[0].kv_row == 512u, "the latent row is 512 values");
}

// Calls the provider for `rec` on its node and returns the table it filled.
bool provide(const dw::RankDriver& d, const banz::binders::TensorProvider& p, const banz::OpDispatchRecord& rec,
             banz::binders::TensorTable& table, std::string* err) {
    const ge::LayerOpNode* node = banz::binders::find_record_node(d.graph(), rec.layer_idx, rec.op_name,
                                                                  rec.tpc_kernel_name);
    banz::binders::OpBindInput in;
    in.seqs = 1u;
    return node != nullptr && p(rec, *node, in, table, err);
}

void check_provider_views(const dw::RankDriver& d, const dw::StepViews& v) {
    const banz::OpDispatchRecord* attn = find_kernel(d.trace(), "mla_dsa_attn_decode_sink_bf16");
    const banz::OpDispatchRecord* rope = find_kernel(d.trace(), "rope_tail_bf16");
    banz::binders::TensorTable    t;
    std::string                   err;
    check(attn != nullptr && provide(d, dw::external_views(v), *attn, t, &err), "the sink attention gets views: " + err);
    const banz::binders::TensorArg* k = t.find_view("k_cache");
    check(k != nullptr && k->va == v.kv[0].pool_va && k->size[0] == 512u && k->size[1] == kCap &&
              k->size[3] == v.kv[0].pool_rows / kCap && v.kv[0].pool_rows == 2u * kCap,
          "k_cache is the pool of both layers' rings in blocks of 128 rows");
    const banz::binders::TensorArg* bt = t.find_view("block_tables");
    check(bt != nullptr && bt->size[0] == 1u && bt->size[1] == 1u, "the block table is one block per row");
    check(t.find_va("seq_meta") != nullptr && *t.find_va("seq_meta") == v.kv[0].meta_va, "seq_meta is the layer's");
    banz::binders::TensorTable r;
    check(rope != nullptr && provide(d, dw::external_views(v), *rope, r, &err), "rope_tail gets its table: " + err);
    const banz::binders::TensorArg* tab = r.find_view("table");
    check(tab != nullptr && tab->dtype == ge::kTpcDtFp32 && tab->size[0] == 128u && tab->size[1] == 4096u,
          "the table view is FP32 {128, 4096}");
}

void check_provider_refusals(const dw::RankDriver& d, const dw::StepViews& v) {
    const banz::OpDispatchRecord* attn = find_kernel(d.trace(), "mla_dsa_attn_decode_sink_bf16");
    const banz::OpDispatchRecord* rope = find_kernel(d.trace(), "rope_tail_bf16");
    dw::StepViews                 no_kv = v, no_rope = v;
    no_kv.kv.clear();
    no_rope.rope.clear();
    banz::binders::TensorTable t;
    std::string                err;
    const bool kv_refused = attn != nullptr && !provide(d, dw::external_views(no_kv), *attn, t, &err);
    check(kv_refused && err.find("no dense KV") != std::string::npos, "a missing KV layer is refused: " + err);
    const bool rope_refused = rope != nullptr && !provide(d, dw::external_views(no_rope), *rope, t, &err);
    check(rope_refused && err.find("no rope table") != std::string::npos, "a missing rope class is refused: " + err);
}

// Runs the planned step of `d` through the live dispatch on a recording port (every weight, view and buffer bound);
// `colls` gets the collectives the callback saw. False with `err` on the first refusal.
bool run_on_port(dw::RankDriver& d, std::vector<std::string>& colls, std::string& err) {
    if (!d.cache_mme(&err) || !register_trace_kernels(d.trace(), d.registry())) {
        err = "templates and kernels: " + err;
        return false;
    }
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    banz::LiveStepBuffers bufs = d.buffers(kArenaVa);
    bufs.collective_cb         = [&colls](const banz::OpDispatchRecord& rec, uint64_t, std::string*) {
        colls.push_back(rec.op_name);
        return true;
    };
    const banz::StepExecTrace live = d.executor().execute_live_step(d.request(), bufs);
    d.executor().set_launch_port(nullptr);
    if (!live.ok) err = live.errors.empty() ? std::string("refused") : live.errors[0];
    return live.ok;
}

void check_whole_layer_run(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    check(d.compile(options(repo, 4u, 0u), &err), "the whole layer compiles: " + err);
    const dw::StepViews v = fake_views(d.graph());
    if (!d.plan(fake_addrs(d.graph()), dw::external_views(v), &err)) return check(false, "whole layer 0 plans: " + err);
    check(d.activation_plan().complete(), "the whole layer plan is complete");
    check_provider_views(d, v);
    check_provider_refusals(d, v);
    std::vector<std::string> colls;
    check(run_on_port(d, colls, err), "whole layer 0 runs on the recording port: " + err);
    check(colls == std::vector<std::string>{"mixer_allreduce", "ffn_allreduce"}, "both collectives reach the callback");
}

const banz::OpDispatchRecord* find_op(const banz::StepExecTrace& t, int32_t layer, const std::string& name) {
    for (const auto& op : t.ops) {
        if (op.layer_idx == layer && op.op_name == name) return &op;
    }
    return nullptr;
}

bool has_op(const banz::StepExecTrace& t, int32_t layer, const std::string& name) {
    return find_op(t, layer, name) != nullptr;
}

// The compressed KV records of `layer` in step order (every op named csa_*).
std::vector<std::string> csa_ops(const banz::StepExecTrace& t, int32_t layer) {
    std::vector<std::string> out;
    for (const auto& op : t.ops) {
        if (op.layer_idx == layer && op.op_name.rfind("csa_", 0) == 0u) out.push_back(op.op_name);
    }
    return out;
}

const ge::OpAttentionPayload* attention_of(const ge::LayerGraph& g, uint32_t layer) {
    for (const ge::LayerPlan& l : g.layers()) {
        if (l.logical_layer_id != layer) continue;
        for (const ge::LayerOpNode& n : l.ops) {
            if (const auto* ap = std::get_if<ge::OpAttentionPayload>(&n.payload)) return ap;
        }
    }
    return nullptr;
}

// Compiles `o` and plans it over fake weights and the fake views it leaves in `v`; false with `err` on a refusal.
bool plan_layers(dw::RankDriver& d, const dw::DriverOptions& o, dw::StepViews& v, std::string& err) {
    if (!d.compile(o, &err)) return false;
    v = fake_views(d.graph());
    return d.plan(fake_addrs(d.graph()), dw::external_views(v), &err);
}

void check_compressed_records(const banz::StepExecTrace& t) {
    const std::vector<std::string> want = {"csa_wkv",     "csa_wgate",  "csa_pool",    "csa_norm",
                                           "csa_kv_rope", "csa_kv_fp4", "csa_kv_write"};
    check(csa_ops(t, 2) == want && csa_ops(t, 3).empty(),
          "kv source layer 2 runs its compressor, ropes, quantizes and writes the latent; reader layer 3 does none");
    const banz::OpDispatchRecord* wkv = find_op(t, 2, "csa_wkv");
    check(wkv != nullptr && wkv->mme_shape.out_dtype == ge::MmeDType::FP32 && wkv->mme_shape.dtype == ge::MmeDType::BF16 &&
              wkv->mme_shape.k == 5120u && wkv->mme_shape.n == 512u,
          "the compressor wkv is a BF16 GEMM from 5120 to 512 with FP32 out (model.py's FP32 Linear)");
    const banz::OpDispatchRecord* pool = find_kernel(t, "banz_dsv41_csa_pool_f32");
    check(pool != nullptr && pool->op_name == "csa_pool" && pool->layer_idx == 2, "the pool launches its own kernel");
    check(has_op(t, 2, "attn_mla_dsa_sparse/rope_tail_bf16") &&
              has_op(t, 3, "attn_mla_dsa_sparse/mla_dsa_attn_decode_sink_bf16") &&
              !has_op(t, 2, "attn_mla_dsa_sparse/indexer_score_bf16") &&
              !has_op(t, 2, "attn_mla_dsa_sparse/dsa_kpool_topk_bf16") &&
              !has_op(t, 2, "attn_mla_dsa_sparse/banz_int4_kv_quant_bf16"),
          "a compressed chain is RoPE then the sink attention (no GLM indexer, no INT4 round trip)");
    const banz::OpDispatchRecord* fp4 = find_kernel(t, "banz_dsv4_fp4_fake_quant_bf16");
    check(fp4 != nullptr && fp4->op_name == "csa_kv_fp4", "the latent quant launches the FP4 kernel");
}

// Views without compressor tails refuse the plan of options `o`, naming the pool.
void check_tails_refused(const dw::DriverOptions& o) {
    dw::RankDriver d;
    std::string    err;
    if (!d.compile(o, &err)) return check(false, "the layers compile: " + err);
    dw::StepViews v = fake_views(d.graph());
    v.tails.clear();
    const bool refused = !d.plan(fake_addrs(d.graph()), dw::external_views(v), &err);
    check(refused && err.find("no compressor tails") != std::string::npos, "missing compressor tails are refused: " + err);
}

// e2 HANDOFF C3e3 and C3e4: kv source layer 2 runs its compressor (FP32 wkv and wgate over the attention stage's BF16
// rows, the pool over B12's tails, the norm) into the latent it ropes and FP4 quantizes (block 16), before a mode 3
// sink attention over [window ring | compressed rows] (128 + 512 list entries), with no GLM indexer and no INT4 round
// trip; reader layer 3 has none of it. Both layers plan whole and complete with no caller declared latent and run on
// the recording port; tails the views lack are refused by name.
void check_compressed_layers(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.layers            = {2u, 3u};
    o.window            = {};
    std::string    err;
    dw::StepViews  v;
    dw::RankDriver d;
    if (!plan_layers(d, o, v, err)) return check(false, "layers 2 and 3 plan whole: " + err);
    const ge::OpAttentionPayload* ap = attention_of(d.graph(), 2u);
    check(ap != nullptr && ap->mask_mode == ge::AttentionMaskMode::DSASparse && ap->list_from_model &&
              ap->sparse_topk == 640u && ap->sliding_window == 0u && ap->list_window == 128u,
          "layer 2 attends a mode 3 list of 128 ring and 512 compressed entries (list window 128, no KV cap)");
    check(v.kv.size() == 2u && v.kv[0].list_width == 640u && v.kv[1].list_width == 640u, "both lists are 640 wide");
    check(v.tails.size() == 1u && v.tails[0].layer == 2 && v.tails[0].width == 512u && v.tails[0].ratio == 2u,
          "layer 2 alone pools, 512 values at ratio 2");
    check(d.activation_plan().complete(), "the plan of layers 2 and 3 is complete");
    check_compressed_records(d.trace());
    std::vector<std::string> colls;
    check(run_on_port(d, colls, err), "layers 2 and 3 run on the recording port: " + err);
    check_tails_refused(o);
}

// e2 HANDOFF C3e4: kv source layer 20 (ratio 1, model.py's plain projection) projects its latent in BF16 and norms
// it: no wgate, no pool, no tails.
void check_ratio_one_layer(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.layers            = {20u};
    o.window            = {};
    std::string    err;
    dw::StepViews  v;
    dw::RankDriver d;
    if (!plan_layers(d, o, v, err)) return check(false, "layer 20 plans whole: " + err);
    const std::vector<std::string> want = {"csa_wkv_r1", "csa_norm", "csa_kv_rope", "csa_kv_fp4", "csa_kv_write"};
    check(csa_ops(d.trace(), 20) == want && v.tails.empty(), "layer 20 projects and norms its latent with no pool");
    check(v.kv.size() == 1u && v.kv[0].ratio == 1u, "layer 20 writes a compressed row every token (ratio 1)");
    const banz::OpDispatchRecord* wkv = find_op(d.trace(), 20, "csa_wkv_r1");
    check(wkv != nullptr && wkv->mme_shape.out_dtype == ge::MmeDType::BF16, "ratio 1 projects in BF16 as model.py");
    check(d.activation_plan().complete(), "the plan of layer 20 is complete");
}

// The probe's compressor gate window (C3e4): layer 2 from its wkv through its norm plans from the attention stage's
// rows and pre mix as declared step inputs, each row's position and chat slot the route's step inputs, and writes the
// BF16 latent.
void check_compressor_window(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.layers            = {2u};
    o.window            = banz::passes::keep_layer_span(2, "csa_wkv", "csa_norm");
    o.step_inputs       = {"L2.attn_in", "L2.attn_pre"};
    dw::RankDriver d;
    dw::StepViews  v;
    std::string    err;
    check(plan_layers(d, o, v, err) && d.activation_plan().complete(), "the compressor window plans: " + err);
    const act::PlannedBuffer* slots = d.activation_plan().find("step.row_slots");
    const act::PlannedBuffer* lat   = d.activation_plan().find("L2.csa_lat");
    check(slots != nullptr && slots->kind == act::Role::StepIn && slots->bytes == 4u, "each row's chat slot is a step input");
    check(lat != nullptr && lat->kind == act::Role::Out && lat->bytes == 512u * 2u, "the window writes the BF16 latent");
    check(d.trace().ops.size() == 4u, "the window is wkv, wgate, the pool and the norm");
}

// e2 HANDOFF C3e3b: model.py's decode lists (get_window_topk_idxs, Attention.forward) over a compressed layer's dense
// test KV of [128 ring slots | compressed rows].
void check_compressed_lists() {
    std::vector<int32_t> want17(110u, -1), want200;
    for (int32_t s = 0; s <= 17; ++s) want17.push_back(s);
    for (int32_t s = 0; s < 128; ++s) want200.push_back((73 + s) % 128);
    check(dw::window_ring_list(kCap, 17) == want17, "a filling ring lists 110 empty slots, then slots 0 to 17");
    check(dw::window_ring_list(kCap, 200) == want200, "a wrapped ring lists its slots oldest first (73 at position 200)");
    const std::vector<int32_t> full = dw::window_ring_list(kCap, 127);
    check(full.size() == 128u && full.front() == 0 && full.back() == 127, "a full ring at position 127 starts at slot 0");
    const std::vector<int32_t> topk = {128, 129, 130, 131, 132, 133, 134, 135, 136};
    const std::vector<int32_t> list = dw::compressed_list(kCap, 17, topk, 640u);
    const bool shaped = list.size() == 640u && std::equal(want17.begin(), want17.end(), list.begin()) &&
                        std::equal(topk.begin(), topk.end(), list.begin() + 128) &&
                        std::all_of(list.begin() + 137, list.end(), [](int32_t e) { return e == -1; });
    check(shaped, "the list is the ring, the top-k rows, then -1 up to 640 entries");
    check(dw::compressed_list(kCap, 17, std::vector<int32_t>(513u, 128), 640u).empty(), "a list past its width is refused");
    check(dw::compressed_seq_meta(kCap, 9u, 17, 9u) == std::vector<int32_t>{137, 17, 0, 137},
          "seq_meta spans the ring and the compressed rows and counts the ring and top-k entries");
}

// ---- The window ring past the window (Wave 8 long2k: 160 row rings, window 128, 32 row prefill chunks) ----

// The ring row the sink attention reads for window list entry `e` of a row at position `q` under the read split
// (mla_dsa_attn_decode_bf16.c mla_dsv4_ring_key: the entry's position q - ((q - e) mod window) at ring row position mod
// ring); -1 for no key (e below 0 or past q, mla_dsv4_batch_list and mla_dsv4_ring_key).
int32_t kernel_ring_row(uint32_t window, uint32_t ring, int32_t q, int32_t e) {
    if (e < 0 || e > q || window == 0u || ring < window) return -1;
    int32_t back = q % int32_t(window) - e;
    if (back < 0) back += int32_t(window);
    int32_t row = q % int32_t(ring) - back;
    if (row < 0) row += int32_t(ring);
    return row;
}

// One slot's ring as banz_dsv41_kv_write_bf16 mode 0 fills it (position p at row p % ring, the newest of a launch
// last) and the positions the sink attention reads from it.
struct RingModel {
    uint32_t             window = kCap;
    uint32_t             ring   = kCap;
    std::vector<int32_t> held;  // the position each ring row holds, -1 none

    void write(int32_t first, int32_t rows) {
        if (held.empty()) held.assign(ring, -1);
        for (int32_t p = first; p < first + rows; ++p) held[size_t(p) % ring] = p;
    }

    // Mismatches of the row at position q: every list entry (window_ring_list) must read the ring row holding its
    // own position, and the row must read exactly positions max(0, q - window + 1) .. q, each once.
    size_t bad_row(int32_t q) const {
        const std::vector<int32_t> list = dw::window_ring_list(window, q);
        std::vector<int32_t>       read;
        size_t                     bad = list.size() == window ? 0u : 1u;
        for (const int32_t e : list) {
            const int32_t row = kernel_ring_row(window, ring, q, e);
            if (row < 0) continue;
            const int32_t want = q - (q - e) % int32_t(window);
            bad += held[size_t(row)] == want ? 0u : 1u;
            read.push_back(held[size_t(row)]);
        }
        std::sort(read.begin(), read.end());
        std::vector<int32_t> newest;
        for (int32_t p = std::max(0, q - int32_t(window) + 1); p <= q; ++p) newest.push_back(p);
        return bad + (read == newest ? 0u : 1u);
    }
};

// A prompt of `len` positions in launches (`first_rows`, then `chunk` rows each; every launch's rows written before
// any of them reads, as the kv write runs before the attention), then `decodes` one row steps: mismatches of every
// row, and in `seen` the positions of `probe` reached.
size_t walk_ring(RingModel& m, int32_t len, int32_t first_rows, int32_t chunk, int32_t decodes,
                 const std::vector<int32_t>& probe, size_t& seen) {
    size_t  bad = 0u;
    int32_t at  = 0;
    while (at < len + decodes) {
        const int32_t n = at >= len ? 1 : std::min(at == 0 ? first_rows : chunk, len - at);
        m.write(at, n);
        for (int32_t q = at; q < at + n; ++q) {
            bad += m.bad_row(q);
            seen += size_t(std::count(probe.begin(), probe.end(), q));
        }
        at += n;
    }
    return bad;
}

// The 160 row ring of the 32 row chunk (and the 144 row ring of the 16 row cap) holds the newest 128 positions of
// every row at positions 0, 127, 128, 159, 160 and 2048 and every one between: the host lists window slots p % 128
// (window_ring_list) while kv_win_write lands rows at p % ring, and the kernel's slot to row mapping reconciles them,
// for 2048 positions of 32 row chunks from 0, a 17 row first chunk then 32 row chunks (chunks crossing 128 and 160),
// and 16 row chunks on a 144 row ring, then decode rows to 2050. A window layer's decode list (decode_list) is the
// ring list whatever its ring rows, with seq_meta {128, p, 0, 128}.
void check_ring_wrap() {
    const std::vector<int32_t> probe = {0, 127, 128, 159, 160, 2048};
    struct Walk {
        uint32_t ring;
        int32_t  first, chunk;
    };
    size_t bad = 0u, seen = 0u, walks = 0u;
    for (const Walk& w : {Walk{160u, 32, 32}, Walk{160u, 17, 32}, Walk{144u, 16, 16}, Walk{144u, 17, 16}}) {
        RingModel m;
        m.ring = w.ring;
        bad += walk_ring(m, 2048, w.first, w.chunk, 3, probe, seen);
        ++walks;
    }
    check(bad == 0u && seen == probe.size() * walks,
          "ring 160 and 144, window 128: every row from 0 to 2050 (0, 127, 128, 159, 160, 2048 among them) reads its "
          "newest 128 positions from the ring rows holding them (" + std::to_string(bad) + " wrong)");
    dw::DenseKvVa kv;
    std::tie(kv.layer, kv.window, kv.ring, kv.list_width) = std::tuple(0, kCap, 160u, 640u);
    size_t list_bad = 0u;
    for (const int32_t p : probe) {
        std::vector<int32_t> meta, list;
        std::string          err;
        const bool           ok = dw::decode_list(kv, p, 0u, {}, meta, list, &err);
        const std::vector<int32_t> ring = dw::window_ring_list(kCap, p);
        list_bad += ok && std::equal(ring.begin(), ring.end(), list.begin()) &&
                            meta == std::vector<int32_t>{int32_t(kCap), p, 0, int32_t(kCap)}
                        ? 0u
                        : 1u;
    }
    check(list_bad == 0u, "a window layer on a 160 row ring lists its 128 window slots at 0, 127, 128, 159, 160, 2048");
}

// The probe's compressed KV fill (C3e3b, C3e6a): layer 2's csa rope, FP4 quant and compressed write over 9 golden
// latents plan alone, with the latents (the layer buffer the compressor writes) a declared step input, the groups'
// first positions the route's layer step input, and each row's token position and chat slot the step's.
void check_compressed_fill(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.layers            = {2u};
    o.rows              = 9u;
    o.window            = banz::passes::keep_layer_ops(2, {"csa_kv_rope", "csa_kv_fp4", "csa_kv_write"});
    o.step_inputs       = {"L2.csa_lat"};
    dw::RankDriver d;
    dw::StepViews  v;
    std::string    err;
    check(plan_layers(d, o, v, err), "the compressed fill plans: " + err);
    const act::PlannedBuffer* lat   = d.activation_plan().find("L2.csa_lat");
    const act::PlannedBuffer* pos   = d.activation_plan().find("L2.csa_positions");
    const act::PlannedBuffer* slots = d.activation_plan().find("step.row_slots");
    check(lat != nullptr && lat->kind == act::Role::StepIn && lat->bytes == 9u * 512u * 2u, "the 9 latents are a step input");
    check(pos != nullptr && pos->kind == act::Role::StepIn && pos->bytes == 9u * 4u, "9 group positions are a step input");
    check(slots != nullptr && slots->kind == act::Role::StepIn && slots->bytes == 9u * 4u, "9 chat slots step in");
    check(d.trace().ops.size() == 3u, "the fill is the csa rope, the FP4 quant and the compressed write");
}

void check_kv_fill(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.rows              = 21u;
    o.window            = banz::passes::keep_layer_ops(0, {"mla_kv_rope", "mla_kv_act_quant", "kv_win_write"});
    o.step_inputs       = {"L0.kv"};
    dw::RankDriver d;
    std::string    err;
    const bool     ok = d.compile(o, &err) && d.plan(fake_addrs(d.graph()), dw::external_views(fake_views(d.graph())), &err);
    check(ok, "the KV fill window plans: " + err);
    const act::PlannedBuffer* kv  = d.activation_plan().find("L0.kv");
    const act::PlannedBuffer* pos = d.activation_plan().find("step.positions");
    check(kv != nullptr && kv->kind == act::Role::StepIn && kv->bytes == 21u * 512u * 2u, "the 21 kv rows are a step input");
    check(pos != nullptr && pos->kind == act::Role::StepIn && pos->bytes == 21u * 4u, "21 positions are a step input");
    check(d.trace().ops.size() == 3u, "the fill is the kv rope, the fake quant and the window write");
}

// The record after `op` in layer `layer` of trace `t`, or "" when none.
std::string op_after(const banz::StepExecTrace& t, int32_t layer, const std::string& op) {
    for (size_t i = 0; i + 1u < t.ops.size(); ++i) {
        if (t.ops[i].layer_idx == layer && t.ops[i].op_name == op) return t.ops[i + 1u].op_name;
    }
    return "";
}

// The views each KV write of layers 2 and 3 binds (layer 3's ring; layer 2's pool in blocks of 64 rows with its write
// table a row), then the refusals of a short table and a missing ring, by name.
void check_kv_write_views(const dw::RankDriver& d, const dw::StepViews& v) {
    const banz::OpDispatchRecord* win  = find_op(d.trace(), 3, "kv_win_write");
    const banz::OpDispatchRecord* comp = find_op(d.trace(), 2, "csa_kv_write");
    banz::binders::TensorTable    w, c;
    std::string                   err;
    check(win != nullptr && provide(d, dw::external_views(v), *win, w, &err), "the window write gets views: " + err);
    const banz::binders::TensorArg* ring = w.find_view("dst");
    check(ring != nullptr && ring->va == v.kv[1].cache_va && ring->size[1] == kCap && ring->size[3] == 1u &&
              w.find_view("block_tables") == nullptr,
          "the window write's dst is layer 3's ring of 128 rows, one slot; its table is the route's");
    check(comp != nullptr && provide(d, dw::external_views(v), *comp, c, &err), "the csa write gets views: " + err);
    const banz::binders::TensorArg* blocks = c.find_view("dst");
    const banz::binders::TensorArg* table  = c.find_view("block_tables");
    check(blocks != nullptr && blocks->va == v.kv[0].pool_va && blocks->size[1] == 64u &&
              blocks->size[3] == v.kv[0].pool_rows / 64u && table != nullptr && table->va == v.kv[0].table_va &&
              table->size[0] == kBlocks && table->size[1] == 1u,
          "the compressed write's dst is the pool in blocks of 64 rows, with layer 2's write table a row");
    dw::StepViews bad = v;
    bad.kv[0].table_rows = 0u;
    bad.kv[1].ring       = 0u;
    const bool short_table = comp != nullptr && !provide(d, dw::external_views(bad), *comp, c, &err);
    check(short_table && err.find("write tables of 1 rows") != std::string::npos, "a short table is refused: " + err);
    const bool no_ring = win != nullptr && !provide(d, dw::external_views(bad), *win, w, &err);
    check(no_ring && err.find("no window ring rows") != std::string::npos, "a missing ring is refused: " + err);
    check(dw::compressed_blocks(129u, 2u) == 3u && dw::compressed_blocks(1u, 3u) == 0u &&
              dw::repeat_rows({0, 1, 2}, 2u) == std::vector<int32_t>{0, 1, 2, 0, 1, 2},
          "129 compressed rows at ratio 2 take 3 blocks of 64; a table repeats per launch row");
}

// e2 HANDOFF C3e7a: reader layer 3 reads kv source layer 2's compressed rows through its read table (its own ring's 2
// blocks of 64 rows, then layer 2's 2 blocks), the pool of [ring 2 | layer 2's blocks | ring 3]; a permuted pool
// reverses the regions and the source's blocks; a reader without its source is refused; layer 21 reads layer 20.
void check_kv_pool(const dw::RankDriver& d, const dw::StepViews& v) {
    const banz::OpDispatchRecord* attn = nullptr;
    for (const auto& r : d.trace().ops) {
        if (r.layer_idx == 3 && r.tpc_kernel_name == "mla_dsa_attn_decode_sink_bf16") attn = &r;
    }
    banz::binders::TensorTable t;
    std::string                err;
    check(attn != nullptr && provide(d, dw::external_views(v), *attn, t, &err), "layer 3 gets views: " + err);
    const banz::binders::TensorArg* k  = t.find_view("k_cache");
    const banz::binders::TensorArg* bt = t.find_view("block_tables");
    check(v.kv[1].kv_source == 2 && v.kv[1].read_ratio == 2u && k != nullptr && k->va == v.kv[1].pool_va &&
              k->size[1] == 64u && k->size[3] == 6u && bt != nullptr && bt->size[0] == 4u,
          "layer 3 reads the pool of 6 blocks of 64 rows through 4 entries a row (its ring, layer 2's blocks)");
    dw::KvPoolLayout id, perm;
    check(dw::kv_pool_layout(v.kv, kGroups, false, id, &err) && id.rows == 384u &&
              id.read[0] == std::vector<int32_t>{0, 1, 2, 3} && id.write[0] == std::vector<int32_t>{2, 3} &&
              id.read[1] == std::vector<int32_t>{4, 5, 2, 3} && id.write[1].empty(),
          "the pool is [ring 2 | layer 2's blocks | ring 3] and layer 3 reads layer 2's blocks: " + err);
    check(dw::kv_pool_layout(v.kv, kGroups, true, perm, &err) && perm.ring_row == std::vector<uint32_t>{256u, 0u} &&
              perm.write[0] == std::vector<int32_t>{3, 2} && perm.read[1] == std::vector<int32_t>{0, 1, 3, 2},
          "a permuted pool reverses the regions and layer 2's blocks; the tables follow: " + err);
    const bool alone = dw::kv_pool_layout({v.kv[1]}, kGroups, false, id, &err);
    check(!alone && err.find("reads layer 2's compressed rows") != std::string::npos, "a lone reader is refused");
    check(t.find_view("win_cache") == nullptr, "the combined layout gives no win_cache (the kernel reads its ring rows)");
}

// P8's read split (e2 HANDOFF C3e6b): layers 2 and 3 plan with the split views; each compressed layer's read table
// lists only layer 2's compressed blocks and its attention gets win_cache = its own ring {512, 128, 1, 1}; a window
// layer keeps its ring table.
void check_read_split(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.layers            = {2u, 3u};
    o.window            = {};
    dw::RankDriver d;
    std::string    err;
    if (!d.compile(o, &err)) return check(false, "layers 2 and 3 compile: " + err);
    const dw::StepViews v = fake_views(d.graph(), true);
    check(d.plan(fake_addrs(d.graph()), dw::external_views(v), &err), "layers 2 and 3 plan with the read split: " + err);
    dw::KvPoolLayout pool;
    check(dw::kv_pool_layout(v.kv, kGroups, false, pool, &err) && pool.read[0] == std::vector<int32_t>{2, 3} &&
              pool.read[1] == std::vector<int32_t>{2, 3} && v.kv[1].read_blocks == 2u,
          "under the split both layers read only layer 2's 2 compressed blocks: " + err);
    banz::binders::TensorTable t;
    const banz::OpDispatchRecord* attn = find_op(d.trace(), 3, "attn_mla_dsa_sparse/mla_dsa_attn_decode_sink_bf16");
    check(attn != nullptr && provide(d, dw::external_views(v), *attn, t, &err), "layer 3 gets split views: " + err);
    const banz::binders::TensorArg* w = t.find_view("win_cache");
    check(w != nullptr && w->va == v.kv[1].cache_va && w->size[0] == 512u && w->size[1] == 128u && w->size[2] == 1u &&
              w->size[3] == 1u && w->dtype == ge::kTpcDtBf16,
          "layer 3's win_cache is its own ring, BF16 {512, 128, 1, 1}");
    dw::DenseKvVa win;
    win.layer      = 0;
    win.kv_row     = 512u;
    win.list_width = kCap;
    win.window     = kCap;
    win.read_split = true;
    check(dw::kv_pool_layout({win}, kGroups, false, pool, &err) && pool.read[0] == std::vector<int32_t>{0},
          "a window list layer keeps its ring block in its table under the split (unread there): " + err);
}

// The window layers' views under P8's split (C3e8a): layer 0's attention gets win_cache = its own ring and plans; under
// the combined layout it gets none and reads its ring through its table.
void check_window_split(const dw::RankDriver& d) {
    std::string                   err;
    const banz::OpDispatchRecord* attn = find_op(d.trace(), 0, "attn_causal_paged/mla_dsa_attn_decode_sink_bf16");
    for (const bool split : {false, true}) {
        const dw::StepViews        v = fake_views(d.graph(), split);
        banz::binders::TensorTable t;
        const bool given = attn != nullptr && !v.kv.empty() && provide(d, dw::external_views(v), *attn, t, &err);
        const banz::binders::TensorArg* w = t.find_view("win_cache");
        const bool ring = w != nullptr && w->va == v.kv[0].cache_va && w->size[1] == kCap && w->size[3] == 1u;
        check(given && (split ? ring : w == nullptr) && v.kv[0].read_blocks == 1u,
              std::string("layer 0's attention views ") + (split ? "split: win_cache is its ring" : "combined: no win_cache") +
                  ", its table one ring block: " + err);
    }
}

// e2 HANDOFF C3e8a: a window layer (0 and 1, no compressor) attends model.py's window list in DSA mode 3 as
// get_window_topk_idxs gives it (128 entries, list window 128, no sliding_window cap), so any position reads its
// newest 128 rows: at position 200 its decode list is the wrapped ring oldest first over kv_len 128. Compressed rows
// on a window layer are refused.
void check_window_list(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    if (!d.compile(options(repo, 4u, 0u), &err)) return check(false, "whole layer 0 compiles: " + err);
    const ge::OpAttentionPayload* ap = attention_of(d.graph(), 0u);
    check(ap != nullptr && ap->mask_mode == ge::AttentionMaskMode::DSASparse && ap->list_from_model &&
              !ap->has_sparse_indexer && ap->sparse_topk == kCap && ap->list_window == kCap && ap->sliding_window == 0u,
          "layer 0 attends a mode 3 list of its 128 ring slots (list window 128, no sliding_window, no indexer)");
    const std::vector<dw::DenseKvVa> kv = dw::sink_layers(d.graph());
    const bool window = kv.size() == 2u && kv[0].list_width == kCap && kv[0].window == kCap && kv[0].kv_source < 0;
    check(window && !dw::reads_compressed(kv[0]), "layer 0's view lists 128 window entries and reads no source");
    std::vector<int32_t> meta, list;
    check(window && dw::decode_list(kv[0], 200, 0u, {}, meta, list, &err) && list == dw::window_ring_list(kCap, 200) &&
              meta == std::vector<int32_t>{128, 200, 0, 128},
          "at position 200 layer 0 lists its ring oldest first over kv_len 128: " + err);
    const bool refused = window && !dw::decode_list(kv[0], 200, 1u, {128}, meta, list, &err);
    check(refused && err.find("reads no compressed rows") != std::string::npos,
          "compressed rows on a window layer are refused: " + err);
    check(dw::decode_list(dw::DenseKvVa{}, 0, 0u, {}, meta, list, &err) == false && err.find("list window") != std::string::npos,
          "a layer without a list window is refused: " + err);
    const dw::StepViews split = fake_views(d.graph(), true);
    check(d.plan(fake_addrs(d.graph()), dw::external_views(split), &err), "whole layer 0 plans with the split: " + err);
    check_window_split(d);
}

// Layer 21's kv source is layer 20 (ratio 1: one block of 128 rows); layer 20 is its own.
void check_ratio1_source(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.layers            = {20u, 21u};
    o.window            = {};
    dw::RankDriver d;
    std::string    err;
    if (!d.compile(o, &err)) return check(false, "layers 20 and 21 compile: " + err);
    const std::vector<dw::DenseKvVa> kv = dw::sink_layers(d.graph());
    dw::KvPoolLayout                 pool;
    check(kv.size() == 2u && kv[0].kv_source == 20 && kv[1].kv_source == 20 && kv[1].read_ratio == 1u &&
              dw::kv_pool_layout(kv, kGroups, false, pool, &err) && pool.read[1] == std::vector<int32_t>{2, 1},
          "layer 21 reads its ring, then layer 20's one block of 128 compressed rows: " + err);
}

// e2 HANDOFF C3e6a (P7's KV write): the window write follows the kv row's fake quant on every layer and the
// compressed write the latent's FP4 quant on a kv source layer, both before the attention reads the cache, and both
// bind their layer's dense KV in B12's view rules (check_kv_write_views).
void check_kv_writes(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.layers            = {2u, 3u};
    o.window            = {};
    std::string    err;
    dw::StepViews  v;
    dw::RankDriver d;
    if (!plan_layers(d, o, v, err)) return check(false, "layers 2 and 3 plan with their KV writes: " + err);
    check(op_after(d.trace(), 2, "mla_kv_act_quant") == "kv_win_write" &&
              op_after(d.trace(), 3, "mla_kv_act_quant") == "kv_win_write" &&
              op_after(d.trace(), 2, "csa_kv_fp4") == "csa_kv_write" &&
              op_after(d.trace(), 2, "csa_kv_write").rfind("attn_mla_dsa_sparse", 0) == 0u,
          "each layer writes its window row after the kv fake quant; layer 2 its compressed row before the attention");
    check(v.kv.size() == 2u && v.kv[0].ratio == 2u && v.kv[1].ratio == 0u, "layer 2 writes compressed rows at ratio 2");
    check_kv_write_views(d, v);
    check_kv_pool(d, v);
}

void check_tp_generic(const std::string& repo) {
    const std::vector<std::pair<uint32_t, uint32_t>> cases = {{4u, 1u}, {4u, 2u}, {4u, 3u}, {8u, 5u}};
    for (const auto& [world, rank] : cases) {
        dw::RankDriver d;
        std::string    err;
        const bool     ok = d.compile(options(repo, world, rank), &err) &&
                        d.plan(fake_addrs(d.graph()), dw::external_views(fake_views(d.graph())), &err);
        check(ok && d.activation_plan().complete(),
              "whole layer 0 plans at TP" + std::to_string(world) + " rank " + std::to_string(rank) + ": " + err);
    }
}

void check_through_refusal(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.window            = layer0("no_such_op");
    dw::RankDriver d;
    std::string    err;
    check(d.compile(o, &err), "a window through an unknown op compiles: " + err);
    const bool refused = !d.plan(fake_addrs(d.graph()), {}, &err);
    check(refused && err.find("no_such_op") != std::string::npos, "its plan is refused naming the op: " + err);
}

// A teacher forced span (the attention tail from the golden attention output) and a window through one record by
// its full op name (the FFN stage's Sinkhorn, whose pre mix the next layer reads).
void check_spans(const std::string& repo) {
    dw::DriverOptions o = options(repo, 4u, 0u);
    o.window            = banz::passes::keep_layer_span(0, "attn_o_rope_inverse", "mixer_allreduce");
    o.step_inputs       = {"L0.attn_o"};
    dw::RankDriver d;
    std::string    err;
    const bool     ok = d.compile(o, &err) && d.plan(fake_addrs(d.graph()), dw::external_views(fake_views(d.graph())), &err);
    check(ok && d.activation_plan().complete(), "the attention tail span plans from a step input: " + err);
    check(ok && d.trace().ops.front().op_name == "attn_o_rope_inverse" && d.trace().ops.back().op_name == "mixer_allreduce",
          "the span starts at the inverse rope and ends at the collective");
    dw::DriverOptions p = options(repo, 4u, 0u);
    p.window            = layer0("mhc_pre_ffn_collapse/mhc_sinkhorn_f32");
    dw::RankDriver e;
    const bool     planned = e.compile(p, &err) && e.plan(fake_addrs(e.graph()), dw::external_views(fake_views(e.graph())), &err);
    check(planned && e.trace().ops.back().op_name == "mhc_pre_ffn_collapse/mhc_sinkhorn_f32",
          "a full op name window ends at that record: " + err);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_dsv41_views REPO_ROOT\n");
        return 2;
    }
    check_graph_facts(argv[1]);
    check_whole_layer_run(argv[1]);
    check_kv_fill(argv[1]);
    check_tp_generic(argv[1]);
    check_through_refusal(argv[1]);
    check_spans(argv[1]);
    check_compressed_layers(argv[1]);
    check_ratio_one_layer(argv[1]);
    check_compressor_window(argv[1]);
    check_compressed_lists();
    check_ring_wrap();
    check_compressed_fill(argv[1]);
    check_kv_writes(argv[1]);
    check_ratio1_source(argv[1]);
    check_read_split(argv[1]);
    check_window_list(argv[1]);
    std::printf("test_dsv41_views: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
