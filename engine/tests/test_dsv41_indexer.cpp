// SPDX-License-Identifier: Apache-2.0
// The DeepSeek V4.1 1214 indexer on the card (P9W; P9 INTERFACE.md sections 2 and 3): the 40 layer roles from the
// spec, the lowering's indexer ops in model.py order under CompileOptions::dsv41_indexer_on_card (none when off), their
// payloads, and a complete CPU step plan whose routes, binders and views size every indexer buffer.
// Usage: test_dsv41_indexer REPO (the spec is REPO/models/deepseek_v4_1_flash_1214.json).
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_views.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace dw = banz::dsv41;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::string spec_path(const std::string& repo) {
    return repo + "/models/deepseek_v4_1_flash_1214.json";
}

// One layer's roles as "L<n> idx<0|1> kv<src> list<src> cand<0|1>".
std::string roles_of(const ge::ModelGraphSpec& s, uint32_t L) {
    return "L" + std::to_string(L) + " idx" + std::to_string(s.is_index_source_layer(L) ? 1 : 0) + " kv" +
           std::to_string(s.kv_source_of(L)) + " list" + std::to_string(s.list_source_of(L)) + " cand" +
           std::to_string(s.uses_candidates(L) ? 1 : 0);
}

// P9 INTERFACE.md section 2 item 8 and model.py: index sources 2, 8, 14, 20, 24, 28, 32, 36; keys of the last kv
// source; lists of the last index source; candidates past layer 20.
std::string want_roles(uint32_t L) {
    const std::vector<uint32_t> idx{2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u}, kv{2u, 8u, 14u, 20u};
    int32_t                     k = -1, l = -1;
    for (const uint32_t s : kv) k = (L >= 2u && s <= L) ? int32_t(s) : k;
    for (const uint32_t s : idx) l = (L >= 2u && s <= L) ? int32_t(s) : l;
    const bool is_idx = std::find(idx.begin(), idx.end(), L) != idx.end();
    return "L" + std::to_string(L) + " idx" + std::to_string(is_idx ? 1 : 0) + " kv" + std::to_string(k) + " list" +
           std::to_string(l) + " cand" + std::to_string(is_idx && L > 20u ? 1 : 0);
}

void test_roles(const std::string& repo) {
    ge::ModelGraphSpec s{};
    std::string        err;
    const bool         loaded = ge::ModelGraphSpec::load_file(spec_path(repo), s, &err);
    check(loaded, "the 1214 spec loads: " + err);
    if (!loaded) return;
    check(s.attention.sparse_indexer.candidate_source_layer == 20 &&
              s.attention.sparse_indexer.candidate_topk_blocks == 2048u &&
              s.attention.sparse_indexer.candidate_block_size == 8u,
          "the spec carries config.json's candidate source 20, 2048 blocks of 8");
    int bad = 0;
    for (uint32_t L = 0; L < s.num_hidden_layers; ++L) {
        std::printf("%s\n", roles_of(s, L).c_str());
        if (roles_of(s, L) != want_roles(L)) ++bad;
    }
    check(s.num_hidden_layers == 40u && bad == 0, "all 40 layer roles equal P9 section 2 (" + std::to_string(bad) +
                                                      " differ)");
}

dw::DriverOptions options(const std::string& repo, std::vector<uint32_t> layers, bool on) {
    dw::DriverOptions o;
    o.spec_path       = spec_path(repo);
    o.world           = 4u;
    o.layers          = std::move(layers);
    o.indexer_on_card = on;
    return o;
}

// The op names of layer L in node order.
std::vector<std::string> ops_of(const ge::LayerGraph& g, uint32_t L) {
    std::vector<std::string> out;
    for (const ge::LayerPlan& lp : g.layers()) {
        if (lp.logical_layer_id != L) continue;
        for (const ge::LayerOpNode& n : lp.ops) out.push_back(n.name);
    }
    return out;
}

// True when `want` appear in `ops` in this order (others may sit between).
bool in_order(const std::vector<std::string>& ops, const std::vector<std::string>& want) {
    auto it = ops.begin();
    for (const std::string& w : want) {
        it = std::find(it, ops.end(), w);
        if (it == ops.end()) return false;
    }
    return true;
}

size_t idx_ops(const std::vector<std::string>& ops) {
    return size_t(std::count_if(ops.begin(), ops.end(), [](const std::string& n) { return n.rfind("idx_", 0) == 0u; }));
}

const ge::OpIndexerPayload* payload_of(const ge::LayerGraph& g, uint32_t L, const std::string& op) {
    for (const ge::LayerPlan& lp : g.layers()) {
        for (const ge::LayerOpNode& n : lp.ops) {
            if (lp.logical_layer_id == L && n.name == op) return std::get_if<ge::OpIndexerPayload>(&n.payload);
        }
    }
    return nullptr;
}

void check_payloads(const ge::LayerGraph& g) {
    const ge::OpIndexerPayload* p2  = payload_of(g, 2u, "idx_score");
    const ge::OpIndexerPayload* p20 = payload_of(g, 20u, "idx_cand_select");
    const ge::OpIndexerPayload* p24 = payload_of(g, 24u, "idx_emit");
    check(p2 != nullptr && p2->heads_local == 8u && p2->head_dim == 128u && p2->ratio == 2u && p2->slots == 2048u &&
              p2->use_cand == 0u && p2->w_scale == 1.0f / 64.0f,
          "layer 2 scores 8 heads of 128 at ratio 2 over 2048 slots (4096 positions), w_scale 2^-6");
    check(p20 != nullptr && p20->mode == 1u && p20->topk == 2048u && p20->slots == 4096u && p20->entry0 == 0u,
          "layer 20 selects 2048 candidate blocks (mode 1) over 4096 slots");
    check(p24 != nullptr && p24->mode == 0u && p24->use_cand == 1u && p24->topk == 512u && p24->entry0 == 128u &&
              p24->voff == 128u && p24->cand == 2048u && p24->slots == 4096u,
          "layer 24 emits its top-512 after the 128 ring entries, over its candidates");
}

void test_lowering(const std::string& repo) {
    dw::RankDriver on, off;
    std::string    err;
    const bool     ok = on.compile(options(repo, {2u, 3u, 20u, 24u}, true), &err);
    check(ok, "layers 2, 3, 20, 24 compile with the indexer on: " + err);
    if (!ok) return;
    const std::vector<std::string> l2 = ops_of(on.graph(), 2u), l20 = ops_of(on.graph(), 20u);
    check(in_order(l2, {"csa_norm", "idx_wk", "idx_k_norm", "idx_k_rope", "idx_k_fp4", "idx_k_write", "csa_kv_rope",
                        "csa_kv_write", "idx_wq_b", "idx_q_rope", "idx_q_fp4", "idx_wproj", "idx_score",
                        "idx_allreduce", "idx_select", "idx_emit", "attn_mla_dsa_sparse"}),
          "layer 2: the key path before csa_kv_rope, then q, w, scores, all-reduce and the list before the attention");
    check(idx_ops(ops_of(on.graph(), 3u)) == 0u, "layer 3 runs no indexer (it reads layer 2's list)");
    check(in_order(l20, {"idx_k_write", "idx_score", "idx_allreduce", "idx_cand_select", "idx_cand_emit",
                         "idx_select", "idx_emit"}),
          "layer 20: its keys, scores, then the candidate blocks before its own list");
    const std::vector<std::string> l24 = ops_of(on.graph(), 24u);
    check(idx_ops(l24) == 8u && std::find(l24.begin(), l24.end(), "idx_wk") == l24.end(),
          "layer 24 scores layer 20's keys (no key path, no candidate selection)");
    check_payloads(on.graph());
    check(off.compile(options(repo, {2u, 20u, 24u}, false), &err), "the same layers compile with it off: " + err);
    size_t idx_off = 0u;
    for (const uint32_t L : {2u, 20u, 24u}) idx_off += idx_ops(ops_of(off.graph(), L));
    check(idx_off == 0u, "with the indexer off the lowering has no idx op (today's host lists)");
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

// Fake device addresses: the rope tables, every sink layer's KV in one pool (1 launch row), then the indexer's key
// pools (4096 compressed rows a kv source), lists and candidate blocks, as the session lays them out.
dw::StepViews fake_views(const ge::LayerGraph& graph) {
    dw::StepViews v;
    uint64_t      va = 0x0000006000000000ull;
    for (const ge::RopeTableKey& k : dw::rope_keys(graph)) v.rope.push_back({k, 128u, 4096u, va += 0x1000000ull});
    std::vector<dw::DenseKvVa> kv = dw::sink_layers(graph);
    dw::KvPoolLayout           pool;
    std::string                err;
    if (!dw::kv_pool_layout(kv, 4096u, false, pool, &err)) std::fprintf(stderr, "fake views: %s\n", err.c_str());
    for (size_t i = 0; i < kv.size() && i < pool.read.size(); ++i) {
        dw::DenseKvVa& k = kv[i];
        std::tie(k.ring, k.pool_rows, k.pool_va, k.cache_va) = std::tuple(128u, pool.rows, va, va);
        std::tie(k.read_blocks, k.write_blocks, k.table_rows) =
            std::tuple(uint32_t(pool.read[i].size()), uint32_t(pool.write[i].size()), 1u);
        std::tie(k.block_va, k.meta_va, k.mask_va, k.table_va) = std::tuple(va + 1, va + 2, va + 3, va + 4);
        v.kv.push_back(k);
        va += 0x1000000ull;
    }
    for (dw::CompressorTailsVa t : dw::compressor_layers(graph)) {
        std::tie(t.ring, t.slots, t.kv_state_va, t.score_state_va) = std::tuple(18u, 1u, va, va + 0x800000ull);
        v.tails.push_back(t);
        va += 0x1000000ull;
    }
    for (dw::IndexerVa x : dw::indexer_layers(graph)) {
        x.blocks = dw::compressed_blocks(4096u, x.ratio);
        std::tie(x.table_rows, x.list_width, x.keys_va, x.table_va) = std::tuple(1u, 640u, va, va + 0x800000ull);
        std::tie(x.list_va, x.cand_va) = std::tuple(va + 0x900000ull, uint64_t(0x0000007000000000ull));
        v.indexer.push_back(x);
        va += 0x1000000ull;
    }
    return v;
}

void test_plan(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    const bool     compiled = d.compile(options(repo, {20u, 24u}, true), &err);
    const dw::StepViews v   = compiled ? fake_views(d.graph()) : dw::StepViews{};
    const bool planned = compiled && d.plan(fake_addrs(d.graph()), dw::external_views(v), &err);
    check(planned, "layers 20 and 24 plan completely with the indexer's views: " + err);
    if (!planned) return;
    const banz::act::ActivationPlan& p = d.activation_plan();
    const auto bytes = [&p](const char* n) { return p.find(n) != nullptr ? p.find(n)->bytes : 0u; };
    check(bytes("L20.idx_scores") == 8192u && bytes("L24.idx_scores") == 8192u,
          "idx_scores: 4096 BF16 slots a row (" + std::to_string(bytes("L20.idx_scores")) + " B)");
    check(bytes("L20.idx_bits") == 1024u && bytes("L20.idx_summ") == 256u && bytes("L20.idx_meta") == 256u,
          "K2's bit words, summaries and meta sized from S");
    check(bytes("L20.idx_q") >= 2048u && bytes("L24.idx_w") >= 16u, "q of 8 heads of 128 and w of 8 heads");
    dw::StepViews no_idx = v;
    no_idx.indexer.clear();
    dw::RankDriver d2;
    const bool refused = d2.compile(options(repo, {20u, 24u}, true), &err) &&
                         !d2.plan(fake_addrs(d2.graph()), dw::external_views(no_idx), &err);
    check(refused && err.find("no indexer views") != std::string::npos, "a plan without indexer views is refused: " +
                                                                           err);
}

} // namespace

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : ".";
    test_roles(repo);
    test_lowering(repo);
    test_plan(repo);
    std::printf("test_dsv41_indexer: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
