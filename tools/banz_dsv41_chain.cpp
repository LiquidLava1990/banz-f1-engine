// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_chain: DeepSeek V4.1 1214 end to end on the cards (e2 HANDOFF C3e7b): every layer, the embedding and the
// head in one driver step a token, a thread and a card per rank in one process (rank r on the r-th module of
// BANZ_ALLOWED_MODULES; every DeepSeek run sets 0,1,2,3), the collectives summed in rank order on the host
// (banz::RankOrderReduce). A sequence runs one row a step from position 0: the prompt, then greedy decode. The rank
// machinery is banz_dsv41_session.hpp's (C3e9a, shared with banz_dsv41_runner): each step writes its own KV through
// the layers' write records into one KV pool and carries the compressor tails to the next step, so nothing comes from
// a golden but the token ids; the engram rows of layers 1 and 14 come from the host table through
// banz::dsv41::EngramHost, as the server gathers them; past the indexer's top-k a step refuses unless KV ends in +idx (P9's indexer on the cards).
//   banz_dsv41_chain REPO PACK ELF_DIR TOKENS OUT WORLD KV [GEN [FIRST GOLDEN_RAW]]
// KV: combined, each compressed layer reading [its ring | its source's compressed rows] through one read table, or
// split, P8's read split (C3e6b): the list's window entries from the layer's ring (win_cache), the rest through
// tables of the compressed blocks only. TOKENS: raw I32 token ids run as given (the prompt, then any teacher forced
// decode inputs); GEN more steps feed back the greedy pick (model.py argmax: the first maximum). FIRST above 0 runs
// the suffix FIRST to the last layer teacher forced at its start, every token, for the per layer attribution:
// GOLDEN_RAW/L<FIRST>.chain_in.f32 holds the golden layer_in streams of every position (FP32 [positions, hc, hidden])
// and L<FIRST>.chain_pre.f32 its pre_mix_in (FP32 [positions, hc]); the embedding records go, and on an engram layer
// FIRST its engram records too (model.py applies the engram before the block, so the golden layer_in holds it). Per
// step NN (the position): rank 0 keeps each layer's input streams, prev.hc at the layer's attention all-reduce with
// the engram applied (model.py layer_in), as
// OUT/rank0/pNN/L<n>.in.bin, plus step.final.bin and, when no later buffer reuses it, the last layer's streams; every
// rank keeps its FP32 logits shard as OUT/rank<r>/pNN/logits.bin. OUT/steps.tsv: position, input token, pick, logit.

#include "banz_dsv41_session.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace act = banz::act;
namespace dw  = banz::dsv41;
namespace ct  = banz::dsv41::cardtool;
namespace ss  = banz::dsv41::session;

using ct::Bytes;
using ct::Inputs;
using ct::raw_bytes;

constexpr const char* kTablesFile = "/engine/tests/data/dsv41_engram/engram_hash_tables.bin";

struct Args {
    std::string repo, pack, elfs, tokens, out;
    uint32_t    world = 4u, gen = 0u, first = 0u;
    std::string golden;        // FIRST above 0: the golden streams and pre mix of layer FIRST
    bool        split = false; // KV split: P8's read split
    bool        indexer = false; // KV "+idx": P9's indexer on the cards, lists past the 512 top-k (P9W)
};

// What every rank reads and none writes: the given tokens, the session config, the engram host table and, for a
// suffix run, the golden streams (BF16 bytes a position) and pre mix (FP32 bytes a position) of its first layer.
struct Shared {
    const Args*          args = nullptr;
    std::vector<int32_t> tokens;
    ss::Config           cfg;
    dw::EngramHost       engram;
    std::vector<Bytes>   streams, pre;
    uint32_t steps() const noexcept { return static_cast<uint32_t>(tokens.size()) + args->gen; }
};

// A session rank plus what the chain keeps of each step.
struct Rank {
    const Shared*                shared = nullptr;
    ss::Rank                     s;
    std::map<std::string, Bytes> kept; // this step's tapped buffers
    std::string                  out;
};

const Args& args(const Rank& r) { return *r.shared->args; }

// Planned buffer `name` into the step's kept buffers under `key`.
bool keep(Rank& r, const std::string& name, const std::string& key, std::string& err) {
    return ct::read_buffer(r.s.card, r.s.driver.activation_plan(), r.s.arena, name, r.kept[key], err);
}

// The streams layer `layer` reads: the executed layer before it's, the embedding's (step.hc) for the first.
std::string layer_input(const Rank& r, int32_t layer) {
    const std::vector<uint32_t>& ids = r.s.driver.trace().executed_layer_ids;
    const auto                   it  = std::find(ids.begin(), ids.end(), uint32_t(layer));
    if (it == ids.end() || it == ids.begin()) return "step.hc";
    return "L" + std::to_string(*(it - 1)) + ".hc";
}

// Rank 0's collective with a tap: at each layer's attention all-reduce, before the sum, it keeps the layer's input
// streams (still live: the attention's residual reads them after the sum). A failed read aborts the collective.
dw::CollectiveCb tapped(Rank& r, dw::CollectiveCb inner) {
    if (r.s.rank != 0u) return inner;
    return [&r, inner = std::move(inner)](const banz::OpDispatchRecord& rec, uint64_t va, std::string* err) {
        std::string why;
        const std::string key = "L" + std::to_string(rec.layer_idx) + ".in";
        if (rec.op_name == "mixer_allreduce" && !keep(r, layer_input(r, rec.layer_idx), key, why)) {
            if (err != nullptr) *err = "tap " + key + ": " + why;
            r.s.reduce->abort();
            return false;
        }
        return inner(rec, va, err);
    };
}

// After the step: every rank's logits shard; rank 0 also the final norm and, when intact, the last layer's streams.
bool keep_outputs(Rank& r, std::vector<float>& logits, std::string& err) {
    if (!ss::read_logits(r.s, logits, err)) return false;
    r.kept["logits"] = raw_bytes(logits);
    if (r.s.rank != 0u) return true;
    const std::string         last = "L" + std::to_string(r.s.driver.trace().executed_layer_ids.back()) + ".hc";
    const act::PlannedBuffer* b    = r.s.driver.activation_plan().find(last);
    if (b != nullptr && !ct::overwritten(r.s.driver.activation_plan(), *b) && !keep(r, last, last + ".out", err)) {
        return false;
    }
    return keep(r, "step.final", "step.final", err);
}

// The step's greedy pick: each rank's best logit (the first maximum of its shard) and its vocab id at the rank's two
// slots of a zero vector, summed in rank order (x + 0 copies exactly; ids stay below 2^24), then the best over the
// ranks, the lower rank on ties (model.py argmax over the gathered logits: the first maximum).
bool pick(Rank& r, const std::vector<float>& logits, int32_t& token, float& value, std::string& err) {
    if (logits.empty()) return (err = "no logits", false);
    const uint32_t     world = args(r).world;
    std::vector<float> best(size_t(world) * 2u, 0.0f);
    const auto         it = std::max_element(logits.begin(), logits.end());
    best[2u * r.s.rank]      = *it;
    best[2u * r.s.rank + 1u] = float(size_t(r.s.rank) * logits.size() + size_t(it - logits.begin()));
    if (!r.s.reduce->all_reduce(r.s.rank, best.data(), best.size() * 4u, banz::ReduceDtype::Fp32, &err)) return false;
    uint32_t w = 0u;
    for (uint32_t k = 1u; k < world; ++k) {
        if (best[2u * k] > best[2u * w]) w = k;
    }
    token = int32_t(best[2u * w + 1u]);
    value = best[2u * w];
    return true;
}

// The step's kept buffers to OUT/rank<r>/pNN/<key>.bin.
void save(Rank& r, int32_t p) {
    char dir[16];
    std::snprintf(dir, sizeof dir, "/p%02d", p);
    const std::string d = r.out + dir;
    std::filesystem::create_directories(d);
    for (const auto& [key, bytes] : r.kept) {
        std::ofstream(d + "/" + key + ".bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    }
    r.kept.clear();
}

// One token at position `p` through every layer and the head; `next` gets the greedy pick. A suffix run starts from
// the golden streams and pre mix of the position.
bool run_token(Rank& r, int32_t p, int32_t token, int32_t& next, std::string& err) {
    Inputs in;
    if (!ss::write_meta(r.s, p, err) || !ss::step_inputs(r.s, p, token, in, err)) return false;
    if (args(r).first > 0u) {
        in["step.hc"]      = r.shared->streams[size_t(p)];
        in["step.ffn_pre"] = r.shared->pre[size_t(p)];
    }
    if (!ss::execute(r.s, in, tapped(r, ss::collective(r.s)), err)) return false;
    std::vector<float> logits;
    float              value = 0.0f;
    if (!keep_outputs(r, logits, err) || !pick(r, logits, next, value, err)) return false;
    save(r, p);
    if (r.s.rank == 0u) {
        std::printf("[STEP] position %d token %d pick %d logit %.6f\n", p, token, next, double(value));
        std::ofstream(args(r).out + "/steps.tsv", std::ios::app) << p << '\t' << token << '\t' << next << '\t' << value
                                                                 << '\n';
    }
    return true;
}

bool rank_body(Rank& r, std::string& err) {
    if (!ss::setup(r.s, err)) return false;
    const std::vector<int32_t>& given = r.shared->tokens;
    int32_t                     token = given.front(), next = 0;
    for (uint32_t s = 0; s < r.shared->steps(); ++s) {
        if (s < given.size()) token = given[s];
        if (!run_token(r, int32_t(s), token, next, err)) return (err = "position " + std::to_string(s) + ": " + err, false);
        token = next;
    }
    return true;
}

// The rank's thread owns its card (DirectScalCard accepts launches only from the opening thread): opens it, runs,
// then closes it. A failed rank aborts the collective, so no other rank waits on it.
void rank_main(Rank& r, char& ok) {
    std::string err;
    ok = ss::open_card(r.s, err) && rank_body(r, err) ? 1 : 0;
    if (ok == 0) {
        r.s.reduce->abort();
        std::printf("[FAIL] rank %u: %s\n", r.s.rank, err.c_str());
    }
    r.s.card.shut();
}

int run(const Shared& sh) {
    const Args&                        a = *sh.args;
    banz::RankOrderReduce              reduce(a.world);
    std::vector<std::unique_ptr<Rank>> ranks;
    for (uint32_t i = 0; i < a.world; ++i) {
        ranks.push_back(std::make_unique<Rank>());
        ranks.back()->shared   = &sh;
        ranks.back()->s.cfg    = &sh.cfg;
        ranks.back()->s.rank   = i;
        ranks.back()->s.reduce = &reduce;
        ranks.back()->out      = a.out + "/rank" + std::to_string(i);
    }
    std::vector<char>        ok(a.world, 0);
    std::vector<std::thread> threads;
    for (uint32_t i = 0; i < a.world; ++i) threads.emplace_back(rank_main, std::ref(*ranks[i]), std::ref(ok[i]));
    for (std::thread& t : threads) t.join();
    const bool all = std::all_of(ok.begin(), ok.end(), [](char c) { return c != 0; });
    std::printf("%s %u ranks, %u layers, %u steps, buffers in %s\n", all ? "[DONE]" : "[FAIL]", a.world, sh.cfg.layers,
                sh.steps(), a.out.c_str());
    return all ? 0 : 1;
}

// `file` cut into `rows` rows of `width` FP32 values each, refused unless it holds exactly that.
bool golden_rows(const std::string& file, size_t rows, size_t width, std::vector<std::vector<float>>& out,
                 std::string& err) {
    std::vector<float> v;
    if (!ct::read_raw(file, v, err)) return false;
    if (v.size() != rows * width) {
        return (err = file + " holds " + std::to_string(v.size()) + " values, not " + std::to_string(rows) + " x " +
                      std::to_string(width),
                false);
    }
    out.clear();
    for (size_t i = 0; i < rows; ++i) out.emplace_back(v.begin() + std::ptrdiff_t(i * width), v.begin() + std::ptrdiff_t((i + 1) * width));
    return true;
}

// A suffix run's golden start: layer FIRST's layer_in streams (to BF16, the golden's own dtype) and pre_mix_in (FP32)
// of every position; teacher forced, so no greedy steps.
bool load_suffix(Shared& sh, const ge::ModelGraphSpec& spec, std::string& err) {
    const Args& a = *sh.args;
    if (a.gen != 0u || a.first >= sh.cfg.layers) return (err = "a suffix run takes GEN 0 and FIRST below the layer count", false);
    const std::string                g  = a.golden + "/L" + std::to_string(a.first);
    const size_t                     hc = spec.residual.hc_mult;
    std::vector<std::vector<float>> streams, pre;
    if (!golden_rows(g + ".chain_in.f32", sh.steps(), hc * spec.hidden_size, streams, err) ||
        !golden_rows(g + ".chain_pre.f32", sh.steps(), hc, pre, err)) {
        return false;
    }
    for (size_t i = 0; i < streams.size(); ++i) {
        sh.streams.push_back(ct::bf16_bytes(streams[i]));
        sh.pre.push_back(raw_bytes(pre[i]));
    }
    return true;
}

// The session config of the command line: the repo's spec, the pack, the ELF folder, room for every step.
void fill_config(Shared& sh, uint32_t layers) {
    const Args& a = *sh.args;
    sh.cfg      = ss::Config{a.repo + "/models/deepseek_v4_1_flash_1214.json", a.pack, a.elfs, a.world, layers, a.first,
                             sh.steps(), a.split, &sh.engram, a.indexer};
}

// The token file, the layer count from the spec, the engram host table (the pack's engram_host_table.bin) and a
// suffix run's golden start.
bool load_shared(Shared& sh, std::string& err) {
    const Args& a = *sh.args;
    if (!ct::read_raw(a.tokens, sh.tokens, err)) return false;
    if (sh.tokens.empty()) return (err = a.tokens + " holds no token", false);
    ge::ModelGraphSpec spec{};
    if (!ge::ModelGraphSpec::load_file(a.repo + "/models/deepseek_v4_1_flash_1214.json", spec, &err)) return false;
    fill_config(sh, spec.num_hidden_layers);
    if (a.first > 0u && !load_suffix(sh, spec, err)) return false;
    return sh.engram.open(a.repo + kTablesFile, &err, a.pack + "/engram_host_table.bin") ||
           (err = "engram host table: " + err, false);
}

// The command line (the header's usage); false with the usage or the bad value in `err`.
bool parse_args(int argc, char** argv, Args& a, std::string& err) {
    if (argc < 8 || argc == 10 || argc > 11) {
        return (err = "usage: banz_dsv41_chain REPO PACK ELF_DIR TOKENS OUT WORLD KV[+idx] [GEN [FIRST GOLDEN_RAW]]",
                false);
    }
    const auto u = [](const char* s) { return static_cast<uint32_t>(std::stoul(s)); };
    a = Args{argv[1], argv[2], argv[3], argv[4], argv[5], u(argv[6]), argc > 8 ? u(argv[8]) : 0u,
             argc > 10 ? u(argv[9]) : 0u, argc > 10 ? argv[10] : ""};
    const std::string arg = argv[7];
    a.indexer             = arg.size() > 4u && arg.compare(arg.size() - 4u, 4u, "+idx") == 0;
    const std::string kv  = a.indexer ? arg.substr(0, arg.size() - 4u) : arg;
    a.split              = kv == "split";
    if (!a.split && kv != "combined") return (err = "KV is combined or split (+idx), not " + arg, false);
    return a.world >= 1u && a.world <= 8u ? true : (err = "world 1 to 8 only", false);
}

} // namespace

int main(int argc, char** argv) {
    Args        a;
    Shared      sh;
    std::string err;
    if (!parse_args(argc, argv, a, err)) {
        std::printf("[FAIL] %s\n", err.c_str());
        return 2;
    }
    sh.args = &a;
    if (!load_shared(sh, err)) {
        std::printf("[FAIL] %s\n", err.c_str());
        return 2;
    }
    std::filesystem::create_directories(a.out);
    return run(sh);
}
