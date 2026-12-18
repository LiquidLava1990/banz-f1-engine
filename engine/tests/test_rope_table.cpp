// RoPE tables of the DeepSeek V4.1 1214 against model.py (docs/plans/dsv41-step-driver.md step 6): the frequencies
// bit for bit, cos and sin within one FP32 ulp at sampled positions up to 1,048,575, the rope_tail_bf16 layout,
// the 1214 spec's two table keys, and refusals. Reference: engine/tests/rope_1214_ref.txt, written by
// tools/dsv41_rope_ref.py from model.py's own precompute_freqs_cis.
// Use: test_rope_table REPO_ROOT
#include "banz/layer_graph.hpp"
#include "banz/rope_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

constexpr uint32_t kPositions = 1048576u;  // model.py's table length in the reference file
constexpr uint32_t kPairs     = 32u;       // 64 rotary dims
constexpr uint32_t kFirstLane = 32u;       // (128 - 64) / 2 lanes of each position's block stay unrotated

// One class of the reference file, as FP32 bit patterns: its frequencies and each sampled position's cos and sin.
struct RefClass {
    std::vector<uint32_t>                     freqs;
    std::map<uint32_t, std::vector<uint32_t>> cos, sin;
};

std::vector<uint32_t> hex_words(std::istringstream& in) {
    std::vector<uint32_t> out;
    std::string           word;
    while (in >> word) out.push_back(static_cast<uint32_t>(std::stoul(word, nullptr, 16)));
    return out;
}

bool load_ref(const std::string& path, std::map<std::string, RefClass>& out) {
    std::ifstream f(path);
    std::string   line;
    while (f && std::getline(f, line)) {
        std::istringstream in(line);
        std::string        cls, kind, which;
        uint32_t           pos = 0u;
        in >> cls >> kind;
        if (kind == "freqs") out[cls].freqs = hex_words(in);
        if (kind != "pos" || !(in >> pos >> which)) continue;
        (which == "cos" ? out[cls].cos : out[cls].sin)[pos] = hex_words(in);
    }
    return out.count("window") == 1u && out.count("compressed") == 1u;
}

uint32_t bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

// FP32 ulps between two finite values: bit patterns mapped onto one monotonic line.
int64_t ulps(uint32_t a, uint32_t b) {
    const auto line = [](uint32_t u) {
        const int64_t m = static_cast<int64_t>(u & 0x7fffffffu);
        return (u & 0x80000000u) != 0u ? -m : m;
    };
    const int64_t d = line(a) - line(b);
    return d < 0 ? -d : d;
}

ge::RopeTableKey window_key() {
    ge::RopeTableKey k{};
    k.theta      = 10000.0;
    k.rotary_dim = 64u;
    return k;
}

ge::RopeTableKey compressed_key() {
    ge::RopeTableKey k = window_key();
    k.theta            = 160000.0;
    k.yarn.factor           = 16.0;
    k.yarn.original_seq_len = 65536u;
    k.yarn.beta_fast        = 32.0;
    k.yarn.beta_slow        = 1.0;
    return k;
}

// Worst ulp distance of one table's rotary lanes from the reference rows, over every sampled position.
int64_t worst_ulps(const banz::rope::Table& t, const RefClass& ref, uint32_t& exact, uint32_t& compared) {
    int64_t worst = 0;
    for (const auto& [pos, cos_row] : ref.cos) {
        const auto s = ref.sin.find(pos);
        if (s == ref.sin.end() || cos_row.size() != kPairs || s->second.size() != kPairs) return -1;
        const float* row = &t.values[static_cast<size_t>(pos) * t.width];
        for (uint32_t i = 0u; i < kPairs; ++i) {
            for (const auto& [got, want] : {std::pair{row[kFirstLane + i], cos_row[i]},
                                             std::pair{row[64u + kFirstLane + i], s->second[i]}}) {
                const int64_t d = ulps(bits(got), want);
                worst           = std::max(worst, d);
                exact += d == 0 ? 1u : 0u;
                ++compared;
            }
        }
    }
    return worst;
}

void check_class(const std::string& name, const ge::RopeTableKey& key, const RefClass& ref) {
    const std::vector<float> f    = banz::rope::frequencies(key);
    uint32_t                 same = 0u;
    for (size_t i = 0; i < std::min(f.size(), ref.freqs.size()); ++i) same += bits(f[i]) == ref.freqs[i] ? 1u : 0u;
    check(f.size() == kPairs && ref.freqs.size() == kPairs && same == kPairs,
          name + ": the 32 frequencies equal model.py bit for bit (" + std::to_string(same) + " equal)");
    banz::rope::Table t;
    std::string       err;
    const bool        built = banz::rope::build_table(key, kPositions, t, &err);
    check(built && t.width == 128u && t.positions == kPositions && t.values.size() == size_t{128u} * kPositions,
          name + ": a {128, 1,048,576} table builds: " + err);
    if (!built || t.values.size() != size_t{128u} * kPositions) return;
    uint32_t      exact = 0u, compared = 0u;
    const int64_t worst = worst_ulps(t, ref, exact, compared);
    std::printf("  %s: cos and sin worst %lld ulp, %u of %u exact\n", name.c_str(), static_cast<long long>(worst), exact,
                compared);
    check(worst >= 0 && worst <= 1 && compared == ref.cos.size() * kPairs * 2u,
          name + ": cos and sin within 1 ulp of model.py at every sampled position (worst " + std::to_string(worst) +
              ", " + std::to_string(exact) + " of " + std::to_string(compared) + " exact)");
}

// The rope_tail_bf16 block of one position: lanes 0 to 31 identity, lane 32 + i rotates pair i.
void check_layout() {
    banz::rope::Table t;
    std::string       err;
    const bool        built = banz::rope::build_table(window_key(), 8u, t, &err);
    check(built && t.width == 128u && t.values.size() == 1024u, "layout: an 8 position table builds: " + err);
    if (!built || t.values.size() != 1024u) return;
    const float* row      = &t.values[5u * 128u];
    bool         identity = true;
    for (uint32_t lane = 0u; lane < kFirstLane; ++lane) identity = identity && row[lane] == 1.0f && row[64u + lane] == 0.0f;
    check(identity, "layout: the 32 lanes before the rotary pairs hold cos 1 and sin 0");
    const float f0 = banz::rope::frequencies(window_key()).at(0);
    check(row[kFirstLane] == static_cast<float>(std::cos(static_cast<double>(5.0f * f0))) &&
              row[64u + kFirstLane] == static_cast<float>(std::sin(static_cast<double>(5.0f * f0))),
          "layout: position 5, pair 0 sits at lane 32 (cos) and lane 96 (sin)");
    banz::rope::Table wide;
    ge::RopeTableKey  k = window_key();
    k.rotary_dim        = 192u;
    check(banz::rope::build_table(k, 2u, wide, &err) && wide.width == 256u && wide.values[256u + 31u] == 1.0f &&
              wide.values[256u + 32u] == static_cast<float>(std::cos(1.0)),
          "layout: 192 rotary dims take 2 blocks, pairs from lane 32 of the first: " + err);
}

void check_refusals() {
    ge::RopeTableKey odd = window_key(), none = window_key(), cold = window_key(), flat = compressed_key();
    odd.rotary_dim       = 63u;
    none.rotary_dim      = 0u;
    cold.theta           = 0.0;
    flat.yarn.factor     = 0.0;
    const std::vector<std::tuple<ge::RopeTableKey, uint32_t, const char*>> cases = {
        {odd, 4u, "an odd rotary_dim"},     {none, 4u, "rotary_dim 0"},
        {cold, 4u, "theta 0"},              {flat, 4u, "a YaRN factor of 0"},
        {window_key(), 0u, "0 positions"}, {window_key(), (1u << 24) + 1u, "positions past 2^24"}};
    for (const auto& [key, positions, what] : cases) {
        banz::rope::Table t;
        std::string       err;
        const bool        built = banz::rope::build_table(key, positions, t, &err);
        check(!built && !err.empty() && t.values.empty(), std::string("refused: ") + what + " (" + err + ")");
    }
    for (const ge::RopeTableKey& key : {odd, none, cold, flat}) {
        check(banz::rope::frequencies(key).empty(), "no frequencies for a key the table builder refuses");
    }
}

// The 1214 spec gives layer 0 (window) and layer 2 (compressed) the keys of model.py's inference config.
void check_spec_keys(const std::string& root) {
    ge::ModelGraphSpec spec{};
    ge::LayerGraph     graph;
    std::string        err;
    ge::CompileVerificationReport rep{};
    const bool ok = ge::ModelGraphSpec::load_file(root + "/models/deepseek_v4_1_flash_1214.json", spec, &err) &&
                    ge::LayerGraph::compile(spec, ge::CompileOptions::for_cpu_dry_run(4u, 0u), graph, &rep);
    check(ok, "the 1214 spec compiles at TP4: " + err);
    const auto key_of = [&graph](uint32_t layer) -> const ge::RopeTableKey* {
        for (const auto& lp : graph.layers()) {
            if (lp.logical_layer_id != layer) continue;
            for (const auto& op : lp.ops) {
                if (const auto* ap = std::get_if<ge::OpAttentionPayload>(&op.payload)) return &ap->rope_table;
            }
        }
        return nullptr;
    };
    const auto same = [](const ge::RopeTableKey* a, const ge::RopeTableKey& b) {
        return a != nullptr && a->theta == b.theta && a->rotary_dim == b.rotary_dim && a->yarn.factor == b.yarn.factor &&
               a->yarn.original_seq_len == b.yarn.original_seq_len &&
               (b.yarn.original_seq_len == 0u ||
                (a->yarn.beta_fast == b.yarn.beta_fast && a->yarn.beta_slow == b.yarn.beta_slow));
    };
    check(same(key_of(0u), window_key()), "layer 0 rotates with theta 10,000 and no YaRN (model.py window layer)");
    check(same(key_of(2u), compressed_key()), "layer 2 rotates with theta 160,000 and YaRN 16 over 65,536");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("usage: test_rope_table REPO_ROOT\n");
        return 2;
    }
    const std::string                 root = argv[1];
    std::map<std::string, RefClass>   ref;
    const bool loaded = load_ref(root + "/engine/tests/rope_1214_ref.txt", ref);
    check(loaded, "engine/tests/rope_1214_ref.txt holds the window and compressed classes");
    if (loaded) {
        check_class("window", window_key(), ref.at("window"));
        check_class("compressed", compressed_key(), ref.at("compressed"));
    }
    check_layout();
    check_refusals();
    check_spec_keys(root);
    std::printf("test_rope_table: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
