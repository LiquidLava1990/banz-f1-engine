// CPU test for load-time self-tuning (banz/autotune_cache.hpp, port plan V11-01). Synthetic probes stand in for
// the cards. Use: test_autotune_cache SCRATCH_DIR
#include "banz/autotune_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace at = banz::autotune;
namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

void test_registry() {
    std::set<std::string_view> names;
    for (const auto& k : at::kKnobRegistry) {
        names.insert(k.name);
        check(k.def == 0 || (k.lo <= k.def && k.def <= k.hi), "every default sits inside its bounds (0 = runner's)");
        check(at::find_knob(k.name) == &k, "find_knob returns the registry entry");
    }
    check(names.size() == std::size(at::kKnobRegistry), "knob names are unique");
    for (const char* banned : {"kv_dtype", "weight_dtype", "sub4_weight_unpack", "lm_head_fp8", "temperature"}) {
        check(at::find_knob(banned) == nullptr, "answer-changing levers are never knobs");
    }
}

void test_gated_and_validate() {
    at::GatedCandidates g;
    std::string err;
    check(at::parse_gated_candidates("read_slice_rows=256,1024\n# note\nmoe_mme_min_rows=8,12,16\n", g, &err),
          "gated candidate lines parse");
    check(g["read_slice_rows"] == std::vector<int64_t>{256, 1024}, "candidates keep their order");
    at::GatedCandidates bad;
    check(!at::parse_gated_candidates("kv_dtype=4\n", bad, &err), "an unknown knob in the gated list is refused");
    check(!at::parse_gated_candidates("read_slice_rows=12x\n", bad, &err), "a bad number is refused");
    std::string why;
    check(at::validate_values({{"read_slice_rows", 1024}, {"max_seqs", 24}}, g, &why), "gated and exact values pass");
    check(!at::validate_values({{"read_slice_rows", 512}}, g, &why), "a shape nobody gated is refused");
    check(!at::validate_values({{"kv_dtype", 8}}, g, &why), "a non-knob in a cache is refused");
    check(!at::validate_values({{"chain_slab_mib", 999}}, g, &why), "an out-of-bounds value is refused");
    check(at::validate_values({{"draft_k", 2}}, {}, &why), "a gated knob at its default needs no gate");
}

void test_pickers() {
    const at::Line l = at::fit_line({{1, 2.5}, {2, 3.0}, {4, 4.0}, {8, 6.0}});
    check(l.ok && near(l.a, 2.0) && near(l.b, 0.5), "least squares recovers y = 2 + 0.5 x");
    const std::vector<at::Sample> shm{{1, 5}, {2, 6}, {4, 9}, {8, 15}};
    const std::vector<at::Sample> roce{{1, 8}, {2, 7}, {4, 8}, {8, 10}};
    check(at::crossover(shm, roce) == std::optional<int64_t>(4), "crossover is where RoCE stays ahead");
    check(!at::crossover(roce, shm).has_value() || *at::crossover(roce, shm) == 1, "reverse crossover is sane");
    const std::vector<at::Sample> slow{{1, 9}, {2, 9}, {4, 10}, {8, 16}};
    check(at::crossover(slow, shm) == std::optional<int64_t>(1), "shm wins everywhere against slow");
    check(!at::crossover(shm, slow).has_value(), "a path that never wins has no crossover");
    check(!at::crossover(shm, {{1, 1}, {2, 1}}).has_value(), "samples at different sizes never cross");
    check(at::snap_to_gated(300, {256, 1024}, 7) == 256 && at::snap_to_gated(640, {256, 1024}, 7) == 1024,
          "snap goes to the nearest gated candidate");
    check(at::snap_to_gated(640, {}, 7) == 7, "no gated candidates keeps the default");
    const auto cost = [](int64_t x) { return double(x) / 100.0; };
    check(at::largest_within({256, 512, 1024}, cost, 6.0, 1) == 512, "largest candidate inside the budget");
    check(at::largest_within({256}, cost, 1.0, 64) == 64, "nothing inside the budget keeps the default");
    const at::Line step{10.0, 0.05, true};
    check(at::pick_draft_k(step, 16, 0.8, {1, 2, 3, 4}, 2) == 4, "cheap verify rows and high acceptance favour k=4");
    check(at::pick_draft_k(at::Line{1.0, 1.0, true}, 32, 0.3, {1, 2, 3, 4}, 2) == 1, "costly rows favour k=1");
    check(at::pick_draft_k(step, 16, 0.8, {}, 2) == 2, "ungated draft length stays at the default");
}

at::CalibrationProbes fake_probes(double step_scale, bool busy = false) {
    at::CalibrationProbes p;
    p.card_busy = [busy] { return busy; };
    p.step_ms = [step_scale](uint32_t rows, uint32_t) { return step_scale * (10.0 + 0.05 * rows); };
    p.slice_ms = [](uint32_t rows, uint32_t) { return 2.0 + 0.02 * rows; };
    p.hbm_free_after_peak = [] { return 12ULL << 30; };
    p.scal_pool_need = [] { return 100ULL << 20; };
    p.allreduce_us = [](at::ArPath path, uint64_t bytes) {
        const double kib = double(bytes) / 1024.0;
        if (path == at::ArPath::Shm) return 5.0 + 0.05 * kib;
        if (path == at::ArPath::Roce) return 20.0 + 0.01 * kib;
        return path == at::ArPath::OneShot ? 4.0 + 0.04 * kib : 12.0 + 0.02 * kib;
    };
    p.moe_layer_us = [](at::MoePath path, uint32_t rows) {
        return path == at::MoePath::TpcGemv ? 3.0 * rows : 28.0 + 0.5 * rows;
    };
    p.enqueue_ahead_step_ms = [](bool on, uint32_t) { return on ? 11.0 : 10.0; };
    p.draft_accept_rate = [] { return 0.8; };
    return p;
}

at::CalibrationPlan fake_plan() {
    at::CalibrationPlan plan;
    plan.tiers = at::TierPolicy{131072u, 32768u, 8192u, 128u, 32u};
    plan.kv_bytes_per_token = 64u * 1024u;
    plan.state_bytes_per_slot = 0u;
    plan.tensor_parallel = true;
    return plan;
}

at::GatedCandidates fake_gated() {
    return {{"read_slice_rows", {256, 512, 1024}}, {"ar_roce_min_bytes", {262144, 524288}},
            {"ar_two_shot_min_bytes", {262144, 1048576}}, {"moe_mme_min_rows", {8, 12, 16}}, {"draft_k", {1, 2, 3}}};
}

void test_calibrate() {
    const at::TuneResult busy = at::calibrate(fake_probes(1.0, true), fake_plan(), fake_gated());
    check(!busy.refusal.empty() && busy.values.empty(), "a busy card refuses Tier 1");
    const at::TuneResult r = at::calibrate(fake_probes(1.0), fake_plan(), fake_gated());
    check(r.refusal.empty(), "Tier 1 runs on an idle card");
    check(r.values.count("read_slice_rows") && r.values.at("read_slice_rows") == 512,
          "slice: 512 rows (12.24 ms) fits 2 decode steps at 16 lanes (21.6 ms), 1024 rows (22.48 ms) does not");
    check(r.values.count("ar_roce_min_bytes") && r.values.at("ar_roce_min_bytes") == 524288,
          "RoCE crossover (measured 524288) snaps to the gated 524288");
    check(r.values.count("moe_mme_min_rows") && r.values.at("moe_mme_min_rows") == 12, "MME gate snaps to 12 rows");
    check(r.values.count("enqueue_ahead") && r.values.at("enqueue_ahead") == 0, "slower enqueue-ahead is turned off");
    check(r.values.count("max_seqs") && r.values.at("max_seqs") == 24, "12 GiB free / 512 MiB per 8K slot = 24");
    check(r.values.count("context_tokens") && r.values.at("context_tokens") == 8192, "uniform slots at the context");
    check(r.values.count("chain_slab_mib") && r.values.at("chain_slab_mib") == 100, "pool fits the measured need");
    check(r.values.count("draft_k") && r.values.at("draft_k") == 3, "draft length among gated k");
    check(!r.evidence.empty() && r.reference_step_ms > 0.0, "evidence and the drift reference are kept");
    std::string why;
    check(at::validate_values(r.values, fake_gated(), &why), "Tier 1 output passes its own validation");
    const at::TuneResult no_gate = at::calibrate(fake_probes(1.0), fake_plan(), {});
    check(!no_gate.values.count("read_slice_rows") && !no_gate.values.count("moe_mme_min_rows"),
          "without gated candidates no shape knob moves");
}

void test_cache_roundtrip() {
    at::CacheRecord rec;
    rec.key_text = "model=m;weights=\"w\";cards=4,5";
    rec.created_unix = 1765900000;
    rec.reference_step_ms = 10.05;
    rec.values = {{"read_slice_rows", 1024}, {"max_seqs", 24}};
    at::CacheRecord back;
    std::string err;
    check(at::parse_cache(at::to_json(rec), back, &err), "cache JSON parses back");
    check(back.key_text == rec.key_text && back.values == rec.values && near(back.reference_step_ms, 10.05),
          "cache round trip keeps key text, values and reference");
    check(!at::parse_cache("not json", back, &err), "garbage is refused");
}

at::LoadContext ctx_for(const std::string& root, at::Mode mode) {
    at::LoadContext c;
    c.mode = mode;
    c.root = root;
    c.key = at::CopyKeyParts{"qwen-test", "w1", "tp4", {0, 1, 2, 3}, {"s0", "s1", "s2", "s3"}, "fw", "eb", "elf", "1.22"};
    c.gated = fake_gated();
    c.now_unix = 1765900000;
    return c;
}

void test_resolve(const std::string& root) {
    const at::CalibrationProbes probes = fake_probes(1.0);
    const at::CalibrationPlan plan = fake_plan();
    at::Resolved off = at::resolve_at_load(ctx_for(root, at::Mode::Off), &probes, &plan);
    check(off.source == "tier0" && off.values.empty() && off.log_line.rfind("[AUTOTUNE] source=tier0", 0) == 0,
          "off: nothing changes and the log says tier0");
    at::LoadContext fixed = ctx_for(root, at::Mode::Calibrate);
    fixed.spec_fixed = true;
    check(at::resolve_at_load(fixed, &probes, &plan).source == "tier0", "spec mode fixed wins");
    check(at::resolve_at_load(ctx_for(root, at::Mode::Cache), &probes, &plan).reason == "cache miss",
          "cache mode never measures");
    at::Resolved t1 = at::resolve_at_load(ctx_for(root, at::Mode::Calibrate), &probes, &plan);
    check(t1.source == "tier1" && !t1.values.empty(), "calibrate mode measures on a miss");
    check(fs::exists(at::cache_path(root, ctx_for(root, at::Mode::Off).key)), "Tier 1 writes the cache file");
    check(at::resolve_at_load(ctx_for(root, at::Mode::Cache), &probes, &plan).source == "cache", "next load: cache");
    at::LoadContext other = ctx_for(root, at::Mode::Cache);
    other.key.cards = {4, 5, 6, 7};
    check(at::resolve_at_load(other, &probes, &plan).source == "tier0", "another copy never reads this cache");
    const at::CalibrationProbes drifted = fake_probes(1.5);
    at::Resolved stale = at::resolve_at_load(ctx_for(root, at::Mode::Cache), &drifted, &plan);
    check(stale.source == "tier0" && stale.reason.find("stale") != std::string::npos, "50% drift marks it stale");
    check(at::resolve_at_load(ctx_for(root, at::Mode::Calibrate), &drifted, &plan).source == "tier1",
          "calibrate mode re-measures a stale cache");
    const at::CalibrationProbes busy = fake_probes(1.0, true);
    at::LoadContext fresh = ctx_for(root, at::Mode::Calibrate);
    fresh.key.weights_hash = "w2";
    check(at::resolve_at_load(fresh, &busy, &plan).reason == "card busy", "a busy card falls back to tier0");
}

void test_forbidden_cache_is_refused(const std::string& root) {
    at::LoadContext c = ctx_for(root, at::Mode::Cache);
    c.key.weights_hash = "w3";
    at::CacheRecord rec;
    rec.key_text = at::canonical_key_text(c.key);
    rec.reference_step_ms = 10.05;
    rec.values = {{"kv_dtype", 8}};
    std::string err;
    check(at::write_cache_file(at::cache_path(root, c.key), rec, &err), "a hand-made cache file writes");
    const at::Resolved r = at::resolve_at_load(c, nullptr, nullptr);
    check(r.source == "tier0" && r.reason.find("refused") != std::string::npos, "a cache naming a non-knob is refused");
}

void test_lever_args_and_env() {
    const auto args = at::lever_args({{"read_slice_rows", 1024}, {"max_seqs", 24}});
    check(args == std::vector<std::string>{"MAX_SEQS=24", "--lever prefill_interleave_slice=1024"},
          "levers become --lever pairs, wrapper variables become VAR=value");
    check(at::mode_from_env(nullptr) == at::Mode::Off && at::mode_from_env("bogus") == at::Mode::Off,
          "unset or unknown BANZ_AUTOTUNE is off");
    check(at::mode_from_env("cache") == at::Mode::Cache && at::mode_from_env("calibrate") == at::Mode::Calibrate,
          "cache and calibrate modes parse");
}

// A record whose every knob holds `tag`, large enough (about 40 KiB) that unsynchronized writers interleave.
at::CacheRecord tagged_record(int64_t tag) {
    at::CacheRecord rec{"copy-key-concurrent", at::kCacheSchema, 1700000000, 12.5, {}};
    for (int k = 0; k < 2000; ++k) rec.values["k" + std::to_string(10000 + k)] = tag;
    return rec;
}

// True when `text` parses to one writer's whole record: all 2000 knobs present and holding the same tag.
bool whole_record(const std::string& text) {
    at::CacheRecord rec;
    std::string     err;
    if (!at::parse_cache(text, rec, &err) || rec.values.size() != 2000u) return false;
    const int64_t tag = rec.values.begin()->second;
    return std::all_of(rec.values.begin(), rec.values.end(), [tag](const auto& kv) { return kv.second == tag; });
}

std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// Eight writers publish to one cache path while a reader polls it: every write succeeds, every read sees one
// whole record (the old file or a new one, never a mix), and no temp file is left behind.
void test_concurrent_writers(const std::string& root) {
    const fs::path dir = fs::path(root) / "concurrent";
    fs::create_directories(dir);
    const std::string path = (dir / "cache.json").string();
    std::atomic<int>  failed_writes{0}, torn_reads{0}, reads{0};
    std::atomic<bool> done{false};
    std::thread reader([&] {
        while (!done.load()) {
            const std::string text = slurp(path);
            if (text.empty()) continue;
            ++reads;
            if (!whole_record(text)) ++torn_reads;
        }
    });
    std::vector<std::thread> writers;
    for (int w = 0; w < 8; ++w) {
        writers.emplace_back([&, w] {
            for (int i = 0; i < 60; ++i) {
                std::string err;
                if (!at::write_cache_file(path, tagged_record(w * 1000 + i), &err)) ++failed_writes;
            }
        });
    }
    for (auto& t : writers) t.join();
    done = true;
    reader.join();
    size_t leftovers = 0u;
    for (const auto& e : fs::directory_iterator(dir)) leftovers += e.path().filename() != "cache.json" ? 1u : 0u;
    std::printf("concurrent writers: %d failed writes, %d torn of %d reads, %zu leftover files\n", failed_writes.load(),
                torn_reads.load(), reads.load(), leftovers);
    check(failed_writes.load() == 0, "every concurrent cache write succeeds (a temp file per writer)");
    check(torn_reads.load() == 0 && reads.load() > 0, "a reader only ever sees one writer's whole record");
    check(whole_record(slurp(path)) && leftovers == 0u, "the last record is whole and no temp file is left");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "use: test_autotune_cache SCRATCH_DIR\n");
        return 2;
    }
    const std::string root = std::string(argv[1]) + "/autotune_cache_test";
    fs::remove_all(root);
    test_registry();
    test_gated_and_validate();
    test_pickers();
    test_calibrate();
    test_cache_roundtrip();
    test_resolve(root);
    test_forbidden_cache_is_refused(root);
    test_concurrent_writers(root);
    test_lever_args_and_env();
    std::printf("test_autotune_cache: %d checks, %d failed\n", g_checks, g_failed);
    std::printf(g_failed == 0 ? "test_autotune_cache: PASS\n" : "test_autotune_cache: FAIL\n");
    return g_failed == 0 ? 0 : 1;
}
