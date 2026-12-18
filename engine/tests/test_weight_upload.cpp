// Weight upload on CPU: synthetic packs placed byte-exactly in a simulated HBM, budget, sharding and manifest
// refusals, CRC32 and read-back failures, an FP4 (E2M1 codes + E8M0 scales) expert round trip, sidecars and
// prefix subsets, op_weight_vas, EP packs planned from their manifest and spec, a plan of every rank of every
// real pack, and a real pack round trip.
// Use: test_weight_upload <tree root> [real pack folder] [packs root]
#include "banz/layer_graph.hpp"
#include "banz/weight_upload.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace bw = banz::weights;
namespace fs = std::filesystem;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

struct PackTensor {
    std::string          name, dtype;
    std::vector<int64_t> shape, global;
    std::vector<uint8_t> data;
    std::string          mode    = "rep";
    int                  axis    = -1;
    int                  index   = -1; // shard_index; -1 leaves it out of the TOC
    bool                 bad_crc = false;
};

struct PackInfo {
    uint32_t toc_crc    = 0u;
    uint64_t data_bytes = 0u;
    uint64_t file_bytes = 0u;
    uint32_t count      = 0u;
};

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1u) / a * a;
}

std::string dims(const std::vector<int64_t>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); ++i) s += (i ? "," : "") + std::to_string(d[i]);
    return s + "]";
}

std::string hex32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return buf;
}

std::string toc_entry(const PackTensor& t, uint64_t off) {
    const uint32_t crc = ge::bnzw_crc32_update(0u, t.data.data(), t.data.size()) ^ (t.bad_crc ? 1u : 0u);
    return "{\"name\":\"" + t.name + "\",\"dtype\":\"" + t.dtype + "\",\"shape\":" + dims(t.shape) +
           ",\"global_shape\":" + dims(t.global.empty() ? t.shape : t.global) + ",\"offset\":" + std::to_string(off) +
           ",\"nbytes\":" + std::to_string(t.data.size()) + ",\"shard_mode\":\"" + t.mode +
           "\",\"shard_axis\":" + std::to_string(t.axis) +
           (t.index >= 0 ? ",\"shard_index\":" + std::to_string(t.index) : std::string()) +
           ",\"crc32\":\"" + hex32(crc) + "\"}";
}

std::string toc_json(const std::vector<PackTensor>& ts, const std::vector<uint64_t>& offs, uint32_t rank,
                     uint32_t world, bool ep) {
    std::string j = "{\"format\":\"bnzw\",\"version\":2,\"model_id\":\"b8-test\",\"rank\":" + std::to_string(rank) +
                    ",\"world_size\":" + std::to_string(world) + ",\"ep\":" + (ep ? "true" : "false") +
                    ",\"align_bytes\":256,\"tensors\":[";
    for (size_t i = 0; i < ts.size(); ++i) j += (i ? "," : "") + toc_entry(ts[i], offs[i]);
    return j + "]}";
}

ge::BnzwHeader pack_header(uint32_t rank, uint32_t world, size_t count, size_t toc_len, uint64_t end) {
    ge::BnzwHeader h{};
    std::memcpy(h.magic, ge::kBnzwMagic, 8);
    h.version      = 2u;
    h.rank         = rank;
    h.world_size   = world;
    h.align_bytes  = 256u;
    h.tensor_count = static_cast<uint32_t>(count);
    h.toc_offset   = 72u;
    h.toc_len      = toc_len;
    h.data_offset  = align_up(72u + toc_len, 256u);
    h.data_bytes   = align_up(end, 256u);
    return h;
}

// v2 pack: 64 B header, 8 B extension (TOC CRC32), JSON TOC, 256 B aligned tensor data.
PackInfo write_pack(const std::string& path, const std::vector<PackTensor>& ts, uint32_t rank = 0u,
                    uint32_t world = 1u, bool ep = false) {
    std::vector<uint64_t> offs;
    uint64_t              end = 0u;
    for (const auto& t : ts) {
        offs.push_back(align_up(end, 256u));
        end = offs.back() + t.data.size();
    }
    const std::string         toc = toc_json(ts, offs, rank, world, ep);
    const ge::BnzwHeader      h   = pack_header(rank, world, ts.size(), toc.size(), end);
    const ge::BnzwHeaderV2Ext ext{ge::bnzw_crc32_update(0u, reinterpret_cast<const uint8_t*>(toc.data()), toc.size()), 0u};
    std::vector<uint8_t> file(h.data_offset + h.data_bytes, 0u);
    std::memcpy(file.data(), &h, sizeof(h));
    std::memcpy(file.data() + 64, &ext, sizeof(ext));
    std::memcpy(file.data() + 72, toc.data(), toc.size());
    for (size_t i = 0; i < ts.size(); ++i) std::memcpy(file.data() + h.data_offset + offs[i], ts[i].data.data(), ts[i].data.size());
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    return {ext.toc_crc32, h.data_bytes, file.size(), h.tensor_count};
}

std::vector<uint8_t> random_bytes(size_t n, uint32_t seed) {
    std::mt19937         rng(seed);
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = static_cast<uint8_t>(rng());
    return v;
}

PackTensor tensor(const std::string& name, const std::string& dt, std::vector<int64_t> shape, size_t bytes,
                  uint32_t seed) {
    PackTensor t;
    t.name  = name;
    t.dtype = dt;
    t.shape = std::move(shape);
    t.data  = random_bytes(bytes, seed);
    return t;
}

std::vector<PackTensor> small_model() {
    return {tensor("model.embed_tokens.weight", "BF16", {300, 2}, 1200u, 1u),
            tensor("model.layers.0.input_layernorm.weight", "F32", {17}, 68u, 2u),
            tensor("model.layers.0.self_attn.q_proj.weight", "I8", {33, 5}, 165u, 3u),
            tensor("model.layers.1.mlp.down_proj.weight", "BF16", {64, 40}, 5120u, 4u)};
}

bw::PlanRequest request(const std::string& pack, uint32_t world = 1u, uint32_t rank = 0u) {
    bw::PlanRequest r;
    r.pack                  = pack;
    r.sharding.world_size   = world;
    r.sharding.rank         = rank;
    r.budget.capacity_bytes = 1ull << 30;
    r.budget.reserved_bytes = 1ull << 20;
    return r;
}

bool device_equals(const bw::SimulatedHbm& hbm, const ge::BnzwWeightMap& w, const PackTensor& t) {
    const ge::BnzwTensorView* v = w.find(t.name);
    const uint8_t*            d = v ? hbm.at(v->addr, t.data.size()) : nullptr;
    return d && v->nbytes == t.data.size() && std::memcmp(d, t.data.data(), t.data.size()) == 0;
}

bool upload(const bw::PlacementPlan& plan, bw::SimulatedHbm& hbm, bw::UploadReport& rep, std::string& err) {
    return bw::upload_rank(plan, hbm.ops(), true, rep, &err);
}

bool plan_refused(const bw::PlanRequest& req, const char* needle) {
    bw::PlacementPlan plan;
    std::string       err;
    const bool        refused = !bw::plan_rank_upload(req, plan, &err) && err.find(needle) != std::string::npos;
    if (!refused) std::printf("  expected a refusal naming '%s', got: %s\n", needle, err.c_str());
    return refused;
}

void test_byte_exact(const std::string& dir) {
    const auto ts = small_model();
    write_pack(dir + "/exact.bnzw", ts);
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(request(dir + "/exact.bnzw"), plan, &err), "plan: " + err);
    check(plan.spans.size() == 1u && plan.tensors.size() == 4u && plan.fits, "whole pack is one span");
    check(plan.tensors.size() == 4u && plan.tensors[2].hbm_offset == 1536u && plan.tensors[3].hbm_offset == 1792u &&
              plan.weights_bytes == 6912u,
          "offsets mirror the pack layout");
    bw::SimulatedHbm hbm(0x1000000000ull, 1ull << 30, 4096u, 3u);
    bw::UploadReport rep;
    check(upload(plan, hbm, rep, err), "upload: " + err);
    bool all = true;
    for (const auto& t : ts) all = all && device_equals(hbm, rep.weights, t);
    check(all, "every tensor byte-exact at its device view");
    check(rep.crc_verified == 4u && rep.read_back_verified == 1u && rep.chunks == 2u, "CRC and read-back counted");
    const auto* q = rep.weights.find("model.layers.0.self_attn.q_proj.weight");
    check(q && q->dtype == ge::BnzwDType::I8 && q->shape == std::vector<int64_t>{33, 5}, "view dtype and shape");
}

void test_budget_refusal(const std::string& dir) {
    bw::PlacementPlan plan;
    std::string       err;
    auto              req = request(dir + "/exact.bnzw");
    req.budget.capacity_bytes = 8192u; // weights 6912 B + 1 MiB reserved do not fit
    check(bw::plan_rank_upload(req, plan, &err) && !plan.fits, "over-budget plan is reported, not thrown");
    check(plan.peak_hbm_bytes == 6912u + (1u << 20), "peak HBM = weights + reserved");
    bw::SimulatedHbm hbm(0x1000000000ull, 1ull << 30, 4096u, 2u);
    bw::UploadReport rep;
    const bool ok = upload(plan, hbm, rep, err);
    check(!ok && err.find("budget") != std::string::npos && hbm.allocations() == 0u,
          "upload refuses before any allocation: " + err);
    ge::HbmBudgetBreakdown hb;
    hb.weights_bytes       = 100u;
    hb.kv_cache_bytes      = 7u;
    hb.activations_bytes   = 11u;
    hb.workspaces_bytes    = 13u;
    hb.recurrent_cow_bytes = 17u;
    hb.budget_limit_bytes  = 999u;
    const bw::HbmBudget b  = bw::budget_from_plan(hb);
    check(b.capacity_bytes == 999u && b.reserved_bytes == 48u, "budget_from_plan keeps the plan's non-weight HBM");
}

void test_sharding_refusals(const std::string& dir) {
    auto good   = tensor("model.layers.0.mlp.up_proj.weight", "BF16", {8, 16}, 256u, 5u);
    good.mode   = "shard";
    good.axis   = 0;
    good.global = {16, 16};
    auto bad    = good;
    bad.name    = "model.layers.0.mlp.gate_proj.weight";
    bad.global  = {24, 16};
    write_pack(dir + "/tp2_r1.bnzw", {good}, 1u, 2u);
    write_pack(dir + "/tp2_bad.bnzw", {good, bad}, 1u, 2u);
    write_pack(dir + "/ep.bnzw", {good}, 1u, 2u, true);
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(request(dir + "/tp2_r1.bnzw", 2u, 1u), plan, &err), "TP2 rank 1 plans: " + err);
    check(plan_refused(request(dir + "/tp2_r1.bnzw", 4u, 1u), "TP"), "pack world 2 refused for TP4");
    check(plan_refused(request(dir + "/tp2_r1.bnzw", 2u, 0u), "rank"), "rank 1 pack refused for rank 0");
    check(plan_refused(request(dir + "/tp2_bad.bnzw", 2u, 1u), "gate_proj"), "bad shard shape named");
    check(plan_refused(request(dir + "/ep.bnzw", 2u, 1u), "EP"), "EP pack refused when the spec has no EP");
    auto ep_req             = request(dir + "/ep.bnzw", 2u, 1u);
    ep_req.sharding.ep_mode = "tp_sharded_experts";
    check(plan_refused(ep_req, "ep_local_experts"), "EP pack refused when the spec slices experts by TP");
    ep_req.sharding.ep_mode = "ep_local_experts";
    check(bw::plan_rank_upload(ep_req, plan, &err), "EP pack accepted when the spec places experts per rank: " + err);
}

PackTensor expert(const std::string& name, std::vector<int64_t> shape, std::vector<int64_t> global, int index,
                  uint32_t seed) {
    size_t bytes = 2u;
    for (const int64_t d : shape) bytes *= static_cast<size_t>(d);
    PackTensor t = tensor(name, "BF16", std::move(shape), bytes, seed);
    t.global     = std::move(global);
    t.mode       = "ep";
    t.axis       = 0;
    t.index      = index;
    return t;
}

bw::PlanRequest ep_request(const std::string& pack, const char* ep_mode) {
    auto r                      = request(pack, 4u, 1u);
    r.sharding.ep_mode          = ep_mode;
    r.sharding.n_routed_experts = 8u;
    return r;
}

struct EpCase {
    const char*             file;
    std::vector<PackTensor> tensors;
    const char*             needle;
    const char*             what;
};

// ep_local_experts puts global expert e on rank e % TP (LayerGraph::bind_weights binds experts.<e> there, whole);
// every expert slice of an EP pack must follow it. Rank 1 of TP4 with 8 experts holds experts 1 and 5.
void test_ep_expert_mapping(const std::string& dir) {
    const std::string L   = "model.layers.0.mlp.experts.";
    const auto        per = [&](int e, int index) {
        return expert(L + std::to_string(e) + ".w1.weight", {4, 8}, {4, 8}, index, static_cast<uint32_t>(e));
    };
    const auto stacked = [&](int64_t local, int64_t global) {
        return expert(L + "gate_up_proj", {local, 4, 8}, {global, 4, 8}, 1, 99u);
    };
    write_pack(dir + "/ep_good.bnzw", {per(1, 1), per(5, 1), stacked(2, 8)}, 1u, 4u, true);
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(ep_request(dir + "/ep_good.bnzw", "ep_local_experts"), plan, &err),
          "modular EP pack (experts 1 and 5 on rank 1 of TP4) plans: " + err);
    const EpCase bad[] = {
        {"ep_interval", {per(2, 1), per(3, 1)}, "experts.2.", "a contiguous interval (experts 2 and 3 on rank 1)"},
        {"ep_local_names", {per(0, 1), per(1, 1)}, "experts.0.", "rank-local expert names (the EP4 repack layout)"},
        {"ep_index", {per(1, 0)}, "shard_index", "a shard_index of another rank"},
        {"ep_past_count", {per(9, 1)}, "experts.9.", "an expert id past n_routed_experts"},
        {"ep_stacked_count", {stacked(3, 8)}, "gate_up_proj", "a stacked expert count of an interval"},
        {"ep_stacked_global", {stacked(2, 6)}, "gate_up_proj", "a stacked global count that is not the spec's"},
        {"ep_sliced", {expert(L + "5.w1.weight", {2, 8}, {4, 8}, 1, 5u)}, "experts.5.", "a TP-sliced expert"},
    };
    for (const auto& b : bad) {
        write_pack(dir + "/" + b.file + ".bnzw", b.tensors, 1u, 4u, true);
        check(plan_refused(ep_request(dir + "/" + b.file + ".bnzw", "ep_local_experts"), b.needle),
              std::string("EP pack with a wrong expert mapping refused: ") + b.what);
    }
    auto sliced   = tensor(L + "1.w1.weight", "BF16", {1, 8}, 16u, 7u);
    sliced.mode   = "shard";
    sliced.axis   = 0;
    sliced.global = {4, 8};
    write_pack(dir + "/tp_experts.bnzw", {sliced}, 1u, 4u, false);
    check(plan_refused(ep_request(dir + "/tp_experts.bnzw", "ep_local_experts"), "experts.1."),
          "TP-sliced experts refused when the spec places whole experts per rank");
}

bw::PlacementPlan plan_of(const bw::PlanRequest& req) {
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(req, plan, &err), "plan " + req.pack + ": " + err);
    return plan;
}

bool all_exact(const bw::SimulatedHbm& hbm, const bw::UploadReport& rep) {
    bool all = !rep.weights.by_name.empty();
    for (const auto& t : small_model()) all = all && device_equals(hbm, rep.weights, t);
    return all;
}

// A PDMA wait that times out leaves its copies in flight: the region and the staging slots stay held until the
// copies are confirmed (here they land late), and nothing else is placed on that range meanwhile.
void test_dma_timeout_holds_region(const std::string& dir) {
    const bw::PlacementPlan plan = plan_of(request(dir + "/exact.bnzw"));
    const uint64_t          base = 0x1000000000ull;
    bw::SimulatedHbm        hbm(base, 1ull << 30, 4096u, 2u);
    bw::UploadReport        rep, again;
    std::string             err;
    hbm.time_out_waits(1u);
    check(!upload(plan, hbm, rep, err) && err.find("timed out") != std::string::npos && rep.held_va == base &&
              hbm.live_allocations() == 1u && hbm.at(base, plan.weights_bytes) != nullptr,
          "a timed-out PDMA keeps its region allocated and reports it held: " + err);
    check(!upload(plan, hbm, again, err) && err.find("staging slot") != std::string::npos && hbm.live_allocations() == 1u,
          "an upload while the copies are unconfirmed refuses the held staging slots: " + err);
    const bw::DmaOps ops = hbm.ops();
    uint64_t         va  = 0u;
    check(ops.alloc(4096u, va, &err) && va >= base + plan.weights_bytes, "a new allocation never lands on the held range");
    ops.release(va);
    hbm.complete_in_flight();
    check(hbm.stray_copies() == 0u && hbm.live_allocations() == 0u,
          "the late copies land inside the held region, which is freed once they are confirmed");
    check(upload(plan, hbm, again, err) && again.region_va == base && all_exact(hbm, again),
          "after the late completion the range and the slots are reused byte-exact: " + err);
    bw::SimulatedHbm one(base, 1ull << 30, 4096u, 1u);
    one.time_out_waits(2u);
    check(!upload(plan, one, rep, err) && rep.held_va == base && one.live_allocations() == 1u,
          "a timeout while recycling the only staging slot holds the region too (no retry, no release): " + err);
    one.complete_in_flight();
    check(one.stray_copies() == 0u && one.live_allocations() == 0u, "the recycled slot's late copy lands in its region");
}

// A confirmed abort stops the queued copies: the region is freed at once and nothing lands later.
void test_dma_timeout_abort(const std::string& dir) {
    const bw::PlacementPlan plan = plan_of(request(dir + "/exact.bnzw"));
    bw::SimulatedHbm        hbm(0x1000000000ull, 1ull << 30, 4096u, 2u);
    bw::UploadReport        rep;
    std::string             err;
    hbm.time_out_waits(1u);
    hbm.confirm_aborts(true);
    check(!upload(plan, hbm, rep, err) && rep.held_va == 0u && hbm.live_allocations() == 0u,
          "a confirmed abort frees the region at once: " + err);
    hbm.complete_in_flight();
    check(hbm.stray_copies() == 0u, "aborted copies never land");
    check(upload(plan, hbm, rep, err) && all_exact(hbm, rep), "the slots are free again after the abort: " + err);
}

// Sidecar rows whose element math wraps 64 bits (offset + numel, the shape product, a dim past INT64_MAX) are
// refused by name, never placed at a wrapped offset.
void test_sidecar_overflow(const std::string& dir) {
    const std::string sc = dir + "/vision_wrap";
    fs::create_directories(sc);
    const auto blob = random_bytes(216u, 9u);
    std::ofstream(sc + "/weights.bf16", std::ios::binary).write(reinterpret_cast<const char*>(blob.data()), 216);
    auto req         = request(dir + "/exact.bnzw");
    req.sidecar_dirs = {sc};
    const std::pair<const char*, const char*> rows[] = {
        {"vision.wrap_offset", "vision.wrap_offset\t9223372036854775808\t12\t12\n"}, // (off + numel) * 2 wraps to 24
        {"vision.wrap_shape", "vision.wrap_shape\t0\t0\t4294967296,4294967296\n"},   // the shape product wraps to 0
        {"vision.huge_dim", "vision.huge_dim\t0\t0\t9223372036854775808,0\n"},       // a dim past INT64_MAX
    };
    for (const auto& [name, row] : rows) {
        std::ofstream(sc + "/manifest.tsv") << "vision.norm.weight\t96\t12\t12\n" << row;
        check(plan_refused(req, name), std::string("sidecar row with wrapping element math refused: ") + name);
    }
}

// The fit check and budget_from_plan saturate instead of wrapping: a peak past 2^64 does not fit.
void test_fit_check_saturates(const std::string& dir) {
    auto req                  = request(dir + "/exact.bnzw");
    req.budget.reserved_bytes = UINT64_MAX - 100u; // weights 6912 B + this wraps to 6811 B in 64 bits
    const bw::PlacementPlan plan = plan_of(req);
    check(!plan.fits && plan.peak_hbm_bytes == UINT64_MAX, "a reserved size that wraps the peak does not fit");
    ge::HbmBudgetBreakdown hb;
    hb.kv_cache_bytes     = UINT64_MAX;
    hb.activations_bytes  = 2u;
    hb.budget_limit_bytes = 1ull << 30;
    check(bw::budget_from_plan(hb).reserved_bytes == UINT64_MAX, "budget_from_plan saturates instead of wrapping");
}

struct ViewCase {
    const char*                             what;
    std::function<void(bw::PlacementPlan&)> edit;
    const char*                             needle;
};

// upload_rank checks every view of a caller's plan against its span and the region before it allocates.
void test_plan_views_checked(const std::string& dir) {
    const std::string sc = dir + "/views_sidecar";
    fs::create_directories(sc);
    const auto blob = random_bytes(216u, 3u);
    std::ofstream(sc + "/weights.bf16", std::ios::binary).write(reinterpret_cast<const char*>(blob.data()), 216);
    std::ofstream(sc + "/manifest.tsv") << "vision.patch_embed.weight\t0\t96\t8,12\nvision.norm.weight\t96\t12\t12\n";
    auto req         = request(dir + "/exact.bnzw");
    req.sidecar_dirs = {sc};
    const bw::PlacementPlan good = plan_of(req);
    const auto last = [](bw::PlacementPlan& p) -> bw::TensorPlacement& { return p.tensors.back(); };
    const ViewCase cases[] = {
        {"a sidecar view past its span", [&](auto& p) { last(p).bytes += 4096u; }, "vision.norm.weight"},
        {"a wrapping view", [&](auto& p) { last(p).hbm_offset = UINT64_MAX - 8u; }, "vision.norm.weight"},
        {"a view in no span", [](auto& p) { p.tensors[3].hbm_offset = p.weights_bytes + 256u; }, "down_proj"},
        {"a region smaller than its spans", [](auto& p) { p.weights_bytes = 4096u; }, "region"},
        {"an unaligned region", [](auto& p) { p.weights_bytes += 1u; }, "256 B aligned"},
        {"overlapping spans", [](auto& p) { p.spans.insert(p.spans.begin(), p.spans.front()); }, "overlap"},
    };
    for (const auto& c : cases) {
        bw::PlacementPlan plan = good;
        c.edit(plan);
        bw::SimulatedHbm hbm(0x7000000000ull, 1ull << 30, 4096u, 2u);
        bw::UploadReport rep;
        std::string      err;
        check(!upload(plan, hbm, rep, err) && err.find(c.needle) != std::string::npos && hbm.allocations() == 0u,
              std::string("upload refuses ") + c.what + " before allocating: " + err);
    }
}

void write_manifest(const std::string& dir, const PackInfo& p, const std::string& file, uint32_t crc) {
    std::ofstream(dir + "/manifest.json")
        << "{\n \"format\": \"bnzw\", \"world_size\": 1, \"ep\": false, \"model_id\": \"b8-test\",\n"
           " \"config\": {\"nested\": [1, {\"a\": \"x\\\"y\"}], \"eps\": 1e-06, \"neg\": -3},\n"
           " \"ranks\": [ {\"rank\": 0, \"file\": \"" + file + "\", \"file_bytes\": " + std::to_string(p.file_bytes) +
               ", \"toc_crc32\": \"" + hex32(crc) + "\", \"data_bytes\": " + std::to_string(p.data_bytes) +
               ", \"tensor_count\": " + std::to_string(p.count) + "} ]\n}\n";
}

void test_manifest(const std::string& dir) {
    const std::string m = dir + "/m", s = dir + "/m_stale";
    fs::create_directories(m);
    fs::create_directories(s);
    const PackInfo p = write_pack(m + "/pack_r0.bnzw", small_model());
    write_manifest(m, p, "pack_r0.bnzw", p.toc_crc);
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(request(m), plan, &err) && fs::path(plan.pack_file).filename() == "pack_r0.bnzw",
          "pack folder resolves the rank file from manifest.json: " + err);
    bw::PackManifest man;
    check(bw::read_pack_manifest(m, man, &err) && man.world_size == 1u && man.ranks.size() == 1u &&
              man.ranks[0].toc_crc32 == p.toc_crc && man.model_id == "b8-test",
          "manifest fields read past nested config: " + err);
    write_pack(s + "/pack_r0.bnzw", small_model());
    write_manifest(s, p, "pack_r0.bnzw", p.toc_crc ^ 0x10u);
    check(plan_refused(request(s), "toc_crc32"), "stale rank file refused by manifest TOC CRC32");
    check(plan_refused(request(s + "/pack_r0.bnzw"), "toc_crc32"), "a .bnzw path is checked against its manifest");
    check(plan_refused(request(m, 1u, 3u), "rank 3"), "missing rank entry refused");
}

void test_crc_and_read_back(const std::string& dir) {
    auto ts       = small_model();
    ts[2].bad_crc = true;
    write_pack(dir + "/badcrc.bnzw", ts);
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(request(dir + "/badcrc.bnzw"), plan, &err), "plan corrupt pack: " + err);
    bw::SimulatedHbm hbm(0x1000000000ull, 1ull << 30, 4096u, 2u);
    bw::UploadReport rep;
    check(!upload(plan, hbm, rep, err) && err.find("q_proj") != std::string::npos, "pack CRC32 mismatch named");
    check(hbm.at(0x1000000000ull, 1u) == nullptr, "failed upload releases its region");
    check(bw::plan_rank_upload(request(dir + "/exact.bnzw"), plan, &err), "plan good pack");
    bw::SimulatedHbm flaky(0x1000000000ull, 1ull << 30, 4096u, 2u);
    flaky.corrupt_after_copy(0x1000000000ull + 700u);
    check(!upload(plan, flaky, rep, err) && err.find("read-back") != std::string::npos, "device CRC32 mismatch");
}

float e2m1(uint8_t code) {
    static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (code & 8u) ? -kMag[code & 7u] : kMag[code & 7u];
}

float fp4_value(const uint8_t* packed, const uint8_t* scales, int i) {
    const uint8_t code = static_cast<uint8_t>((packed[i / 2] >> ((i & 1) * 4)) & 15u);
    return e2m1(code) * std::ldexp(1.0f, static_cast<int>(scales[i / 32]) - 127);
}

// FP4 experts as banz_pack.py stores them: I8 [out, in/2] (low nibble = even element), F8_E8M0 [out, in/32].
void test_fp4_round_trip(const std::string& dir) {
    const int            out = 64, in = 128;
    std::mt19937         rng(7u);
    std::vector<uint8_t> packed(out * in / 2), scales(out * in / 32);
    for (auto& p : packed) p = static_cast<uint8_t>(rng());
    for (auto& s : scales) s = static_cast<uint8_t>(120u + rng() % 12u);
    PackTensor w = tensor("model.layers.3.mlp.experts.7.w1.weight", "I8", {out, in / 2}, 0u, 0u);
    PackTensor s = tensor("model.layers.3.mlp.experts.7.w1.scale", "F8_E8M0", {out, in / 32}, 0u, 0u);
    w.data       = packed;
    s.data       = scales;
    write_pack(dir + "/fp4.bnzw", {w, s});
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(request(dir + "/fp4.bnzw"), plan, &err), "FP4 pack with F8_E8M0 plans: " + err);
    bw::SimulatedHbm hbm(0x2000000000ull, 1ull << 30, 1024u, 2u);
    bw::UploadReport rep;
    check(upload(plan, hbm, rep, err), "FP4 upload: " + err);
    const auto*    wv = rep.weights.find(w.name);
    const auto*    sv = rep.weights.find(s.name);
    const uint8_t* dw = wv ? hbm.at(wv->addr, packed.size()) : nullptr;
    const uint8_t* ds = sv ? hbm.at(sv->addr, scales.size()) : nullptr;
    bool same = dw && ds && sv->dtype == ge::BnzwDType::F8_E8M0 && sv->nbytes == scales.size();
    for (int i = 0; same && i < out * in; ++i) same = fp4_value(dw, ds, i) == fp4_value(packed.data(), scales.data(), i);
    check(same, "FP4 expert values decode identically from device bytes (E2M1 x E8M0)");
}

void test_sidecar_and_prefix(const std::string& dir) {
    fs::create_directories(dir + "/vision");
    const auto blob = random_bytes(216u, 9u);
    std::ofstream(dir + "/vision/weights.bf16", std::ios::binary).write(reinterpret_cast<const char*>(blob.data()), 216);
    std::ofstream(dir + "/vision/manifest.tsv") << "vision.patch_embed.weight\t0\t96\t8,12\nvision.norm.weight\t96\t12\t12\n";
    auto req         = request(dir + "/exact.bnzw");
    req.sidecar_dirs = {dir + "/vision"};
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(req, plan, &err) && plan.spans.size() == 2u && plan.weights_bytes == 6912u + 256u,
          "sidecar planned after the pack: " + err);
    bw::SimulatedHbm hbm(0x3000000000ull, 1ull << 30, 4096u, 2u);
    bw::UploadReport rep;
    check(upload(plan, hbm, rep, err) && rep.read_back_verified == 2u, "sidecar upload: " + err);
    const auto*    nv = rep.weights.find("vision.norm.weight");
    const uint8_t* d  = nv ? hbm.at(nv->addr, 24u) : nullptr;
    check(d && std::memcmp(d, blob.data() + 192, 24) == 0 && nv->shape == std::vector<int64_t>{12} &&
              nv->dtype == ge::BnzwDType::BF16,
          "sidecar tensor bytes, shape and dtype");
    std::ofstream(dir + "/vision/manifest.tsv", std::ios::app) << "vision.too_far\t100\t64\t64\n";
    check(plan_refused(req, "vision.too_far"), "sidecar row past the end of weights.bf16 refused");
    auto sub          = request(dir + "/exact.bnzw");
    sub.only_prefixes = {"model.layers.0.", "model.layers.1."};
    check(bw::plan_rank_upload(sub, plan, &err) && plan.tensors.size() == 3u && plan.weights_bytes == 6912u - 1280u,
          "prefix subset drops the skipped slots: " + err);
    bw::UploadReport rep2;
    bw::SimulatedHbm hbm2(0x4000000000ull, 1ull << 30, 512u, 2u);
    bool all = upload(plan, hbm2, rep2, err);
    for (const auto& t : small_model()) all = all && (t.name.rfind("model.embed", 0) == 0 || device_equals(hbm2, rep2.weights, t));
    check(all && rep2.weights.find("model.embed_tokens.weight") == nullptr, "subset bytes exact, others skipped");
}

void add_binding(ge::WeightBindingTable& t, uint32_t node, int32_t layer, const char* op, const char* slot, uint64_t va) {
    ge::WeightSlotBinding b;
    b.node_id     = node;
    b.layer_id    = layer;
    b.op_name     = op;
    b.slot_role   = slot;
    b.view.addr   = va;
    b.view.nbytes = 64u;
    t.bindings.push_back(b);
}

void test_op_weight_vas() {
    ge::WeightBindingTable t;
    add_binding(t, 1u, 3, "attn_qkv_proj", "weight", 0x1000u);
    add_binding(t, 2u, -1, "embedding_lookup", "weight", 0x2000u);
    add_binding(t, 3u, 3, "moe_shared_gate_up", "w_gate", 0x3000u);
    add_binding(t, 3u, 3, "moe_shared_gate_up", "w_up", 0x4000u);
    add_binding(t, 4u, 5, "attn_o_proj", "bias", 0x5000u);
    add_binding(t, 4u, 5, "attn_o_proj", "weight", 0x6000u);
    const auto m = bw::op_weight_vas(t);
    check(m.size() == 4u && m.at("L3.attn_qkv_proj") == 0x1000u && m.at("embedding_lookup") == 0x2000u,
          "layer ops scoped L<id>.<op>, prologue ops by name");
    check(m.at("L3.moe_shared_gate_up") == 0x3000u && m.at("L5.attn_o_proj") == 0x6000u,
          "weight slot preferred, else the first bound slot");
}

// True when the rank file's own TOC CRC32 really differs from what manifest.json records for it.
bool manifest_is_stale(const fs::path& dir, const bw::PackRankFile& r) {
    ge::BnzwLoader L;
    std::string    e;
    return r.has_toc_crc32 && L.open((dir / r.file).string(), true, &e) && L.manifest().has_toc_crc32 &&
           L.manifest().toc_crc32 != r.toc_crc32;
}

void check_real_plan(const fs::path& dir, const bw::PackRankFile& r, bool ok, const std::string& err) {
    const std::string what = dir.filename().string() + " rank " + std::to_string(r.rank);
    if (ok || err.find("toc_crc32") == std::string::npos || !manifest_is_stale(dir, r)) {
        check(ok, what + ": " + err);
        return;
    }
    if (r.rank == 0u) std::printf("FINDING: %s manifest.json is stale (its toc_crc32 is not %s's): refused as designed\n",
                                  dir.filename().c_str(), r.file.c_str());
}

// The spec a pack was built from: manifest model_spec (absolute, or relative to the tree), else the tree's
// models/<same file name>. False when none loads.
bool load_pack_spec(const std::string& tree, const std::string& model_spec, ge::ModelGraphSpec& spec) {
    if (model_spec.empty()) return false;
    const fs::path given(model_spec);
    const fs::path tries[] = {given.is_absolute() ? given : fs::path(tree) / given,
                              fs::path(tree) / "models" / given.filename()};
    std::string err;
    for (const auto& p : tries) {
        if (fs::is_regular_file(p) && ge::ModelGraphSpec::load_file(p.string(), spec, &err)) return true;
    }
    return false;
}

// The sharding a runner uses for an EP pack, from its manifest.json: "ep" sets ep_local_experts, then the spec it
// names (model_spec) gives the ep_mode and expert count, so the per-expert mapping is checked for real.
void apply_pack_spec(const std::string& tree, const bw::PackManifest& man, bw::ShardingRules& s) {
    if (!man.ep) return;
    s.ep_mode = "ep_local_experts";
    ge::ModelGraphSpec spec;
    const bool         loaded = load_pack_spec(tree, man.model_spec, spec);
    check(loaded && spec.ffn.moe.n_routed_experts > 0u,
          "EP pack " + man.dir + " names a loadable spec with routed experts: '" + man.model_spec + "'");
    if (!loaded) return;
    s.ep_mode          = spec.sharding.ep_mode;
    s.n_routed_experts = spec.ffn.moe.n_routed_experts;
}

// Plans every rank of every pack under the packs root (TOC only): sharding checks pass on real packs, a stale
// manifest.json is refused, and the peak HBM per rank is reported against the default usable HBM.
void test_plan_real_packs(const std::string& tree, const std::string& root) {
    if (!fs::is_directory(root)) {
        std::printf("NOT-VERIFIED: no packs root '%s'\n", root.c_str());
        check(false, "packs root present");
        return;
    }
    const uint64_t cap = ge::kGaudi2UsableHbmBytes;
    for (const auto& d : fs::directory_iterator(root)) {
        bw::PackManifest man;
        std::string      err;
        if (!fs::exists(d.path() / "manifest.json")) continue;
        check(bw::read_pack_manifest(d.path().string(), man, &err), "manifest " + d.path().string() + ": " + err);
        for (const auto& r : man.ranks) {
            auto req                  = request(d.path().string(), man.world_size, r.rank);
            req.budget.capacity_bytes = cap;
            req.budget.reserved_bytes = 0u;
            apply_pack_spec(tree, man, req.sharding);
            bw::PlacementPlan plan;
            const bool        ok = bw::plan_rank_upload(req, plan, &err);
            check_real_plan(d.path(), r, ok, err);
            if (ok && r.rank == 0u) {
                std::printf("plan %-28s %s%s\n", d.path().filename().c_str(), bw::format_budget(plan).c_str(),
                            man.ep ? (", EP " + req.sharding.ep_mode + " over " +
                                      std::to_string(req.sharding.n_routed_experts) + " experts").c_str() : "");
            }
        }
    }
}

struct RoundTrip {
    bool        ok = false;
    std::string err;
};

// The PlanRequest a runner makes for one rank of a pack folder: TP from manifest.json and, for an EP pack, the
// ep_mode and expert count of the spec it names (apply_pack_spec). False (err set) when the manifest does not read.
bool pack_request(const std::string& tree, const std::string& pack, uint32_t rank, bw::PlanRequest& req,
                  std::string* err) {
    bw::PackManifest man;
    if (!bw::read_pack_manifest(pack, man, err)) return false;
    req                       = request(pack, man.world_size, rank);
    req.budget.capacity_bytes = 96ull << 30;
    apply_pack_spec(tree, man, req.sharding);
    return true;
}

// Plans and uploads one rank of a pack folder into simulated HBM with the request pack_request makes.
RoundTrip round_trip_pack(const std::string& tree, const std::string& pack, uint32_t rank, const std::string& label) {
    RoundTrip         out;
    bw::PlanRequest   req;
    bw::PlacementPlan plan;
    if (!pack_request(tree, pack, rank, req, &out.err) || !bw::plan_rank_upload(req, plan, &out.err)) return out;
    bw::SimulatedHbm hbm(0x5000000000ull, plan.weights_bytes + (1u << 20), 64ull << 20, 3u);
    bw::UploadReport rep;
    const bool       ok = upload(plan, hbm, rep, out.err);
    const auto&      s  = req.sharding;
    const std::string ep =
        s.ep_mode == "ep_local_experts" ? " (EP " + s.ep_mode + ", " + std::to_string(s.n_routed_experts) + " experts)" : "";
    std::printf("%s %s rank %u%s: %zu tensors, %.2f GiB in %u chunks, %.1f s, CRC32 %u, read-back spans %u: %s\n",
                label.c_str(), fs::path(plan.pack_file).filename().c_str(), rank, ep.c_str(), plan.tensors.size(),
                double(rep.bytes_copied) / double(1ull << 30), rep.chunks, rep.seconds, rep.crc_verified,
                rep.read_back_verified, ok ? "ok" : out.err.c_str());
    out.ok = ok && rep.crc_verified == plan.tensors.size() && rep.read_back_verified == plan.spans.size();
    return out;
}

void test_real_pack(const std::string& tree, const std::string& pack) {
    if (!fs::is_directory(pack)) {
        std::printf("NOT-VERIFIED: real pack round trip (no pack folder at '%s')\n", pack.c_str());
        check(false, "real pack present");
        return;
    }
    const RoundTrip rt = round_trip_pack(tree, pack, 0u, "real pack");
    check(rt.ok, "real pack " + pack + " rank 0: every tensor CRC32 and every span read back " + rt.err);
}

struct EpSpec {
    std::string path;
    uint32_t    experts = 0u;
};

// The first spec in <tree>/models (sorted by name) that places whole experts per rank (ep_local_experts).
EpSpec find_ep_spec(const std::string& tree) {
    std::vector<fs::path> files;
    std::error_code       ec;
    for (const auto& e : fs::directory_iterator(fs::path(tree) / "models", ec)) {
        if (e.is_regular_file() && e.path().extension() == ".json") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        ge::ModelGraphSpec spec;
        std::string        err;
        if (ge::ModelGraphSpec::load_file(f.string(), spec, &err) && spec.sharding.ep_mode == "ep_local_experts" &&
            spec.ffn.moe.n_routed_experts >= 8u) {
            return {f.string(), spec.ffn.moe.n_routed_experts};
        }
    }
    return {};
}

std::string rank_json(uint32_t rank, const std::string& file, const PackInfo& p) {
    return "{\"rank\": " + std::to_string(rank) + ", \"file\": \"" + file + "\", \"file_bytes\": " +
           std::to_string(p.file_bytes) + ", \"toc_crc32\": \"" + hex32(p.toc_crc) + "\", \"data_bytes\": " +
           std::to_string(p.data_bytes) + ", \"tensor_count\": " + std::to_string(p.count) + "}";
}

// A TP4 EP pack folder as banz_pack.py --ep writes it for `spec`: on rank r the whole experts r and r + 4 (global
// ids), a stacked slice of experts r, r + 4, ... ([count, 2, 4] of [E, 2, 4]) and a replicated norm, with a
// manifest.json saying "ep": true and naming the spec. `skew` adds experts to rank 1's stacked slice.
void write_ep_pack(const std::string& dir, const EpSpec& spec, int64_t skew = 0) {
    fs::create_directories(dir);
    const std::string L     = "model.layers.0.mlp.experts.";
    const auto        whole = [&](uint32_t e, uint32_t r) {
        return expert(L + std::to_string(e) + ".w1.weight", {2, 4}, {2, 4}, int(r), e);
    };
    std::string       ranks;
    for (uint32_t r = 0u; r < 4u; ++r) {
        const int64_t                 count = (spec.experts - r + 3u) / 4u + (r == 1u ? skew : 0);
        const std::vector<PackTensor> ts    = {tensor("model.norm.weight", "BF16", {8}, 16u, 70u + r), whole(r, r),
                                               whole(r + 4u, r),
                                               expert(L + "gate_up_proj", {count, 2, 4}, {int64_t{spec.experts}, 2, 4},
                                                      int(r), 100u + r)};
        const std::string file = "rank" + std::to_string(r) + ".bnzw";
        ranks += (r != 0u ? ", " : "") + rank_json(r, file, write_pack(dir + "/" + file, ts, r, 4u, true));
    }
    std::ofstream(dir + "/manifest.json") << "{\"format\": \"bnzw\", \"world_size\": 4, \"ep\": true, \"model_id\": "
                                             "\"ep-fixture\", \"model_spec\": \"" + spec.path + "\", \"ranks\": [" + ranks + "]}\n";
}

// B4 12-16: B8's real-pack round trip planned without an ep_mode, so it refused every EP pack. The round trip
// now takes the sharding from the pack's manifest.json and the spec it names, as a runner does.
void test_ep_pack_manifest(const std::string& tree, const std::string& dir) {
    const EpSpec spec = find_ep_spec(tree);
    if (spec.path.empty()) {
        check(false, "an ep_local_experts spec in " + tree + "/models for the EP fixture");
        return;
    }
    const std::string pack = dir + "/ep_pack";
    write_ep_pack(pack, spec);
    bw::PlacementPlan plan;
    std::string       err;
    check(!bw::plan_rank_upload(request(pack, 4u, 1u), plan, &err) && err.find("ep_local_experts") != std::string::npos,
          "an EP pack planned without an ep_mode (the old real-pack path) is refused: " + err);
    const RoundTrip good = round_trip_pack(tree, pack, 1u, "EP fixture");
    check(good.ok, "the EP fixture plans with its manifest's spec (" + fs::path(spec.path).filename().string() + ", " +
                       std::to_string(spec.experts) + " experts) and round-trips byte-exact " + good.err);
    write_ep_pack(dir + "/ep_pack_skewed", spec, 1);
    const RoundTrip bad = round_trip_pack(tree, dir + "/ep_pack_skewed", 1u, "EP fixture, skewed");
    check(!bad.ok && bad.err.find("stacks") != std::string::npos,
          "the manifest's expert count is applied: a stacked slice one expert too long is refused: " + bad.err);
}

std::vector<uint8_t> file_bytes(const std::string& path, uint64_t off, uint64_t n) {
    std::vector<uint8_t> v(static_cast<size_t>(n));
    std::ifstream        f(path, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(off));
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n));
    return v;
}

// A real vision sidecar (B6b's ViT weights.bf16 + manifest.tsv) streamed alone: every row placed, the last
// rows byte-exact on the device.
void test_real_sidecar(const std::string& tree, const std::string& pack, const std::string& vision) {
    if (!fs::is_directory(vision) || !fs::is_directory(pack)) {
        std::printf("NOT-VERIFIED: real sidecar (no folder at '%s')\n", vision.c_str());
        check(false, "real sidecar present");
        return;
    }
    bw::PlanRequest   req;
    bw::PlacementPlan plan;
    std::string       err;
    bool              planned = pack_request(tree, pack, 0u, req, &err);
    req.only_prefixes         = {"no.pack.tensor."};
    req.sidecar_dirs          = {vision};
    planned = planned && bw::plan_rank_upload(req, plan, &err) && plan.spans.size() == 1u && plan.tensors.size() > 300u;
    check(planned, "real sidecar plans: " + err);
    if (!planned) return;
    bw::SimulatedHbm hbm(0x6000000000ull, plan.weights_bytes + (1u << 20), 64ull << 20, 2u);
    bw::UploadReport rep;
    const bool       uploaded = upload(plan, hbm, rep, err) && rep.read_back_verified == 1u;
    check(uploaded, "real sidecar upload: " + err);
    bool same = !plan.tensors.empty();
    for (size_t k = plan.tensors.size() - std::min<size_t>(plan.tensors.size(), 3u); same && k < plan.tensors.size(); ++k) {
        const auto&    t = plan.tensors[k];
        const auto*    v = rep.weights.find(t.name);
        const uint8_t* d = v ? hbm.at(v->addr, t.bytes) : nullptr;
        const uint64_t at_file = plan.spans[0].file_offset + (t.hbm_offset - plan.spans[0].hbm_offset);
        same = d && std::memcmp(d, file_bytes(plan.spans[0].file, at_file, t.bytes).data(), t.bytes) == 0;
    }
    std::printf("real sidecar %s: %zu tensors, %.2f GiB, read-back spans %u\n", vision.c_str(), plan.tensors.size(),
                double(rep.bytes_copied) / double(1ull << 30), rep.read_back_verified);
    check(same, "real sidecar tensors byte-exact against weights.bf16");
}

} // namespace

int main(int argc, char** argv) {
    // The test writes and deletes pack files, so it needs a throwaway folder of its own (CTest sets one in the build
    // tree); deriving it from the source tree wrote outside it (<root>/../build).
    const char* scratch = std::getenv("BANZ_TEST_SCRATCH");
    if (scratch == nullptr || *scratch == '\0') {
        std::fprintf(stderr, "test_weight_upload: set BANZ_TEST_SCRATCH to a throwaway folder for its pack files\n");
        return 2;
    }
    const std::string dir  = std::string(scratch) + "/weight_upload_tmp";
    const std::string tree = argc > 1 ? argv[1] : ".";
    fs::remove_all(dir);
    fs::create_directories(dir);
    test_byte_exact(dir);
    test_budget_refusal(dir);
    test_sharding_refusals(dir);
    test_ep_expert_mapping(dir);
    test_ep_pack_manifest(tree, dir);
    test_manifest(dir);
    test_crc_and_read_back(dir);
    test_dma_timeout_holds_region(dir);
    test_dma_timeout_abort(dir);
    test_fp4_round_trip(dir);
    test_sidecar_and_prefix(dir);
    test_sidecar_overflow(dir);
    test_fit_check_saturates(dir);
    test_plan_views_checked(dir);
    test_op_weight_vas();
    test_plan_real_packs(tree, argc > 3 ? argv[3] : "/mnt/fastmodels/banz-packs");
    const std::string real = argc > 2 ? argv[2] : "/mnt/fastmodels/banz-packs/glm53_flash_tp4_mtp_l45";
    test_real_pack(tree, real);
    test_real_sidecar(tree, real, "/mnt/fastmodels/banz-packs/qwen4_tp1_g2fp8_nfast_c2/vision");
    std::printf("test_weight_upload: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
