// CTest test_dsv41_fast_path: the DeepSeek V4.1 1214 serving fast path on the CPU (no card).
//   P13 the MME output C row pitch: distinct shape keys, valid descriptors whose C rows move to the pitch, packed and
//       one row descriptors unchanged, and the 1214 probe planned and run at 4 rows through pitched C tiles.
//   Sparse routed experts: after the router the host reads the picks back and only the picked local experts' tiles
//       launch; BANZ_DSV41_DENSE_MOE=1 runs them all and counts a fallback.
//   Padded row buckets, the reused step plan and the prepared launches kept by bucket.
//   The fallback counter, and the dual-step gate that never splits one row (BANZ_DSV41_DUAL_STEP=1 or not).
//   The zero-copy status step, chains kept under a bind key (no build, binder or MME address call on a hit) and
//       their invalidation by a new bind key or kernel epoch, and the kept pre-flight.
//   Compact routed experts (BANZ_DSV41_KERNEL_MODE=rgemv): K3 and K2b plan, bind and run with 3 records a MoE layer,
//       the expert window views match B4's pack spacing, an off-grid window and an unknown mode are refused, the
//       owner table uploads, and the default mode plans record for record as before.
//   Chat slots: at 4 and 24 slots every slot's window ring, compressed rows, compressor tails and index keys are
//       bytes no other slot reaches, slot 1's tables are given (step_slot) and the paged views plan the whole step.
//   Async chains (BANZ_ASYNC_CHAIN=1): consecutive segments launch with no host wait and drain before every lone op,
//       hook read back and the step's end, at most 32 in flight, never freed in flight; off, the step is unchanged.
//   The seq_meta and list slab of write_meta: 256 B aligned parts, no shared byte, exact layout, shared lists.
//   Batched steps (session step_batch): buckets and launches, which slot rows may share a launch (the rest named and
//       serial), a bucket's tables (each row in its own slot, padding rows none, the padding slot past every view),
//       the 4 row bucket's whole step plan and merged step inputs (m = 2 padded to 4), logits read back only for rows
//       that want them, and the rank's kernels shared with a bucket driver.
//   Prefill chunks: BANZ_DSV41_PREFILL_CHUNK, a 32 row chunk under the card indexer in one launch at positions 0 and
//       2048, long prompts in ordered pieces, the widened window rings, and the B=4 and B=8 drain tails after some
//       slots finish on one step (slot 3, or slots 5 to 7, beside a padding row): each row its own inputs, tables and
//       logits.
//   Kernel modes and the bucket cap: BANZ_DSV41_KERNEL_MODE (unpack_sram, rgemv, hybrid) and its plans' modes by
//       bucket, BANZ_DSV41_MAX_BATCH_BUCKET (16 under unpack_sram and hybrid, 32 under rgemv) bounding every launch
//       and planned bucket, and the hybrid plans over one binding.
//   Wider SRAM tiles: the auto tile buffer (23 MiB of Gaudi 2's window, 22 MiB under it, 8 MiB under 20 MiB,
//       BANZ_DSV41_TILE_MIB and its refusals) and the whole step's tile records at 8 MiB and auto, every GEMM in as
//       many tiles or fewer.
//   Ping-pong tiles (off unless BANZ_TILE_OVERLAP=1): off, the step is record for record unpipelined; on, the records
//       reordered within a run, whose chain waits hold every expand before its MME and every MME before the next
//       expand into its bank while a tile's MME never waits for the next tile's expands; expert spans stay whole
//       blocks and the pipelined steps run on a chain port.
//   The kept chains, least recently used first out: BANZ_CHAIN_CACHE_CAP keeps the newest chains and frees the oldest
//       in launch order; a card out of chain image room (a pool port refusing as scal_allocate_buffer does) frees the
//       oldest chains no step holds and prepares again, with async chains drained first and none freed in flight; a
//       pool too small for one chain still fails with the card's error; chain_evictions counts them all.
//   The long2k prefill: 2048 prompt rows in 128 launches of 16 rows in the 16 row bucket, and a failing batched
//       step's labels naming the real launch bucket.
//   The batch diff trace (BANZ_DSV41_TRACE_BATCH_DIFF=1): the like row pair a launch compares, row_diff by dtype,
//       arming only on rank 0 at 4 or more rows with tiles serial, the first differing record reported once, and the
//       step's launches unchanged with the trace off.
//   Prefill chunks dense (BANZ_DSV41_PREFILL_DENSE_MOE=1, opt in): the 16 row window runs every expert tile with no
//       read back and no fallback, its second chunk prepares no chain, the sparse chunk's MMEs are a subset of the
//       dense ones at the same addresses, and sparse chunks with new picks prepare the new picks' expert blocks.
//   Delta packed chains (BANZ_CHAIN_DELTA_COMPACTION=1, opt in): every prepare packs them only under the switch.
//   Eviction tiers: a 16 row chunk out of chain room frees its own chains and keeps every decode chain.
//   FP32 collectives on Direct-RoCE (BANZ_DSV41_ROCE_FP32=1): on a synthetic TP4 mesh the FP32 record sums in rank
//       order in place while BF16 stays on the host; with no Direct-RoCE it fails closed, and the rank vote ends at
//       once.
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_mtp_graph.hpp"
#include "banz/dsv41_views.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/record_passes.hpp"
#include "recording_port.hpp"
#include "../../tools/banz_dsv41_serve.hpp"
#include "../../tools/banz_dsv41_session.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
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

constexpr uint64_t             kArenaVa  = 0x0000004000000000ull;
const std::vector<std::string> kProbeOps = {"mhc_pre_attn_collapse", "mla_qkv_a_proj", "mla_q_norm", "mla_kv_norm",
                                            "mla_q_b_proj"};
const std::vector<std::string> kMoeOps   = {"dsv4_moe_gate", "moe_route", "moe_slots", "dsv4_moe_up", "moe_act",
                                            "dsv4_moe_down"};

// Distinct fake device addresses for `slots`, each slot in its use's map.
dw::WeightAddrs slot_addrs(const std::vector<dw::WeightSlot>& slots) {
    dw::WeightAddrs a;
    uint64_t        va = 0x0000005000000000ull;
    for (const dw::WeightSlot& s : slots) {
        auto& map = s.use == dw::SlotUse::GemmB ? a.op_weight_vas
                  : s.use == dw::SlotUse::Param ? a.params
                                                : a.sources;
        if (map.emplace(s.key, va).second) va += 0x10000000ull;
    }
    return a;
}

dw::WeightAddrs fake_addrs(const ge::LayerGraph& graph) {
    return slot_addrs(dw::weight_slots(graph));
}

// fake_addrs plus every compact layer's expert window as B4's pack spaces it (an expert's six tensors in one block, 256
// B aligned, one block an expert: TP4 18,800,640 B, w3 12,533,760 B past w1), and K3's owner table. `off_grid` moves
// layer 0's local expert 7 (global 28 on rank 0 of 4) and every expert after it 256 B off that spacing.
dw::WeightAddrs compact_addrs(const ge::LayerGraph& graph, bool off_grid) {
    dw::WeightAddrs a  = fake_addrs(graph);
    uint64_t        va = 0x0000008000000000ull;
    for (const dw::WeightSlot& s : dw::expert_window_slots(graph)) {
        if (off_grid && s.key == "layers.0.ffn.experts.28.w1.weight") va += 256u;
        a.sources[s.key] = va;
        va += (uint64_t(s.shape[0] * s.shape[1]) + 255u) / 256u * 256u;
    }
    dw::add_owner_vas(graph, 0x0000009000000000ull, a.params);
    return a;
}

void set_env(const char* name, const char* value);
bool same_records(const banz::StepExecTrace& a, const banz::StepExecTrace& b);

// `d` compiled with BANZ_DSV41_KERNEL_MODE=`mode` (nullptr: unset); the variable is unset again after.
bool compile_mode(dw::RankDriver& d, const dw::DriverOptions& o, const char* mode, std::string& err) {
    set_env("BANZ_DSV41_KERNEL_MODE", mode);
    const bool ok = d.compile(o, &err);
    set_env("BANZ_DSV41_KERNEL_MODE", nullptr);
    return ok;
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

void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
}

// ---- P13: the MME output C row pitch ----

ge::NativeMmeCompileResult compile_key(uint32_t m, uint32_t n, uint32_t pitch) {
    ge::MmeShapeKey key{m, 2048u, n, ge::MmeDType::BF16, 0u, 1u};
    key.c_row_stride = pitch;
    return ge::compile_gaudi2_mme_descriptor(key, ge::NativeMmeOptions{});
}

void check_pitch_keys() {
    ge::MmeShapeKey packed{4u, 2048u, 256u, ge::MmeDType::BF16, 0u, 1u};
    ge::MmeShapeKey pitched = packed;
    pitched.c_row_stride    = 1024u;
    const ge::MmeShapeKeyHash h;
    check(!(packed == pitched) && (packed < pitched) != (pitched < packed), "a C pitch makes a distinct shape key");
    check(h(packed) != h(pitched), "a C pitch changes the shape key hash");
    check(packed.c_pitch() == 256u && pitched.c_pitch() == 1024u && pitched.c_strided() && !packed.c_strided(),
          "the packed pitch is n; the pitched key walks 1024");
    ge::MmeShapeKey one = pitched;
    one.m               = 1u;
    check(!one.c_strided(), "one row never reads the pitch");
    check(banz::StepExecutor::format_mme_shape_name(pitched) != banz::StepExecutor::format_mme_shape_name(packed),
          "a pitched shape has its own name");
}

// Every C row field of `p` is `q`'s row count times the pitch (plus the column remainder); A and B are unchanged.
void check_pitch_descriptors() {
    const auto packed  = compile_key(4u, 256u, 0u);
    const auto pitched = compile_key(4u, 256u, 1024u);
    check(packed.ok && pitched.ok, "m 4 compiles packed and with a 1024 C pitch: " + pitched.error);
    if (!packed.ok || !pitched.ok) return;
    std::string why;
    check(ge::validate_gaudi2_mme_desc(pitched.tmpl, &why, false), "the pitched template validates: " + why);
    check(packed.tmpl.descs.size() == pitched.tmpl.descs.size(), "the pitch keeps the activation count");
    bool ab_same = true, c_moved = false, cols_same = true;
    for (size_t i = 0; i < packed.tmpl.descs.size() && i < pitched.tmpl.descs.size(); ++i) {
        const ge::DecodedMmeDesc a = ge::decode_gaudi2_mme_desc(packed.tmpl.descs[i].dwords);
        const ge::DecodedMmeDesc b = ge::decode_gaudi2_mme_desc(pitched.tmpl.descs[i].dwords);
        ab_same   = ab_same && a.tensor_a.valid_elements == b.tensor_a.valid_elements &&
                  a.tensor_b.spatial_strides == b.tensor_b.spatial_strides;
        cols_same = cols_same && a.tensor_c.valid_elements[0] == b.tensor_c.valid_elements[0] &&
                    a.tensor_c.roi_size[0] == b.tensor_c.roi_size[0];
        c_moved   = c_moved || (a.tensor_c.spatial_strides[0] == 256 && b.tensor_c.spatial_strides[0] == 1024) ||
                  b.tensor_c.valid_elements[1] == 4u * 1024u;
    }
    check(ab_same && cols_same, "A, B and the C columns are as packed");
    check(c_moved, "C rows walk the 1024 pitch");
    const auto one_packed  = compile_key(1u, 256u, 0u);
    const auto one_pitched = compile_key(1u, 256u, 1024u);
    check(one_packed.ok && one_pitched.ok && one_packed.tmpl.descs == one_pitched.tmpl.descs,
          "one row compiles to the packed descriptor whatever the pitch");
    check(!compile_key(4u, 256u, 128u).ok, "a pitch narrower than n is refused");
}

dw::DriverOptions window_options(const std::string& repo, const std::vector<std::string>& ops, uint32_t rows) {
    dw::DriverOptions o;
    o.spec_path = repo + "/models/deepseek_v4_1_flash_1214.json";
    o.rank      = 0u;
    o.rows      = rows;
    o.window    = banz::passes::keep_layer_ops(0, ops);
    return o;
}

bool ready(dw::RankDriver& d, const dw::DriverOptions& o, std::string& err) {
    return d.compile(o, &err) && d.plan(fake_addrs(d.graph()), {}, &err) && d.cache_mme(&err) &&
           register_trace_kernels(d.trace(), d.registry());
}

// The attention probe at 4 rows: its tiles write C column slices of 4 rows, which the plan takes with the C pitch.
void check_pitched_probe(const std::string& repo) {
    dw::RankDriver    d;
    std::string       err;
    dw::DriverOptions o = window_options(repo, kProbeOps, 4u);
    o.step_inputs       = {"step.hc"};
    const bool ok       = ready(d, o, err);
    check(ok, "the probe plans at 4 rows with pitched C tiles: " + err);
    if (!ok) return;
    size_t pitched = 0u;
    for (const auto& op : d.trace().ops) pitched += op.mme_shape.c_strided() ? 1u : 0u;
    check(pitched > 0u, "4 row tiles carry their GEMM's n as the C pitch (" + std::to_string(pitched) + ")");
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const banz::StepExecTrace live = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa));
    check(live.ok, "the 4 row probe runs: " + (live.errors.empty() ? std::string() : live.errors[0]));
    d.executor().set_launch_port(nullptr);
}

// ---- Sparse routed experts ----

// Picks of one token: two experts this rank (0 of 4) owns, locals 2 and 5, and four other ranks' experts.
const std::vector<int32_t> kPicks = {8, 20, 1, 2, 3, 6};

dw::HostCopy fake_picks(size_t& reads) {
    return [&reads](uint64_t, void* host, uint64_t bytes, bool to_device, std::string* err) {
        if (to_device || bytes < kPicks.size() * sizeof(int32_t)) {
            if (err != nullptr) *err = "fake picks: unexpected copy";
            return false;
        }
        std::memset(host, 0xFF, bytes);  // -1: no pick
        std::memcpy(host, kPicks.data(), kPicks.size() * sizeof(int32_t));
        ++reads;
        return true;
    };
}

// Expert tile MMEs whose span holds a local expert in `keep` (all of them when keep is empty).
size_t expected_expert_mmes(const dw::RankDriver& d, const std::set<uint32_t>& keep) {
    dw::MoeTileIndex idx;
    std::string      why;
    if (!dw::moe_tile_index(d.gemms(), d.local_experts(), idx, &why)) return 0u;
    size_t n = 0u;
    for (const auto& op : d.trace().ops) {
        const auto it = op.op_kind == banz::StepOpKind::MME ? idx.find("L0." + op.op_name) : idx.end();
        if (it == idx.end()) continue;
        bool hit = keep.empty();
        for (uint32_t l = it->second.first; l <= it->second.last; ++l) hit = hit || keep.count(l) > 0u;
        n += hit ? 1u : 0u;
    }
    return n;
}

size_t count_mme(const dw::RankDriver& d) {
    size_t n = 0u;
    for (const auto& op : d.trace().ops) n += op.op_kind == banz::StepOpKind::MME ? 1u : 0u;
    return n;
}

void check_owned_experts() {
    const dw::ExpertMask m = dw::owned_experts({8, 20, 1, 2, 3, 6, -1, 4000}, 4u, 0u, 96u);
    check(m.count() == 2u && m.test(2u) && m.test(5u), "rank 0 of 4 owns locals 2 and 5 of picks 8 and 20");
    check(dw::owned_experts({1, 5}, 4u, 1u, 96u).count() == 2u, "rank 1 owns experts 1 and 5 (locals 0 and 1)");
}

// Layer 0's routed MoE window at one row, planned with its FFN input rows as step inputs.
bool moe_driver(const std::string& repo, dw::RankDriver& d, std::string& err) {
    dw::DriverOptions o = window_options(repo, kMoeOps, 1u);
    o.step_inputs       = {"L0.ffn_in", "L0.ffn_in_q8"};
    return ready(d, o, err);
}

void check_sparse_step(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    const bool     ok = moe_driver(repo, d, err);
    check(ok, "layer 0's routed MoE window plans: " + err);
    if (!ok) return;
    size_t reads = 0u;
    check(!d.enable_fast_path(dw::FastPath{true, false, {}}, &err), "sparse experts without a host copy are refused");
    check(d.enable_fast_path(dw::FastPath{true, false, fake_picks(reads)}, &err), "the sparse fast path is on: " + err);
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const banz::StepExecTrace live = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa));
    check(live.ok, "the sparse step runs: " + (live.errors.empty() ? std::string() : live.errors[0]));
    const size_t all = expected_expert_mmes(d, {}), kept = expected_expert_mmes(d, {2u, 5u});
    check(all > kept && kept > 0u, "locals 2 and 5 keep " + std::to_string(kept) + " of " + std::to_string(all) +
                                       " expert tile MMEs");
    check(reads == 1u, "the router's picks are read back once (" + std::to_string(reads) + ")");
    check(port.mme_abc.size() == count_mme(d) - all + kept,
          "only the picked experts' tiles launch (" + std::to_string(port.mme_abc.size()) + " MME launches, " +
              std::to_string(count_mme(d) - all + kept) + " expected)");
    d.executor().set_launch_port(nullptr);
}

void check_dense_parity_flag(const std::string& repo) {
    set_env("BANZ_DSV41_DENSE_MOE", "1");
    size_t             reads = 0u;
    const dw::FastPath fp    = dw::fast_path_from_env(fake_picks(reads));
    set_env("BANZ_DSV41_DENSE_MOE", nullptr);
    check(!fp.sparse_moe && dw::fast_path_from_env(fake_picks(reads)).sparse_moe,
          "BANZ_DSV41_DENSE_MOE=1 turns sparse experts off; unset they are on");
    dw::RankDriver d;
    std::string    err;
    if (!moe_driver(repo, d, err) || !d.enable_fast_path(fp, &err)) {
        check(false, "the dense window plans: " + err);
        return;
    }
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const uint64_t            before = banz::fallback_count();
    const banz::StepExecTrace live   = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa));
    check(live.ok && port.mme_abc.size() == count_mme(d) && reads == 0u, "the dense step launches every expert tile");
    check(banz::fallback_count() > before, "a dense step counts a fallback");
    d.executor().set_launch_port(nullptr);
}

// ---- Padded row buckets, the reused plan and prepared launches ----

void check_buckets() {
    const std::vector<std::pair<uint32_t, uint32_t>> cases = {{0u, 0u},    {1u, 1u},     {2u, 4u},     {4u, 4u},
                                                              {5u, 5u},    {6u, 6u},     {7u, 8u},     {8u, 8u},
                                                              {9u, 16u},   {17u, 24u},
                                                              {25u, 32u},  {32u, 32u},   {40u, 48u},   {48u, 48u},
                                                              {50u, 64u},  {64u, 64u},   {65u, 72u},   {72u, 72u},   {73u, 96u},   {96u, 96u},
                                                              {97u, 128u}, {128u, 128u}, {200u, 256u}, {256u, 256u},
                                                              {300u, 512u},{512u, 512u}, {600u, 1024u},{1024u, 1024u},
                                                              {1500u, 2048u},{2048u, 2048u},{3000u, 4096u},{4096u, 4096u},
                                                              {5000u, 5000u}};
    bool ok = true;
    for (const auto& c : cases) ok = ok && banz::padded_row_bucket(c.first) == c.second;
    check(ok, "rows pad to {1, 4, 5, 6, 8, 16, 24, 32, 48, 64, 96, 128, ..., 4096}; 0 stays 0 and past 4096 stays exact");
}

void check_reused_plan(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    size_t         reads = 0u;
    if (!moe_driver(repo, d, err) || !d.enable_fast_path(dw::FastPath{true, true, fake_picks(reads)}, &err)) {
        check(false, "the prepared window plans: " + err);
        return;
    }
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const auto launches = [&port] {
        return banz::testing::count_calls(port.log.names(), 0u, port.log.names().size(), "launch_prepared");
    };
    const banz::StepExecTrace first    = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa));
    const size_t              prepared = port.mme_abc.size();  // the port sees an MME's A, B and C when it prepares
    const size_t              kept     = d.executor().prepared_cache_size();
    const size_t              one      = launches();
    const banz::StepExecTrace again    = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa));
    check(first.ok && again.ok, "two prepared steps run: " + (again.errors.empty() ? std::string() : again.errors[0]));
    check(d.executor().reused_plan_count() == 1u, "the second step reuses the first step's plan");
    check(kept > 0u && d.executor().prepared_cache_size() == kept, "the prepared launches are kept (" +
                                                                       std::to_string(kept) + ")");
    check(one > 0u && launches() == 2u * one && port.mme_abc.size() == prepared,
          "the second step replays every prepared launch and prepares none (" + std::to_string(one) + " a step)");
    d.executor().set_launch_port(nullptr);
}

// ---- The fallback counter and the dual-step gate ----

void check_fallback_counter() {
    const uint64_t before = banz::fallback_count();
    banz::note_fallback("test_site", "a test fallback");
    banz::note_fallback("test_site", "a second one prints no new warning");
    check(banz::fallback_count() == before + 2u, "each fallback counts once");
}

void check_dual_step_gate() {
    check(!banz::dual_step_active(1u, true) && !banz::dual_step_active(0u, true), "one row never dual-steps");
    check(banz::dual_step_active(2u, true) && !banz::dual_step_active(2u, false), "two rows dual-step only when on");
    set_env("BANZ_DSV41_DUAL_STEP", "1");
    banz::StepRequest one{}, two{};
    one.allow_dual_step_ab = true;
    banz::apply_dual_step_gate(one, 1u);
    banz::apply_dual_step_gate(two, 2u);
    set_env("BANZ_DSV41_DUAL_STEP", nullptr);
    banz::StepRequest off{};
    banz::apply_dual_step_gate(off, 8u);
    check(!one.allow_dual_step_ab && !one.force_dual_step_ab, "B == 1 bypasses dual-step with BANZ_DSV41_DUAL_STEP=1");
    check(two.allow_dual_step_ab && two.force_dual_step_ab, "B == 2 with the flag forces the A/B split");
    check(!off.allow_dual_step_ab && !off.force_dual_step_ab, "without the flag no batch splits");
}

// ---- Kept TPC bindings, the block skip and stable chains ----

using SeenOps = std::shared_ptr<std::vector<uint32_t>>;

// `b` with its binder counted: the dispatch index of every op it binds goes to `seen`.
banz::LiveStepBuffers counted(banz::LiveStepBuffers b, const SeenOps& seen) {
    auto inner      = b.tpc_params_cb;
    b.tpc_params_cb = [inner, seen](const banz::OpDispatchRecord& op, ge::TpcLaunchParams& p, std::string* e) {
        seen->push_back(op.dispatch_idx);
        return inner(op, p, e);
    };
    return b;
}

// True when the skip plan leaves record `i` out under the fake picks (locals 2 and 5).
bool skipped_by_picks(const dw::RankDriver& d, uint32_t i) {
    const dw::SkipEntry& e    = d.skips()->at[i];
    const dw::ExpertMask mask = dw::owned_experts(kPicks, 4u, 0u, d.local_experts());
    return e.layer >= 0 && !dw::covers_active(dw::ExpertSpan{e.layer, e.first, e.last}, mask);
}

bool sparse_driver(const std::string& repo, dw::RankDriver& d, size_t& reads, bool prepared) {
    std::string        err;
    const dw::FastPath fp{true, prepared, fake_picks(reads)};
    const bool         ok = moe_driver(repo, d, err) && d.enable_fast_path(fp, &err);
    check(ok && d.skips() != nullptr, "the sparse window plans with a skip plan: " + err);
    return ok && d.skips() != nullptr;
}

// (a) a skipped op is never bound, (b) a second step on the same buffers binds nothing and launches the same, (c) a
// moved arena changes the bind key: every launched op is bound again, at its new addresses.
void check_kept_bindings(const std::string& repo) {
    dw::RankDriver d;
    size_t         reads = 0u;
    if (!sparse_driver(repo, d, reads, false)) return;
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const SeenOps seen = std::make_shared<std::vector<uint32_t>>();
    const auto    step = [&](uint64_t arena) {
        return d.executor().execute_live_step(d.request(), counted(d.buffers(arena), seen)).ok;
    };
    const size_t l0    = port.log.bytes().size();  // set_launch_port's abort binding
    const bool   one   = step(kArenaVa);
    const size_t binds = seen->size(), tpc = port.tpc_grids.size(), l1 = port.log.bytes().size();
    size_t       bad   = 0u;
    for (const uint32_t i : *seen) bad += skipped_by_picks(d, i) ? 1u : 0u;
    check(one && binds > 0u && bad == 0u && binds == tpc && d.executor().last_step_tpc_binds() == binds,
          "(a) only launched TPC ops are bound, no skipped one (" + std::to_string(binds) + " bound, " +
              std::to_string(bad) + " skipped)");
    const bool        two = step(kArenaVa);
    const size_t      l2  = port.log.bytes().size();
    const std::string s1 = port.log.bytes().substr(l0, l1 - l0), s2 = port.log.bytes().substr(l1, l2 - l1);
    check(two && seen->size() == binds && d.executor().last_step_tpc_binds() == 0u && s1 == s2,
          "(b) the second step reuses every kept launch: 0 binds, the same launches (" +
              std::to_string(seen->size() - binds) + " binds, logs " + std::to_string(s1.size()) + " and " +
              std::to_string(s2.size()) + " B)");
    const bool three = step(kArenaVa + 0x100000000ull);
    check(three && seen->size() == 2u * binds && d.executor().last_step_tpc_binds() == binds &&
              d.executor().kept_tpc_binding_count() == binds && port.log.bytes().substr(l2) != s2,
          "(c) a moved arena binds every launched op again, at its new addresses");
    d.executor().set_launch_port(nullptr);
}

// A kernel reloaded with no card (the port's epoch unchanged) drops the kept launches: the next step binds again and
// launches the new text. Under a bind key a refusing binder ends the step at the op it refused, named.
void check_kept_rebind(const std::string& repo) {
    dw::RankDriver d;
    size_t         reads = 0u;
    if (!sparse_driver(repo, d, reads, false)) return;
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const bool         one = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa)).ok;
    const uint64_t     all = d.executor().last_step_tpc_binds();
    ge::TpcKernelImage img{};
    img.name     = dw::kFp4ExpandKernel;
    img.raw_size = 256u;
    img.text_bytes.assign(256u, 0x91u);
    const bool reloaded = d.registry().register_image(img, 0x0000001900000000ull);
    const bool two      = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa)).ok;
    check(one && reloaded && two && all > 0u && d.executor().last_step_tpc_binds() == all,
          "a kernel reload with no card binds every launched op again (" +
              std::to_string(d.executor().last_step_tpc_binds()) + " of " + std::to_string(all) + ")");
    d.executor().clear_kept_bindings();
    banz::LiveStepBuffers b     = d.buffers(kArenaVa);
    const auto            calls = std::make_shared<int>(0);
    b.tpc_params_cb = [inner = b.tpc_params_cb, calls](const banz::OpDispatchRecord& op, ge::TpcLaunchParams& p,
                                                       std::string* e) {
        if (++*calls == 3) return (*e = "refused", false);
        return inner(op, p, e);
    };
    const banz::StepExecTrace t   = d.executor().execute_live_step(d.request(), b);
    const std::string         got = t.errors.empty() ? std::string() : t.errors.back();
    check(!t.ok && *calls == 3 && got.rfind("tpc_params_cb failed for ", 0) == 0u,
          "under a bind key a refusing binder ends the step at that op: " + got);
    d.executor().set_launch_port(nullptr);
}

// The skip hook is asked once a skipped block (not once a record): its records are passed over whole.
void check_block_skip(const std::string& repo) {
    dw::RankDriver d;
    size_t         reads = 0u;
    if (!sparse_driver(repo, d, reads, false)) return;
    const dw::SkipPlan& sp = *d.skips();
    size_t expert = 0u, skipped_blocks = 0u, kept = 0u;
    for (uint32_t i = 0; i < sp.at.size(); ++i) {
        if (sp.at[i].layer < 0) continue;
        ++expert;
        const bool head = i == 0u || sp.at[i - 1u].rest != sp.at[i].rest + 1u;
        if (skipped_by_picks(d, i)) skipped_blocks += head ? 1u : 0u;
        kept += skipped_by_picks(d, i) ? 0u : 1u;
    }
    check(sp.blocks > 0u && sp.blocks < expert, "expert tile records group into " + std::to_string(sp.blocks) +
                                                    " blocks of " + std::to_string(expert) + " records");
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    banz::LiveStepBuffers b     = d.buffers(kArenaVa);
    const auto            calls = std::make_shared<size_t>(0u);
    b.op_hooks.skip             = [inner = b.op_hooks.skip, calls](const banz::OpDispatchRecord& op) {
        ++*calls;
        return inner(op);
    };
    const bool   ok   = d.executor().execute_live_step(d.request(), b).ok;
    const size_t want = sp.at.size() - expert + skipped_blocks + kept;
    check(ok && *calls == want, "the skip hook runs " + std::to_string(*calls) + " times (" + std::to_string(want) +
                                    " expected: one a skipped block, not one a record)");
    d.executor().set_launch_port(nullptr);
}

// FastPath::chained chains on a chain sync port without the lever, and the segments never cross a block edge, so a
// second step with the same picks prepares no chain again and launches every chain once more.
void check_stable_chains(const std::string& repo) {
    dw::RankDriver d;
    size_t         reads = 0u;
    if (!sparse_driver(repo, d, reads, true)) return;
    banz::testing::RecordingPort port;
    port.chain_sync = true;
    d.executor().set_launch_port(&port);
    const auto count = [&port](const char* name) {
        return banz::testing::count_calls(port.log.names(), 0u, port.log.names().size(), name);
    };
    const bool   one      = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa)).ok;
    const size_t prepared = count("prepare_chain"), launched = count("launch_chain");
    const bool   two      = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa)).ok;
    check(one && two && prepared > 0u && count("prepare_chain") == prepared && count("launch_chain") == 2u * launched,
          "chains run without the lever and replay unchanged (" + std::to_string(prepared) + " prepared, " +
              std::to_string(launched) + " a step)");
    d.executor().set_launch_port(nullptr);
}

// ---- The zero-copy status step, kept chains and the kept pre-flight ----

struct CallCounts {
    size_t tpc = 0u;  // binder calls
    size_t mme = 0u;  // MME address callback calls
};
using Counts = std::shared_ptr<CallCounts>;

// `b` with its binder and MME address callback counted into `n`.
banz::LiveStepBuffers watched(banz::LiveStepBuffers b, const Counts& n) {
    b.tpc_params_cb = [inner = b.tpc_params_cb, n](const banz::OpDispatchRecord& op, ge::TpcLaunchParams& p,
                                                   std::string* e) {
        ++n->tpc;
        return inner(op, p, e);
    };
    b.mme_addrs_cb = [inner = b.mme_addrs_cb, n](const banz::OpDispatchRecord& op, uint64_t& a, uint64_t& c,
                                                 std::string* e) {
        ++n->mme;
        return inner(op, a, c, e);
    };
    return b;
}

// A status step of `d` on the kept buffers at kArenaVa, its bind key xored with `key_xor`, callbacks counted.
bool status_step(dw::RankDriver& d, const Counts& n, uint64_t key_xor, banz::LiveStepStatus& st) {
    banz::LiveStepBuffers b = watched(d.buffers(kArenaVa), n);
    b.tpc_bind_key ^= key_xor;
    return d.executor().execute_live_step_status(d.request(), b, &st);
}

// (a) a kept chain launches with no prepare_chain, no binder and no MME address call (only lone MMEs ask theirs),
// (b) another bind key binds every launched op and rebuilds every segment (same addresses: no chain prepared
// again), then keeps it, (c) a kernel epoch bump frees every chain and prepares each again.
void check_chain_cache_hit(const std::string& repo) {
    dw::RankDriver d;
    size_t         reads = 0u;
    if (!sparse_driver(repo, d, reads, true)) return;
    banz::testing::RecordingPort port;
    port.chain_sync = true;
    d.executor().set_launch_port(&port);
    const auto count = [&port](const char* name) {
        return banz::testing::count_calls(port.log.names(), 0u, port.log.names().size(), name);
    };
    const Counts         n = std::make_shared<CallCounts>();
    banz::LiveStepStatus st;
    const bool           one   = status_step(d, n, 0u, st);
    const CallCounts     first = *n;
    const size_t prepared = count("prepare_chain"), launched = count("launch_chain"), lone = count("prepare_mme");
    *n             = CallCounts{};
    const bool two = status_step(d, n, 0u, st);
    check(one && two && prepared > 0u && first.mme > lone && count("prepare_chain") == prepared &&
              count("launch_chain") == 2u * launched && n->tpc == 0u && n->mme == lone,
          "(a) kept chains launch unbuilt: " + std::to_string(n->tpc) + " binds, " + std::to_string(n->mme) + " of " +
              std::to_string(first.mme) + " MME address calls (" + std::to_string(lone) + " lone), " + st.error);
    *n               = CallCounts{};
    const bool three = status_step(d, n, 2u, st);
    const bool moved = three && n->tpc == first.tpc && n->mme == first.mme && count("prepare_chain") == prepared;
    *n               = CallCounts{};
    const bool four  = status_step(d, n, 2u, st);
    check(moved && four && n->tpc == 0u && n->mme == lone,
          "(b) a new bind key rebuilds every segment once, then keeps its chains: " + st.error);
    *n = CallCounts{};
    port.epoch += 1u;
    const bool five = status_step(d, n, 2u, st);
    check(five && count("prepare_chain") == 2u * prepared && n->tpc == first.tpc && n->mme == first.mme,
          "(c) a kernel epoch bump prepares every chain again (" + std::to_string(count("prepare_chain")) + ")");
    d.executor().set_launch_port(nullptr);
}

// The status step launches exactly what execute_live_step does, keeps the one plan, and its kept pre-flight still
// refuses buffers that lost their binder under the same bind key.
void check_status_step(const std::string& repo) {
    dw::RankDriver d;
    size_t         reads = 0u;
    if (!sparse_driver(repo, d, reads, true)) return;
    banz::testing::RecordingPort port;
    port.chain_sync = true;
    d.executor().set_launch_port(&port);
    const bool   one = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa)).ok;
    const size_t l1  = port.log.bytes().size();
    const bool   two = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa)).ok;
    const size_t l2  = port.log.bytes().size();
    banz::LiveStepStatus st;
    const bool           three = d.executor().execute_live_step_status(d.request(), d.buffers(kArenaVa), &st);
    const std::string    s2 = port.log.bytes().substr(l1, l2 - l1), s3 = port.log.bytes().substr(l2);
    check(one && two && three && st.ok && st.error.empty() && s2 == s3 && d.executor().reused_plan_count() == 1u,
          "the status step launches what execute_live_step does from the one kept plan (logs " +
              std::to_string(s2.size()) + " and " + std::to_string(s3.size()) + " B): " + st.error);
    banz::LiveStepBuffers b = d.buffers(kArenaVa);
    b.tpc_params_cb         = nullptr;
    const bool refused      = !d.executor().execute_live_step_status(d.request(), b, &st);
    check(refused && !st.ok && st.error.rfind("Unbound TPC kernel", 0) == 0u,
          "a kept pre-flight still refuses buffers without a binder: " + st.error);
    check(!d.executor().execute_live_step_status(d.request(), b, nullptr), "a status step takes no outcome pointer");
    d.executor().set_launch_port(nullptr);
}

// ---- Multi-row and long-context plans ----

// Fake device addresses for a whole step of `rows` launch rows with room for `groups` positions (test_dsv41_indexer).
dw::StepViews fake_views(const ge::LayerGraph& graph, uint32_t rows, uint32_t groups) {
    dw::StepViews v;
    uint64_t      va = 0x0000006000000000ull;
    for (const ge::RopeTableKey& k : dw::rope_keys(graph)) v.rope.push_back({k, 128u, groups, va += 0x1000000ull});
    std::vector<dw::DenseKvVa> kv = dw::sink_layers(graph);
    dw::KvPoolLayout           pool;
    std::string                err;
    if (!dw::kv_pool_layout(kv, groups, false, pool, &err)) std::fprintf(stderr, "fake views: %s\n", err.c_str());
    for (size_t i = 0; i < kv.size() && i < pool.read.size(); ++i, va += 0x1000000ull) {
        dw::DenseKvVa& k = kv[i];
        std::tie(k.ring, k.pool_rows, k.pool_va, k.cache_va) = std::tuple(128u, pool.rows, va, va);
        std::tie(k.read_blocks, k.write_blocks, k.table_rows) =
            std::tuple(uint32_t(pool.read[i].size()), uint32_t(pool.write[i].size()), rows);
        std::tie(k.block_va, k.meta_va, k.mask_va, k.table_va) = std::tuple(va + 1, va + 2, va + 3, va + 4);
        v.kv.push_back(k);
    }
    for (dw::CompressorTailsVa t : dw::compressor_layers(graph)) {
        std::tie(t.ring, t.slots, t.kv_state_va, t.score_state_va) = std::tuple(18u, rows, va, va + 0x800000ull);
        v.tails.push_back(t);
        va += 0x1000000ull;
    }
    for (dw::IndexerVa x : dw::indexer_layers(graph)) {
        x.blocks = dw::compressed_blocks(groups, x.ratio);
        std::tie(x.table_rows, x.list_width, x.keys_va, x.table_va) = std::tuple(rows, 640u, va, va + 0x800000ull);
        std::tie(x.list_va, x.cand_va) = std::tuple(va + 0x900000ull, uint64_t(0x0000007000000000ull));
        v.indexer.push_back(x);
        va += 0x1000000ull;
    }
    return v;
}

dw::DriverOptions whole_options(const std::string& repo, uint32_t rows, bool indexer) {
    dw::DriverOptions o;
    o.spec_path       = repo + "/models/deepseek_v4_1_flash_1214.json";
    o.rows            = rows;
    o.indexer_on_card = indexer;
    for (uint32_t l = 0; l < 40u; ++l) o.layers.push_back(l);
    return o;
}

// Every layer of the 1214 at `rows` decode rows, compiled under BANZ_DSV41_KERNEL_MODE=`mode` (nullptr: unset) and
// planned completely over fake views (compact_addrs adds nothing to a graph without compact experts).
bool whole_step(const std::string& repo, dw::RankDriver& d, uint32_t rows, bool indexer, dw::StepViews& v,
                std::string& err, const char* mode = nullptr) {
    const dw::DriverOptions o = whole_options(repo, rows, indexer);
    if (!compile_mode(d, o, mode, err)) return false;
    v = fake_views(d.graph(), rows, o.context_len);
    return d.plan(compact_addrs(d.graph(), false), dw::external_views(v), &err);
}

// Every padded row bucket plans the whole step (the batched down GEMM's tiles run one MME a row).
void check_row_buckets_plan(const std::string& repo) {
    for (const uint32_t rows : banz::kPaddedRowBuckets) {
        dw::RankDriver d;
        dw::StepViews  v;
        std::string    err;
        const bool     ok    = whole_step(repo, d, rows, false, v, err);
        size_t         split = 0u;
        for (const auto& op : d.trace().ops) split += op.op_name.find("/t0.r") != std::string::npos ? 1u : 0u;
        check(ok && split == 0u,
              "the whole step plans at " + std::to_string(rows) + " rows (" + std::to_string(split) +
                  " first down tile row MMEs): " + err);
    }
}

// Row 0 and row 3 MME addresses of down tile `tile`; false when either is missing.
bool down_row_addrs(const dw::RankDriver& d, size_t tile, act::MmeAddrs& m0, act::MmeAddrs& m3, std::string& err) {
    const std::string r0 = dw::tile_row_name(dw::kMoeDownOp, tile, 0u);
    const std::string r3 = dw::tile_row_name(dw::kMoeDownOp, tile, 3u);
    bool              h0 = false, h3 = false;
    for (const auto& op : d.trace().ops) {
        if (op.op_name == r0) h0 = act::plan_mme_addrs(d.activation_plan(), kArenaVa, op, m0, &err);
        if (op.op_name == r3) h3 = act::plan_mme_addrs(d.activation_plan(), kArenaVa, op, m3, &err);
    }
    return h0 && h3;
}

// The down GEMM's row 3 MME of its first and last tile reads A and writes C three step rows past row 0's, at the
// tile's own expert columns.
void check_down_rows(const std::string& repo) {
    struct SplitGuard { SplitGuard() { setenv("BANZ_DSV41_SPLIT_MOE_ROWS", "1", 1); } ~SplitGuard() { unsetenv("BANZ_DSV41_SPLIT_MOE_ROWS"); } } guard;
    dw::RankDriver    d;
    std::string       err;
    dw::DriverOptions o = window_options(repo, kMoeOps, 4u);
    o.step_inputs       = {"L0.ffn_in", "L0.ffn_in_q8"};
    const bool ok       = ready(d, o, err);
    check(ok, "layer 0's routed MoE window plans at 4 rows: " + err);
    if (!ok) return;
    const dw::TiledGemm* g = nullptr;
    for (const auto& x : d.gemms()) g = (x.layer == 0 && x.op == dw::kMoeDownOp) ? &x : g;
    if (g == nullptr) return check(false, "layer 0 has a down GEMM");
    const uint64_t a_row = uint64_t(g->plan.k) * g->batch * 2u, c_row = uint64_t(g->plan.n) * 2u;
    act::MmeAddrs  f0{}, f3{}, l0{}, l3{};
    const size_t   last = g->plan.tiles.size() - 1u;
    const bool     both = down_row_addrs(d, 0u, f0, f3, err) && down_row_addrs(d, last, l0, l3, err);
    const auto     nb   = static_cast<uint64_t>(g->plan.n / g->batch);
    const uint64_t e    = static_cast<uint64_t>(g->plan.tiles[last].row) / nb;  // the last tile's local expert
    check(both && f3.a == f0.a + 3u * a_row && f3.c == f0.c + 3u * c_row && l3.a == l0.a + 3u * a_row &&
              l3.c == l0.c + 3u * c_row && l0.a == f0.a + e * g->plan.k * 2u &&
              l0.c == f0.c + uint64_t(g->plan.tiles[last].row) * 2u,
          "rows 0 and 3 of the first and last down tiles read A and write C at their rows and expert columns: " + err);
}

// At 4 rows the sparse step runs; only picked experts' down tile rows launch (one MME a row).
void check_sparse_rows(const std::string& repo) {
    dw::RankDriver    d;
    std::string       err;
    size_t            reads = 0u;
    dw::DriverOptions o     = window_options(repo, kMoeOps, 4u);
    o.step_inputs           = {"L0.ffn_in", "L0.ffn_in_q8"};
    if (!ready(d, o, err) || !d.enable_fast_path(dw::FastPath{true, false, fake_picks(reads)}, &err)) {
        check(false, "the 4 row sparse window plans: " + err);
        return;
    }
    size_t want = 0u;
    for (uint32_t i = 0; i < d.trace().ops.size(); ++i) {
        want += d.trace().ops[i].op_kind == banz::StepOpKind::MME && !skipped_by_picks(d, i) ? 1u : 0u;
    }
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const banz::StepExecTrace live = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa));
    check(live.ok && port.mme_abc.size() == want, "the 4 row sparse step launches the picked experts' MMEs (" +
                                                       std::to_string(port.mme_abc.size()) + " of " +
                                                       std::to_string(want) + "): " +
                                                       (live.errors.empty() ? std::string() : live.errors[0]));
    d.executor().set_launch_port(nullptr);
}

// The card indexer's whole step plans, and at position 2048 every compressed layer's ring part and top-k fit its list
// (the session's kv_meta with the card's top-k) while every window layer lists its ring.
void check_long_context(const std::string& repo) {
    dw::RankDriver d;
    dw::StepViews  v;
    std::string    err;
    const bool     ok = whole_step(repo, d, 1u, true, v, err);
    check(ok && !v.indexer.empty(), "the whole step plans with the card indexer: " + err);
    constexpr int32_t kPos = 2048;
    size_t            bad  = 0u;
    for (const dw::DenseKvVa& kv : v.kv) {
        std::vector<int32_t> meta, list;
        if (!dw::reads_compressed(kv)) {
            bad += dw::decode_list(kv, kPos, 0u, {}, meta, list, &err) ? 0u : 1u;
            continue;
        }
        const uint32_t groups = uint32_t(kPos + 1) / kv.read_ratio;
        const uint32_t topk   = std::min(groups, 512u);
        meta                  = dw::compressed_seq_meta(kv.window, groups, kPos, topk);
        list                  = dw::window_ring_list(kv.window, kPos);
        bad += (!meta.empty() && list.size() + topk <= kv.list_width) ? 0u : 1u;
    }
    check(ok && bad == 0u, "position 2048 fits every sink layer's list (" + std::to_string(bad) + " do not): " + err);
}

// The 1214 driver's one row step with the flag set: no A/B split in the compiled plan.
void check_driver_single_row(const std::string& repo) {
    set_env("BANZ_DSV41_DUAL_STEP", "1");
    dw::RankDriver    d;
    std::string       err;
    dw::DriverOptions o = window_options(repo, kProbeOps, 1u);
    o.step_inputs       = {"step.hc"};
    const bool ok       = d.compile(o, &err);
    const auto req      = ok ? d.request() : banz::StepRequest{};
    const auto plan     = ok ? d.executor().compile_step_plan(req) : banz::StepExecTrace{};
    set_env("BANZ_DSV41_DUAL_STEP", nullptr);
    check(ok && req.decode_rows == 1u && !req.allow_dual_step_ab, "the one row request refuses the A/B split: " + err);
    check(ok && plan.ok && !plan.dual_step_ab_active && plan.lane_b_rows == 0u, "the one row plan runs one lane");
}

// ---- Compact routed experts (BANZ_DSV41_KERNEL_MODE=rgemv) ----

const std::vector<std::string> kCompactOps = {"dsv4_moe_gate", "moe_route", "moe_dispatch", "dsv4_moe_up", "moe_act",
                                              "dsv4_moe_down"};

// Layer 0's compact routed MoE window at `rows` rows, planned over compact_addrs.
bool compact_window(const std::string& repo, dw::RankDriver& d, uint32_t rows, bool off_grid, std::string& err) {
    dw::DriverOptions o = window_options(repo, kCompactOps, rows);
    o.step_inputs       = {"L0.ffn_in", "L0.ffn_in_q8"};
    return compile_mode(d, o, "rgemv", err) && d.plan(compact_addrs(d.graph(), off_grid), {}, &err) &&
           d.cache_mme(&err) && register_trace_kernels(d.trace(), d.registry());
}

// Records of the routed experts: moe_slots and every expand and MME tile of the two expert GEMMs, or K3 and K2b.
size_t expert_records(const banz::StepExecTrace& t) {
    size_t n = 0u;
    for (const auto& op : t.ops) {
        const std::string& s = op.op_name;
        n += (s == "moe_slots" || s == dw::kMoeDispatchOp || s.rfind(dw::kMoeUpOp, 0) == 0u ||
              s.rfind(dw::kMoeDownOp, 0) == 0u) ? 1u : 0u;
    }
    return n;
}

size_t kernel_records(const banz::StepExecTrace& t, const char* kernel) {
    return static_cast<size_t>(std::count_if(t.ops.begin(), t.ops.end(),
                                             [kernel](const auto& op) { return op.tpc_kernel_name == kernel; }));
}

// The compact window plans K3 and K2b in place of moe_slots and the expert tiles, with rows x n_local compact rows,
// needs no host copy, and runs on the recording port with every TPC record bound and no fallback.
void check_compact_window(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    const bool     ok = compact_window(repo, d, 1u, false, err);
    check(ok && dw::uses_rgemv(d.graph()), "layer 0's compact MoE window plans: " + err);
    if (!ok) return;
    const auto& t = d.trace();
    const bool tiled = std::any_of(d.gemms().begin(), d.gemms().end(),
                                   [](const dw::TiledGemm& g) { return dw::is_routed_expert_gemm(g.op); });
    check(kernel_records(t, dw::kDispatchKernel) == 1u && kernel_records(t, dw::kRgemvKernel) == 2u &&
              expert_records(t) == 3u && !tiled,
          "one K3 and two K2b records, no expert tile (" + std::to_string(expert_records(t)) + " expert records)");
    const uint64_t             cap   = d.local_experts(), up = 2u * d.graph().spec().ffn.moe.moe_intermediate_size;
    const act::PlannedBuffer*  rt    = d.activation_plan().find("L0.moe_row_tok");
    const act::PlannedBuffer*  gu    = d.activation_plan().find("L0.moe_gu");
    const act::PlannedBuffer*  seg   = d.activation_plan().find("L0.moe_seg");
    check(rt && gu && seg && rt->bytes == cap * 4u && gu->bytes == cap * up * 2u && seg->bytes == (cap + 1u) * 4u,
          "K3 and K2b plan rows x n_local compact rows and n_local + 1 segments");
    // Prepared, unchained launches: no staged or chain sync fallback site, so any fallback would be the experts'.
    check(d.enable_fast_path(dw::FastPath{true, true, {}, false}, &err) && d.skips() == nullptr,
          "compact experts need no host copy and no skip plan: " + err);
    banz::testing::RecordingPort port;
    d.executor().set_launch_port(&port);
    const uint64_t            before = banz::fallback_count();
    const banz::StepExecTrace live   = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa));
    const size_t              tpc    = static_cast<size_t>(std::count_if(
        t.ops.begin(), t.ops.end(), [](const auto& op) { return op.op_kind == banz::StepOpKind::TPC; }));
    const uint64_t            binds  = d.executor().last_step_tpc_binds();
    check(live.ok && binds == tpc && banz::fallback_count() == before,
          "the compact step binds every TPC record, no fallback (" + std::to_string(binds) + " of " +
              std::to_string(tpc) + ", " + std::to_string(banz::fallback_count() - before) + " fallbacks): " +
              (live.errors.empty() ? std::string() : live.errors[0]));
    d.executor().set_launch_port(nullptr);
}

// K2b's views over B4's spacing: w U8 {K/2, Nh, P, n_local} with dim 3 one expert block (18,800,640 B) and up's dim 2
// w3's step past w1 (12,533,760 B), scale likewise, out {P Nh, rows x n_local}; K3's row_tok {rows x n_local}.
void check_compact_views(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    if (!compact_window(repo, d, 1u, false, err)) return check(false, "compact views: " + err);
    const banz::binders::TensorProvider p = dw::rgemv_views(d.graph(), compact_addrs(d.graph(), false).sources, {});
    const uint32_t local = d.local_experts(), h = d.graph().spec().hidden_size;
    const uint32_t inter = d.graph().spec().ffn.moe.moe_intermediate_size;
    size_t         good  = 0u;
    for (const auto& op : d.trace().ops) {
        const ge::LayerOpNode* node = banz::binders::find_record_node(d.graph(), op.layer_idx, op.op_name,
                                                                      op.tpc_kernel_name);
        banz::binders::TensorTable t;
        banz::binders::OpBindInput in;
        t.va("out", 0x1000u).va("row_tok", 0x2000u);
        if (node == nullptr || (op.tpc_kernel_name != dw::kRgemvKernel && op.tpc_kernel_name != dw::kDispatchKernel) ||
            !p(op, *node, in, t, &err)) {
            continue;
        }
        if (op.tpc_kernel_name == dw::kDispatchKernel) {
            good += t.find_view("row_tok")->size[0] == local ? 1u : 0u;
            continue;
        }
        const bool  up = op.op_name == dw::kMoeUpOp;
        const auto* w = t.find_view("w");
        const auto* s = t.find_view("scale");
        const auto* o = t.find_view("out");
        const std::array<uint32_t, 5> wsize{(up ? h : inter) / 2u, up ? inter : h, up ? 2u : 1u, local, 1u};
        good += (w->size == wsize && w->stride[3] == 18800640u && (!up || w->stride[2] == 12533760u) &&
                 s->size[0] == (up ? h : inter) / 32u && s->stride[3] == 18800640u &&
                 o->size[0] == wsize[1] * wsize[2] && o->size[1] == local) ? 1u : 0u;
    }
    check(good == 3u, "K3's row_tok and both K2b windows take B4's spacing (" + std::to_string(good) + " of 3): " + err);
}

// A window off one spacing is refused, naming the layer and tensor, never bound; an unknown mode fails the compile.
void check_compact_refusals(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    const bool     ok = compact_window(repo, d, 1u, true, err);
    check(!ok && err.find("layer 0") != std::string::npos && err.find("experts.28.w1.weight") != std::string::npos,
          "an expert window off one spacing is refused: " + err);
    dw::RankDriver bad;
    std::string    why;
    check(!compile_mode(bad, window_options(repo, kCompactOps, 1u), "bogus", why) &&
              why.find("BANZ_DSV41_KERNEL_MODE=bogus") != std::string::npos,
          "an unknown kernel mode fails the compile, named: " + why);
}

// add_compact_experts binds every local expert's tensors and uploads the owner table (e % 4 == 0 -> e / 4, else -1);
// a missing expert tensor is refused, named.
void check_owner_upload(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    if (!compile_mode(d, window_options(repo, kCompactOps, 1u), "rgemv", err)) return check(false, "owner: " + err);
    ge::BnzwWeightMap map;
    uint64_t          va = 0x0000008000000000ull;
    for (const dw::WeightSlot& s : dw::expert_window_slots(d.graph())) {
        const uint64_t bytes = uint64_t(s.shape[0] * s.shape[1]);
        map.by_name[s.tensor] = ge::BnzwTensorView{va, bytes, s.dtype, s.shape};
        va += (bytes + 255u) / 256u * 256u;
    }
    banz::weights::SimulatedHbm hbm(0x1000000000ull, 16ull << 20, 1ull << 20, 2u);
    banz::weights::DmaOps       ops = hbm.ops();
    dw::WeightAddrs             out;
    uint64_t                    owner = 0u;
    const bool                  ok    = dw::add_compact_experts(d.graph(), ops, map, out, owner, &err);
    const std::vector<int32_t>  want  = dw::expert_owner_table(d.graph());
    std::vector<int32_t>        back(want.size(), 7);
    const bool read = ok && ops.read_back(owner, reinterpret_cast<uint8_t*>(back.data()), back.size() * 4u, &err);
    const auto mine = std::count_if(want.begin(), want.end(), [](int32_t e) { return e >= 0; });
    const size_t tensors = dw::expert_window_slots(d.graph()).size();
    check(read && back == want && mine == 96 && want[8] == 2 && want[1] == -1 && want[380] == 95 &&
              tensors > 0u && tensors % (96u * 6u) == 0u && out.sources.size() == tensors &&
              out.params.at("L0.moe_dispatch|owner") == owner,
          "the owner table uploads and every local expert's six tensors bind: " + err);
    map.by_name.erase("layers.0.ffn.experts.28.w3.scale");
    check(!dw::add_compact_experts(d.graph(), ops, map, out, owner, &err) &&
              err.find("experts.28.w3.scale") != std::string::npos,
          "a missing expert tensor is refused, named: " + err);
}

// The whole step plans compact at 1 and 4 rows: three records a MoE layer in place of the expanded experts.
void check_compact_whole_step(const std::string& repo) {
    for (const uint32_t rows : {1u, 4u}) {
        dw::RankDriver plain, compact;
        dw::StepViews  vp, vc;
        std::string    e1, e2;
        const bool     a = whole_step(repo, plain, rows, false, vp, e1);
        const bool     b = whole_step(repo, compact, rows, false, vc, e2, "rgemv");
        const size_t   layers = kernel_records(compact.trace(), "banz_dsv4_router_f32");
        const size_t   np = expert_records(plain.trace()), nc = expert_records(compact.trace());
        std::printf("compact experts at %u rows: %zu expert records (unpack_sram %zu), %zu records a step (%zu)\n", rows,
                    nc, np, compact.trace().ops.size(), plain.trace().ops.size());
        check(a && b && layers > 0u && nc == 3u * layers && np > 100u * nc,
              "the whole step plans compact at " + std::to_string(rows) + " rows, 3 records a MoE layer (" +
                  std::to_string(nc) + " of " + std::to_string(np) + "): " + e1 + e2);
    }
}

// BANZ_DSV41_KERNEL_MODE unset and unpack_sram plan the same step, record for record.
void check_default_identical(const std::string& repo) {
    dw::RankDriver a, b;
    dw::StepViews  va, vb;
    std::string    e1, e2;
    const bool     ok = whole_step(repo, a, 1u, false, va, e1) && whole_step(repo, b, 1u, false, vb, e2, "unpack_sram");
    bool           same = ok && a.trace().ops.size() == b.trace().ops.size() &&
                a.activation_plan().arena_bytes == b.activation_plan().arena_bytes && !dw::uses_rgemv(a.graph());
    for (size_t i = 0; same && i < a.trace().ops.size(); ++i) {
        const auto& x = a.trace().ops[i];
        const auto& y = b.trace().ops[i];
        same = x.op_name == y.op_name && x.tpc_kernel_name == y.tpc_kernel_name && x.mme_shape_name == y.mme_shape_name;
    }
    check(same, "unset and unpack_sram plan the expanded experts record for record: " + e1 + e2);
}

// Chained steps of the MoE window: the compact one reads no picks back, so no router sync splits its chains.
size_t chains_a_step(dw::RankDriver& d) {
    banz::testing::RecordingPort port;
    port.chain_sync = true;
    d.executor().set_launch_port(&port);
    const bool   ok = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa)).ok;
    const size_t n  = banz::testing::count_calls(port.log.names(), 0u, port.log.names().size(), "launch_chain");
    d.executor().set_launch_port(nullptr);
    return ok ? n : 0u;
}

void check_compact_chains(const std::string& repo) {
    dw::RankDriver plain, compact;
    size_t         reads = 0u;
    std::string    err;
    const bool     a = sparse_driver(repo, plain, reads, true);
    const bool     b = compact_window(repo, compact, 1u, false, err) &&
                   compact.enable_fast_path(dw::FastPath{true, true, {}}, &err);
    const size_t   np = a ? chains_a_step(plain) : 0u, nc = b ? chains_a_step(compact) : 0u;
    std::printf("layer 0 MoE window chains a step: unpack_sram sparse %zu, compact %zu\n", np, nc);
    check(a && b && nc > 0u && nc <= np, "the compact window chains in no more launches than the sparse one (" +
                                               std::to_string(nc) + " vs " + std::to_string(np) + "): " + err);
}

// ---- Chat slots ----

// Fake device memory as the session takes it, 256 B aligned.
struct Bump {
    uint64_t va = 0x0000010000000000ull;
    uint64_t take(uint64_t bytes) {
        const uint64_t at = va;
        va += (bytes + 255u) / 256u * 256u;
        return at;
    }
};

// Every sink layer's KV as session alloc_kv lays it out: one pool of `slots` slices, the ring (the window plus one
// default chunk under the read split, ring_rows) at its widened pool row, the read and write tables, meta and list.
bool session_kv(const ge::LayerGraph& g, uint32_t slots, bool split, Bump& m, dw::StepViews& v,
                dw::KvPoolLayout& pool, std::string& err) {
    namespace sn = banz::dsv41::session;
    const uint32_t             ring   = split ? sn::kWindow + sn::kPrefillChunk : sn::kWindow;
    std::vector<dw::DenseKvVa> layers = dw::sink_layers(g);
    for (dw::DenseKvVa& kv : layers) kv.read_split = split;
    if (layers.empty() || !dw::kv_pool_layout(layers, 4096u, false, pool, &err) ||
        !sn::widen_rings(pool, layers, ring, err)) {
        return false;
    }
    const uint64_t pool_va = m.take(uint64_t(pool.rows) * layers.front().kv_row * 2u * slots);
    for (size_t i = 0; i < layers.size(); ++i) {
        dw::DenseKvVa kv = layers[i];
        std::tie(kv.ring, kv.pool_va, kv.pool_rows, kv.table_rows) = std::tuple(ring, pool_va, pool.rows, 1u);
        kv.cache_va     = pool_va + uint64_t(pool.ring_row[i]) * kv.kv_row * 2u;
        kv.read_blocks  = uint32_t(pool.read[i].size());
        kv.write_blocks = uint32_t(pool.write[i].size());
        kv.block_va     = m.take(pool.read[i].size() * 4u);
        kv.table_va     = pool.write[i].empty() ? 0u : m.take(pool.write[i].size() * 4u);
        std::tie(kv.meta_va, kv.mask_va) = std::tuple(m.take(16u), m.take(kv.list_width * 4u));
        v.kv.push_back(kv);
    }
    return true;
}

// The indexer's views as session alloc_indexer takes them: each owned key pool `slots` slices, readers share it.
void session_indexer(const ge::LayerGraph& g, uint32_t slots, Bump& m, dw::StepViews& v) {
    uint64_t cand = 0u;
    for (dw::IndexerVa x : dw::indexer_layers(g)) {
        if (cand == 0u) cand = m.take(uint64_t(x.cand) * 4u);
        std::tie(x.table_rows, x.cand_va) = std::tuple(1u, cand);
        for (const dw::DenseKvVa& kv : v.kv) {
            if (kv.layer == x.layer) std::tie(x.list_va, x.list_width) = std::tuple(kv.mask_va, kv.list_width);
        }
        for (const dw::IndexerVa& s : v.indexer) {
            if (s.layer == x.key_source && x.key_source != x.layer) {
                std::tie(x.blocks, x.keys_va, x.table_va) = std::tuple(s.blocks, s.keys_va, s.table_va);
            }
        }
        if (x.key_source == x.layer) {
            x.blocks   = dw::compressed_blocks(4096u, x.ratio);
            x.keys_va  = m.take(uint64_t(x.blocks) * (128u / x.ratio) * x.head_dim * 2u * slots);
            x.table_va = m.take(uint64_t(x.blocks) * 4u);
        }
        v.indexer.push_back(x);
    }
}

// A whole step's views of `slots` chat slots as the session sets them up (alloc_kv, alloc_indexer, alloc_slot_tails:
// one tail of 18 x slots rows), then paged.
bool session_views(const ge::LayerGraph& g, uint32_t slots, bool split, dw::StepViews& v, dw::KvPoolLayout& pool,
                   std::string& err) {
    Bump m;
    for (const ge::RopeTableKey& k : dw::rope_keys(g)) v.rope.push_back({k, 128u, 4096u, m.take(128u * 4096u * 4u)});
    if (!session_kv(g, slots, split, m, v, pool, err)) return false;
    session_indexer(g, slots, m, v);
    const uint32_t tail = banz::dsv41::session::tail_rows(banz::dsv41::session::kPrefillChunk);
    for (dw::CompressorTailsVa t : dw::compressor_layers(g)) {
        const uint64_t bytes = uint64_t(t.width) * tail * slots * 4u;
        std::tie(t.ring, t.slots, t.kv_state_va, t.score_state_va) = std::tuple(tail, 1u, m.take(bytes), m.take(bytes));
        v.tails.push_back(t);
    }
    dw::page_slots(v, slots);
    return true;
}

// Bytes one slot reaches and the slice they must stay in.
struct Span {
    uint64_t lo = 0u, hi = 0u, in_lo = 0u, in_hi = 0u;
};

// The pool or key blocks table write `w` names for `slot`: each block's bytes inside the slot's slice.
void table_spans(const dw::StepViews& v, const dw::KvPoolLayout& pool, const dw::TableWrite& w, uint32_t slot,
                 std::vector<Span>& out) {
    uint64_t base = 0u, block = 0u, slice = 0u;
    for (const dw::DenseKvVa& kv : v.kv) {
        const uint64_t rows = w.va == kv.block_va ? dw::read_block_rows(kv)
                              : (w.va == kv.table_va && kv.ratio > 0u) ? 128u / kv.ratio : 0u;
        if (rows > 0u) std::tie(base, block, slice) = std::tuple(kv.pool_va, rows * kv.kv_row * 2u,
                                                                 uint64_t(pool.rows) * kv.kv_row * 2u);
    }
    for (const dw::IndexerVa& x : v.indexer) {
        if (x.key_source != x.layer || w.va != x.table_va) continue;
        block = uint64_t(128u / x.ratio) * x.head_dim * 2u;
        std::tie(base, slice) = std::tuple(x.keys_va, block * x.blocks);
    }
    for (const int32_t e : w.values) {
        if (e < 0 || block == 0u) continue;
        const uint64_t lo = base + uint64_t(e) * block;
        out.push_back({lo, lo + block, base + slot * slice, base + (slot + 1u) * slice});
    }
}

// Every byte range chat slot `slot` reaches: its window ring in each ring view, the pool and key blocks its tables
// name, its slice of each compressor tail.
bool slot_spans(const dw::StepViews& v, const dw::KvPoolLayout& pool, uint32_t slot, std::vector<Span>& out,
                std::string& err) {
    std::vector<dw::TableWrite> writes;
    if (!dw::slot_tables(v, pool, slot, writes, &err)) return false;
    for (const dw::DenseKvVa& kv : v.kv) {
        const banz::binders::TensorArg ring  = dw::window_ring_view(kv);
        const uint64_t                 slice = uint64_t(pool.rows) * kv.kv_row * 2u;
        const uint64_t                 lo    = ring.va + uint64_t(slot) * ring.stride[3] * 2u;
        out.push_back({lo, lo + uint64_t(kv.ring) * kv.kv_row * 2u, kv.pool_va + slot * slice,
                       kv.pool_va + (slot + 1u) * slice});
    }
    for (const dw::TableWrite& w : writes) table_spans(v, pool, w, slot, out);
    for (const dw::CompressorTailsVa& t : v.tails) {
        const uint64_t n = uint64_t(t.width) * t.ring * 4u;
        for (const uint64_t va : {t.kv_state_va, t.score_state_va}) {
            out.push_back({va + slot * n, va + (slot + 1u) * n, va, va + uint64_t(t.slots) * n});
        }
    }
    return true;
}

// The union of `spans`, sorted.
std::vector<Span> merged(std::vector<Span> spans) {
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.lo < b.lo; });
    std::vector<Span> out;
    for (const Span& s : spans) {
        if (!out.empty() && s.lo <= out.back().hi) {
            out.back().hi = std::max(out.back().hi, s.hi);
            continue;
        }
        out.push_back(s);
    }
    return out;
}

// Slots' spans that leave their slice, and bytes two slots share (each slot's union, then any overlap is two slots').
std::pair<size_t, size_t> slot_overlaps(const dw::StepViews& v, const dw::KvPoolLayout& pool, uint32_t slots,
                                        std::string& err) {
    std::vector<Span> all;
    size_t            outside = 0u;
    for (uint32_t s = 0; s < slots; ++s) {
        std::vector<Span> mine;
        if (!slot_spans(v, pool, s, mine, err)) return {SIZE_MAX, SIZE_MAX};
        for (const Span& x : mine) outside += (x.lo < x.in_lo || x.hi > x.in_hi || x.lo >= x.hi) ? 1u : 0u;
        const std::vector<Span> u = merged(std::move(mine));
        all.insert(all.end(), u.begin(), u.end());
    }
    std::sort(all.begin(), all.end(), [](const Span& a, const Span& b) { return a.lo < b.lo; });
    size_t   shared = 0u;
    uint64_t reach  = 0u;
    for (const Span& x : all) {
        shared += x.lo < reach ? 1u : 0u;
        reach = std::max(reach, x.hi);
    }
    return {outside, shared};
}

// At 4 and 24 slots (split and combined reads) no byte of a slot's window ring, compressed rows, tails or index keys
// is another slot's; slot 1's tables are given, a slot past the last refused, and the paged views plan the whole step.
void check_slot_isolation(const std::string& repo) {
    for (const uint32_t slots : {4u, 24u}) {
        for (const bool split : {true, false}) {
            dw::RankDriver   d;
            dw::StepViews    v;
            dw::KvPoolLayout pool;
            std::string      err;
            const bool       built = d.compile(whole_options(repo, 1u, true), &err) &&
                               session_views(d.graph(), slots, split, v, pool, err);
            const auto [outside, shared] = built ? slot_overlaps(v, pool, slots, err) : std::pair{SIZE_MAX, SIZE_MAX};
            std::vector<dw::TableWrite> one, zero, past;
            const bool tables = built && dw::slot_tables(v, pool, 1u, one, &err) &&
                                dw::slot_tables(v, pool, 0u, zero, &err) && !dw::slot_tables(v, pool, slots, past, nullptr);
            const bool moved  = tables && one.size() == zero.size() && !one.empty() && one[0].values != zero[0].values;
            const bool planned = built && d.plan(fake_addrs(d.graph()), dw::external_views(v), &err);
            const std::string tag = std::to_string(slots) + " slots, " + (split ? "split" : "combined") + " read";
            check(built && outside == 0u && shared == 0u,
                  tag + ": every slot's KV ring, compressed rows, tails and index keys are its own (" +
                      std::to_string(outside) + " outside, " + std::to_string(shared) + " shared): " + err);
            check(moved && zero[0].values == pool.read[0], tag + ": slot 1's tables are given, slot 0's as first set");
            check(planned, tag + ": the paged views plan the whole step: " + err);
        }
    }
}

// One slot pages nothing: the ring view and pool rows are the dense one slot views.
void check_one_slot_views(const std::string& repo) {
    dw::RankDriver   d;
    dw::StepViews    v;
    dw::KvPoolLayout pool;
    std::string      err;
    const bool       ok = d.compile(whole_options(repo, 1u, true), &err) && session_views(d.graph(), 1u, true, v, pool, err);
    bool             same = ok && !v.kv.empty();
    for (const dw::DenseKvVa& kv : v.kv) {
        const banz::binders::TensorArg r = dw::window_ring_view(kv);
        const banz::binders::TensorArg w = banz::binders::tensor_4d(kv.cache_va, ge::kTpcDtBf16, kv.kv_row, kv.ring, 1u, 1u);
        same = same && r.size == w.size && r.stride == w.stride && r.va == w.va && kv.pool_rows == pool.rows;
    }
    check(same, "one slot keeps the dense ring view and one slot's pool rows: " + err);
}

// ---- Async chains (BANZ_ASYNC_CHAIN=1) ----

// One step's async calls from log entry `from` on: launches, waits, synchronous chains, the most in flight at once and
// the drain rule broken (a lone launch, copy or synchronous chain while async chains are in flight, or the step's end)
// and chains freed while any is in flight.
struct AsyncWalk {
    size_t async = 0u, waits = 0u, sync = 0u, peak = 0u, undrained = 0u, freed_open = 0u;
};

AsyncWalk walk_async(const std::vector<std::string>& names, size_t from) {
    static const std::set<std::string> lone = {"launch_chain", "launch_prepared", "launch_tpc", "launch_mme",
                                               "memcpy_h2d", "collective"};
    AsyncWalk w;
    size_t    open = 0u;
    for (size_t i = from; i < names.size(); ++i) {
        if (names[i] == "launch_chain_async") w.peak = std::max(w.peak, ++open);
        w.async += names[i] == "launch_chain_async" ? 1u : 0u;
        w.waits += names[i] == "wait_chain" ? 1u : 0u;
        w.sync += names[i] == "launch_chain" ? 1u : 0u;
        w.undrained += lone.count(names[i]) > 0u && open > 0u ? 1u : 0u;
        w.freed_open += names[i] == "free_chain" && open > 0u ? 1u : 0u;
        if (names[i] == "wait_chain") open = 0u;
    }
    w.undrained += open;
    return w;
}

// One step of `d` on `port` under BANZ_ASYNC_CHAIN=`env` (unset after), with the async chains in flight at each hook
// read back added to `at_sync`; its log bytes go to `bytes`, its first log entry to `from`.
bool async_step(dw::RankDriver& d, banz::testing::RecordingPort& port, const char* env, size_t& at_sync,
                std::string& bytes, size_t& from) {
    banz::LiveStepBuffers b = d.buffers(kArenaVa);
    b.op_hooks.after = [inner = b.op_hooks.after, &port, &at_sync](const banz::OpDispatchRecord& op, std::string* e) {
        at_sync += port.in_flight;
        return inner(op, e);
    };
    const size_t at = port.log.bytes().size();
    from            = port.log.names().size();
    set_env("BANZ_ASYNC_CHAIN", env);
    const bool ok = d.executor().execute_live_step(d.request(), b).ok;
    set_env("BANZ_ASYNC_CHAIN", nullptr);
    bytes = port.log.bytes().substr(at);
    return ok;
}

// (a) BANZ_ASYNC_CHAIN=1 on an async port launches every chain the synchronous step does, none synchronously, with
// fewer waits than chains, and drains before every lone launch, hook read back and the step's end; (b) unset, or on
// a port without async chains, the step's log is byte for byte the synchronous one.
void check_async_chains(const std::string& repo) {
    dw::RankDriver d;
    size_t         reads = 0u;
    if (!sparse_driver(repo, d, reads, true)) return;
    banz::testing::RecordingPort port;
    port.chain_sync = true;
    d.executor().set_launch_port(&port);
    size_t      at_sync = 0u, from = 0u;
    std::string s0, s1, s2, s3, s4;
    bool        ok = async_step(d, port, nullptr, at_sync, s0, from) && async_step(d, port, nullptr, at_sync, s1, from);
    const size_t sync_chains = walk_async(port.log.names(), from).sync;
    ok = ok && async_step(d, port, "1", at_sync, s2, from);
    port.async_chain    = true;
    ok                  = ok && async_step(d, port, "1", at_sync, s3, from);
    const AsyncWalk a   = walk_async(port.log.names(), from);
    ok                  = ok && async_step(d, port, "0", at_sync, s4, from);
    check(ok && sync_chains > 0u && a.async == sync_chains && a.sync == 0u && a.waits > 0u && a.waits < a.async &&
              a.undrained == 0u && at_sync == 0u && port.in_flight == 0u,
          "(a) async chains: " + std::to_string(a.async) + " launched for " + std::to_string(sync_chains) +
              " synchronous, " + std::to_string(a.waits) + " waits, " + std::to_string(a.undrained) +
              " undrained, " + std::to_string(at_sync) + " in flight at a read back");
    check(ok && s2 == s1 && s4 == s1, "(b) unset, 0 or without an async port the step is the synchronous one");
    std::printf("async chains: %zu launched, %zu waits (synchronous: %zu waits), at most %zu in flight\n", a.async,
                a.waits, sync_chains, a.peak);
    d.executor().set_launch_port(nullptr);
}

// One BANZ_ASYNC_CHAIN=1 step of `d` on `port` with every expert block run as its own segment and no sync point (the
// long unsynced run of async chains); its first log entry goes to `from`.
bool free_run_step(dw::RankDriver& d, banz::testing::RecordingPort& port, size_t& from) {
    banz::LiveStepBuffers b = d.buffers(kArenaVa);
    b.op_hooks.skip         = nullptr;
    b.op_hooks.sync_after   = nullptr;
    from                    = port.log.names().size();
    set_env("BANZ_ASYNC_CHAIN", "1");
    const bool ok = d.executor().execute_live_step(d.request(), b).ok;
    set_env("BANZ_ASYNC_CHAIN", nullptr);
    return ok;
}

// A kernel epoch bump right after a step's first async chain, with the next segment a chain: it drains before the
// kept chains are freed, so nothing is freed while chains are in flight, and the step completes on new chains.
void check_async_epoch(const std::string& repo) {
    dw::RankDriver d;
    size_t         reads = 0u;
    if (!sparse_driver(repo, d, reads, true)) return;
    banz::testing::RecordingPort port;
    port.chain_sync  = true;
    port.async_chain = true;
    d.executor().set_launch_port(&port);
    size_t     from   = 0u;
    const bool one    = free_run_step(d, port, from);
    bool       bumped = false;
    port.before_call  = [&port, &bumped](int) {
        if (bumped || port.log.names().back() != "launch_chain_async") return;
        bumped = true;
        port.epoch += 1u;
    };
    const bool   two   = free_run_step(d, port, from);
    port.before_call   = nullptr;
    const size_t freed = banz::testing::count_calls(port.log.names(), from, port.log.names().size(), "free_chain");
    const size_t open  = walk_async(port.log.names(), from).freed_open;
    check(one && two && bumped && freed > 0u && open == 0u && port.freed_in_flight == 0u && port.in_flight == 0u,
          "a mid-step kernel epoch bump frees " + std::to_string(freed) + " chains, " + std::to_string(open) +
              " with chains in flight, " + std::to_string(port.freed_in_flight) + " of them in flight");
    d.executor().set_launch_port(nullptr);
}

// The long unsynced run: past kMaxAsyncChains in flight it is drained first.
void check_async_cap(const std::string& repo) {
    dw::RankDriver d;
    size_t         reads = 0u;
    if (!sparse_driver(repo, d, reads, true)) return;
    banz::testing::RecordingPort port;
    port.chain_sync  = true;
    port.async_chain = true;
    d.executor().set_launch_port(&port);
    size_t            from = 0u;
    const bool        ok   = free_run_step(d, port, from);
    const AsyncWalk   a    = walk_async(port.log.names(), from);
    check(ok && a.async > 32u && a.peak == 32u && port.max_in_flight == 32u && a.undrained == 0u,
          "at most 32 async chains in flight: " + std::to_string(a.async) + " launched, " + std::to_string(a.peak) +
              " at once");
    std::printf("async cap: %zu launched, %zu waits, at most %zu in flight\n", a.async, a.waits, a.peak);
    d.executor().set_launch_port(nullptr);
}

// ---- The seq_meta and list slab (write_meta's one H2D copy) ----

// Parts of `slab` (each layer's seq_meta and own list) that start off 256 B, before the previous part's end or end
// past the slab: 0 when no two parts share a byte.
size_t slab_overlaps(const banz::dsv41::meta::MetaSlab& slab) {
    std::vector<std::pair<size_t, size_t>> parts;
    for (size_t i = 0; i < slab.layers(); ++i) {
        const banz::dsv41::meta::LayerSlice& s = slab.slice(i);
        parts.emplace_back(s.seq_meta_offset, s.seq_meta_bytes);
        if (s.mask_bytes > 0u) parts.emplace_back(s.mask_offset, s.mask_bytes);
    }
    std::sort(parts.begin(), parts.end());
    size_t bad = 0u, end = 0u;
    for (const auto& [off, bytes] : parts) {
        bad += (off % 256u != 0u || off < end || off + bytes > slab.size()) ? 1u : 0u;
        end = off + bytes;
    }
    return bad;
}

// The exact layout: layer i's 16 B seq_meta at the running offset, its list right at the next 256 B, the slab the
// sum of the 256 B aligned parts.
bool slab_exact(const banz::dsv41::meta::MetaSlab& slab, const std::vector<banz::dsv41::meta::LayerBytes>& parts) {
    size_t at    = 0u;
    bool   exact = slab.layers() == parts.size();
    for (size_t i = 0; exact && i < parts.size(); ++i) {
        const banz::dsv41::meta::LayerSlice& s = slab.slice(i);
        exact = s.seq_meta_offset == at && s.seq_meta_bytes == 16u && s.mask_offset == at + 256u &&
                s.mask_bytes == parts[i].mask_bytes;
        at += 256u + (parts[i].mask_bytes + 255u) / 256u * 256u;
    }
    return exact && slab.size() == at;
}

// Packed in layer order, each layer's seq_meta sits at its own part and its list at the part it reads.
bool slab_packs(banz::dsv41::meta::MetaSlab& slab, const std::vector<dw::DenseKvVa>& kv, const std::vector<size_t>& lists) {
    namespace ss = banz::dsv41::session;
    bool ok = true;
    for (size_t i = 0; ok && i < kv.size(); ++i) {
        const std::vector<int32_t> seq{int32_t(i), 1, 2, 3}, list(kv[i].list_width, int32_t(1000u + i));
        const banz::dsv41::meta::LayerSlice& own = slab.slice(i);
        const banz::dsv41::meta::LayerSlice& to  = slab.slice(lists[i]);
        ok = ss::pack_meta(slab, lists, i, seq, list) &&
             std::memcmp(slab.data() + own.seq_meta_offset, seq.data(), 16u) == 0 &&
             std::memcmp(slab.data() + to.mask_offset, list.data(), list.size() * 4u) == 0;
    }
    const std::vector<int32_t> big(5u, 0);
    return ok && !ss::pack_meta(slab, lists, 0u, big, {}) && !ss::pack_meta(slab, lists, kv.size(), {}, {});
}

// Every sink layer of the whole 1214 in one slab, with and without the card indexer: no part shares a byte with
// another, the layout is exact, a shared list is its source's part (none without the indexer) and packing lands the
// bytes where the views point.
void check_meta_slab(const std::string& repo) {
    namespace ss = banz::dsv41::session;
    dw::RankDriver d;
    std::string    err;
    if (!d.compile(whole_options(repo, 1u, true), &err)) return check(false, "meta slab compile: " + err);
    const std::vector<dw::DenseKvVa> kv = dw::sink_layers(d.graph());
    for (const bool indexer : {false, true}) {
        const std::vector<size_t>                     lists = ss::list_slices(d.graph(), indexer, kv);
        const std::vector<banz::dsv41::meta::LayerBytes> parts = ss::meta_layout(kv, lists);
        banz::dsv41::meta::MetaSlab slab{std::span<const banz::dsv41::meta::LayerBytes>(parts)};
        size_t shared = 0u;
        for (size_t i = 0; i < lists.size(); ++i) shared += lists[i] != i && lists[lists[i]] == lists[i] ? 1u : 0u;
        const std::string tag = indexer ? "card indexer" : "host lists";
        check(!kv.empty() && slab_overlaps(slab) == 0u && slab_exact(slab, parts),
              tag + ": " + std::to_string(kv.size()) + " layers in " + std::to_string(slab.size()) +
                  " B, no shared byte, exact layout");
        check(indexer ? shared > 0u : shared == 0u, tag + ": " + std::to_string(shared) + " layers read a source's list");
        check(slab_packs(slab, kv, lists), tag + ": packed bytes land where the views point, oversize refused");
    }
}

// ---- Batched steps of several rows (session step_batch) ----

namespace ss = banz::dsv41::session;

// The chunk limits of the serving views under a `launch` row cap (the rank's max_bucket; its prefill chunk is at most
// that): a sink ring of the window plus one chunk (the read split), a ratio 2 compressor tail of tail_rows rows a slot.
ss::ChunkLimits limits_at(uint32_t launch) {
    const uint32_t chunk = std::min(ss::kPrefillChunk, launch);
    dw::StepViews  v;
    dw::DenseKvVa  kv;
    std::tie(kv.window, kv.ring) = std::tuple(ss::kWindow, ss::kWindow + chunk);
    v.kv.push_back(kv);
    dw::CompressorTailsVa t;
    std::tie(t.ratio, t.ring) = std::tuple(2u, ss::tail_rows(chunk));
    v.tails.push_back(t);
    return ss::chunk_limits(v, chunk, launch);
}

// The serving limits at the default 32 row cap.
ss::ChunkLimits serving_limits() {
    return limits_at(ss::kPrefillChunk);
}

void check_batch_buckets() {
    check(ss::bucket_for(4u, 4u) == 4u && ss::bucket_for(2u, 4u) == 4u && ss::bucket_for(2u, 0u) == 4u &&
              ss::bucket_for(5u, 4u) == 5u && ss::bucket_for(6u, 4u) == 6u && ss::bucket_for(7u, 4u) == 8u &&
              ss::bucket_for(1u, 0u) == 1u && ss::bucket_for(17u, 0u) == 24u,
          "a launch pads to the scheduler's bucket when it holds its rows, else to the smallest bucket that does");
    check(ss::bucket_for(4097u, 0u) == 0u && ss::bucket_for(3u, 5000u) == 0u, "no bucket past 4096 rows");
    std::vector<ss::BatchRow> rows;
    for (uint32_t s = 0; s < 40u; ++s) rows.push_back({s, 9, 1, true});
    std::vector<size_t> all(rows.size());
    for (size_t i = 0; i < all.size(); ++i) all[i] = i;
    const std::vector<ss::Launch> l = ss::launches(rows.data(), all, 4u, serving_limits());
    check(l.size() == 2u && l[0].at.size() == 32u && l[0].bucket == 32u && l[1].at.size() == 8u && l[1].bucket == 8u,
          "40 decode rows go in launches of 32 and 8 rows");
}

// Rows of `slot` at positions first .. first + count - 1, only the last wanting logits (a prefill chunk).
void add_chunk(std::vector<ss::BatchRow>& rows, uint32_t slot, int32_t first, int32_t count) {
    for (int32_t p = first; p < first + count; ++p) rows.push_back({slot, p, 100 + p, p + 1 == first + count});
}

// Every row index of `rows`, in order.
std::vector<size_t> all_of(const std::vector<ss::BatchRow>& rows) {
    std::vector<size_t> all(rows.size());
    for (size_t i = 0; i < all.size(); ++i) all[i] = i;
    return all;
}

// Distinct slots' decode rows and a slot's prefill rows run batched (a slot's rows together, in order); only rows at
// gapped positions stay serial, naming the kernels that pair rows by position; rows off the slots or the KV room are
// refused.
void check_batch_split() {
    const std::vector<ss::BatchRow> decode = {{3u, 40, 7, true}, {0u, 9, 8, true}, {1u, 300, 9, true}, {2u, 5, 1, true}};
    const ss::BatchSplit            d      = ss::split_rows(decode.data(), decode.size(), 4u);
    check(d.batched == std::vector<size_t>{0u, 1u, 2u, 3u} && d.serial.empty() && d.why.empty(),
          "four slots' decode rows run batched in their order");
    std::vector<ss::BatchRow> mixed = {{1u, 50, 3, true}, {2u, 0, 100, false}, {0u, 60, 4, true}};
    add_chunk(mixed, 2u, 1, 7);
    const ss::BatchSplit m = ss::split_rows(mixed.data(), mixed.size(), 4u);
    check(m.serial.empty() && m.batched.size() == 10u && m.batched[0] == 0u && m.batched[1] == 1u &&
              m.batched[2] == 3u && m.batched[8] == 9u && m.batched[9] == 2u,
          "a first prefill chunk beside decode rows runs batched, its rows together and in order");
    std::vector<ss::BatchRow> gapped = {{0u, 10, 1, true}, {1u, 3, 1, false}, {1u, 5, 1, true}};
    const ss::BatchSplit      g      = ss::split_rows(gapped.data(), gapped.size(), 4u);
    check(g.batched == std::vector<size_t>{0u} && g.serial == std::vector<size_t>{1u, 2u} &&
              g.why.find("banz_dsv41_kv_write_bf16") != std::string::npos,
          "a chunk at gapped positions stays serial, naming the kernels that pair rows by position");
    std::string err;
    const std::vector<ss::BatchRow> off = {{4u, 1, 1, true}}, neg = {{0u, -1, 1, true}}, far = {{0u, 4096, 1, true}};
    check(ss::check_rows(decode.data(), decode.size(), 4u, 4096u, err) && !ss::check_rows(off.data(), 1u, 4u, 4096u, err) &&
              !ss::check_rows(neg.data(), 1u, 4u, 4096u, err) && !ss::check_rows(far.data(), 1u, 4u, 4096u, err),
          "rows off the slots, below position 0 or past the KV room are refused");
}

// BANZ_DSV41_PREFILL_CHUNK: unset 32, a smaller count kept, a larger one capped at 32, anything else refused naming
// it; the tail rows a chunk needs (S >= chunk + ratio - 1, kTailAlign rows, at least 18).
void check_prefill_chunk_env() {
    uint32_t    c = 0u;
    std::string err;
    set_env("BANZ_DSV41_PREFILL_CHUNK", nullptr);
    bool ok = ss::prefill_chunk(c, err) && c == 32u;
    set_env("BANZ_DSV41_PREFILL_CHUNK", "16");
    ok = ok && ss::prefill_chunk(c, err) && c == 16u;
    set_env("BANZ_DSV41_PREFILL_CHUNK", "99999999999");
    ok = ok && ss::prefill_chunk(c, err) && c == 4096u;
    size_t refused = 0u;
    for (const char* bad : {"0", "", "x", "-4", "12x"}) {
        set_env("BANZ_DSV41_PREFILL_CHUNK", bad);
        refused += !ss::prefill_chunk(c, err) && err.find("BANZ_DSV41_PREFILL_CHUNK") != std::string::npos ? 1u : 0u;
    }
    set_env("BANZ_DSV41_PREFILL_CHUNK", nullptr);
    check(ok && refused == 5u, "BANZ_DSV41_PREFILL_CHUNK: unset 32, 16 kept, past 32 capped; 0, empty, x, -4, 12x refused");
    check(ss::tail_rows(32u) == 36u && ss::tail_rows(15u) == 20u && ss::tail_rows(1u) == 18u,
          "tail rows: 36 for the 32 row chunk, 20 for 15, never under 18");
    check(ss::launch_rows_max(4u, 32u) == 32u && ss::launch_rows_max(4u, 1u) == 4u && ss::launch_rows_max(0u, 0u) == 1u &&
              ss::bucket_for(ss::launch_rows_max(4u, 32u), 0u) == 32u,
          "the serving hook plans every bucket up to a prefill chunk's (32 rows at 4 slots), not just the decode rows'");
}

// A 32 row prefill chunk under the card indexer, at position 0 and at 2048 (past the window, so its rows wrap the
// ring): the session views (read split, indexer) give 32 row chunk limits, and the chunk runs as one 32 row launch in
// order, no row serial (no fallback).
void check_prefill_chunk32(const std::string& repo) {
    dw::RankDriver   d;
    dw::StepViews    v;
    dw::KvPoolLayout pool;
    std::string      err;
    const bool ok = d.compile(whole_options(repo, 1u, true), &err) && session_views(d.graph(), 4u, true, v, pool, err);
    check(ok && !v.indexer.empty(), "the indexer's session views plan for the 32 row chunk check: " + err);
    if (!ok) return;
    const ss::ChunkLimits l = ss::chunk_limits(v, ss::kPrefillChunk);
    check(l.chunk == 32u && l.tail_room >= 32u && l.ring == 160u && l.ring_room == 32u,
          "the session views hold a 32 row chunk: tail room " + std::to_string(l.tail_room) + ", ring " +
              std::to_string(l.ring) + ", ring room " + std::to_string(l.ring_room));
    for (const int32_t first : {0, 2048}) {
        std::vector<ss::BatchRow> rows;
        add_chunk(rows, 1u, first, 32);
        const ss::BatchSplit          s  = ss::split_rows(rows.data(), rows.size(), 4u);
        const std::vector<ss::Launch> ls = ss::launches(rows.data(), s.batched, 0u, l);
        check(s.serial.empty() && s.why.empty() && ls.size() == 1u && ls[0].bucket == 32u && ls[0].at == all_of(rows),
              "a 32 row chunk at position " + std::to_string(first) +
                  " under the card indexer runs as one 32 row launch, no row serial");
    }
}

// Mismatches of launches `ls` of `rows`: a launch past 32 rows or its bucket, a slot with two pieces in one launch, a
// slot's rows out of position order across launches, a row not in exactly one launch.
size_t bad_pieces(const std::vector<ss::BatchRow>& rows, const std::vector<ss::Launch>& ls) {
    std::vector<int32_t> last(8u, -1);
    std::vector<size_t>  seen(rows.size(), 0u);
    size_t               bad = 0u;
    for (const ss::Launch& l : ls) {
        std::vector<uint32_t> runs;
        bad += l.at.size() > 32u || l.bucket < l.at.size() ? 1u : 0u;
        for (size_t j = 0; j < l.at.size(); ++j) {
            const ss::BatchRow& w    = rows[l.at[j]];
            const bool          same = j > 0u && rows[l.at[j - 1u]].slot_id == w.slot_id;
            bad += !same && std::find(runs.begin(), runs.end(), w.slot_id) != runs.end() ? 1u : 0u;
            if (!same) runs.push_back(w.slot_id);
            bad += w.position <= last[w.slot_id] ? 1u : 0u;
            last[w.slot_id] = w.position;
            ++seen[l.at[j]];
        }
    }
    for (const size_t n : seen) bad += n == 1u ? 0u : 1u;
    return bad;
}

// A 100 row prompt at position 2000 beside three decode rows runs in pieces of 32, 32, 32 and 4 (5 launches), every
// launch at most 32 rows and one piece a slot, the slot's pieces in order; with a ring of the window alone (no read
// split) a chunk from 120 runs its 8 rows below the ring together, then a row a launch past it.
void check_prefill_pieces() {
    std::vector<ss::BatchRow> rows = {{0u, 70, 5, true}, {1u, 9, 6, true}, {3u, 300, 7, true}};
    add_chunk(rows, 2u, 2000, 100);
    const ss::BatchSplit          s  = ss::split_rows(rows.data(), rows.size(), 4u);
    const std::vector<ss::Launch> ls = ss::launches(rows.data(), s.batched, 4u, serving_limits());
    const size_t                  bad = bad_pieces(rows, ls);
    check(s.serial.empty() && ls.size() == 5u && ls[0].at.size() == 3u && ls[4].at.size() == 4u && bad == 0u,
          "a 100 row prompt beside 3 decode rows: 5 launches of whole pieces in order (" + std::to_string(bad) +
              " wrong)");
    ss::ChunkLimits narrow = serving_limits();
    std::tie(narrow.ring, narrow.ring_room) = std::tuple(ss::kWindow, 1u);
    std::vector<ss::BatchRow> wrap;
    add_chunk(wrap, 1u, 120, 10);
    const std::vector<ss::Launch> lw = ss::launches(wrap.data(), all_of(wrap), 0u, narrow);
    check(lw.size() == 3u && lw[0].at.size() == 8u && lw[1].at.size() == 1u && lw[2].at.size() == 1u &&
              bad_pieces(wrap, lw) == 0u,
          "a window ring alone: a chunk from 120 runs 8 rows below the ring, then a row a launch");
}

using RowSpans = std::vector<std::pair<uint32_t, uint32_t>>;  // {first pool row, rows}

// Spans of `spans` that overlap `rows` pool rows from `at`.
size_t overlaps(const RowSpans& spans, uint32_t at, uint32_t rows) {
    size_t n = 0u;
    for (const auto& [lo, len] : spans) n += at < lo + len && lo < at + rows ? 1u : 0u;
    return n;
}

// Mismatches of the widened layout `wide` against `base` (160 row rings over `layers`): a ring overlapping another
// ring's region or a compressed block of a write table, a table that changed length or the gaps between its entries
// (its blocks' order), and the pool not one block a ring longer.
size_t bad_widened(const std::vector<dw::DenseKvVa>& layers, const dw::KvPoolLayout& base,
                   const dw::KvPoolLayout& wide) {
    RowSpans spans;
    for (size_t i = 0; i < layers.size(); ++i) {
        const uint32_t w = layers[i].ratio > 0u ? 128u / layers[i].ratio : 0u;
        for (const int32_t b : wide.write[i]) spans.emplace_back(uint32_t(b) * w, w);
    }
    size_t bad = spans.empty() || wide.rows != base.rows + 128u * uint32_t(layers.size()) ? 1u : 0u;
    for (size_t i = 0; i < layers.size(); ++i) {
        RowSpans others;
        for (size_t j = 0; j < layers.size(); ++j) {
            if (j != i) others.emplace_back(wide.ring_row[j], 256u);
        }
        bad += overlaps(spans, wide.ring_row[i], 160u) + overlaps(others, wide.ring_row[i], 160u);
        bad += wide.read[i].size() == base.read[i].size() && wide.write[i].size() == base.write[i].size() ? 0u : 1u;
        for (size_t k = 1; k < wide.write[i].size() && k < base.write[i].size(); ++k) {
            bad += wide.write[i][k] - wide.write[i][0] == base.write[i][k] - base.write[i][0] ? 0u : 1u;
        }
    }
    return bad;
}

// widen_rings on the session's layout: every ring region holds the window plus a chunk (160 rows) clear of every
// other ring and every compressed block, the pool grows by a block a ring, each table keeps its blocks' order; a 128
// row ring leaves the layout as it was.
void check_widen_rings(const std::string& repo) {
    dw::RankDriver d;
    std::string    err;
    const bool     ok = d.compile(whole_options(repo, 1u, true), &err);
    check(ok, "the whole step compiles for the ring widening check: " + err);
    if (!ok) return;
    std::vector<dw::DenseKvVa> layers = dw::sink_layers(d.graph());
    for (dw::DenseKvVa& kv : layers) kv.read_split = true;
    dw::KvPoolLayout base;
    const bool       laid = dw::kv_pool_layout(layers, 4096u, false, base, &err);
    dw::KvPoolLayout same = base, wide = base;
    const bool       grew = laid && ss::widen_rings(same, layers, 128u, err) && ss::widen_rings(wide, layers, 160u, err);
    check(grew && same.rows == base.rows && same.ring_row == base.ring_row && same.read == base.read,
          "a 128 row ring keeps the layout: " + err);
    if (!grew) return;
    const size_t bad = bad_widened(layers, base, wide);
    check(bad == 0u, "160 row rings: each clear of every other region over " + std::to_string(layers.size()) +
                         " sink layers (" + std::to_string(bad) + " wrong)");
}

// Fake device memory for a bucket's own buffers, far from the rank's.
ss::TakeFn bump_take(Bump& m) {
    return [&m](uint64_t bytes) { return m.take(bytes); };
}

// The rank's one row views of `slots` slots (as the session sets them up) and a bucket of `rows` launch rows over them.
bool rank_and_bucket(const std::string& repo, dw::RankDriver& d, dw::StepViews& one, dw::KvPoolLayout& pool,
                     ss::BucketPlan& b, uint32_t rows, Bump& m, std::string& err, uint32_t slots = 4u) {
    if (!d.compile(whole_options(repo, 1u, true), &err) || !session_views(d.graph(), slots, true, one, pool, err)) {
        return false;
    }
    return ss::bucket_views(one, ss::list_slices(d.graph(), true, one.kv), rows, bump_take(m), b, err);
}

// Launch row j's part of each batched table, as a one row TableWrite.
std::vector<dw::TableWrite> row_part(const std::vector<dw::TableWrite>& w, size_t j, size_t rows) {
    std::vector<dw::TableWrite> out;
    for (const dw::TableWrite& t : w) {
        const size_t n = t.values.size() / rows;
        out.push_back({t.va, std::vector<int32_t>(t.values.begin() + std::ptrdiff_t(j * n),
                                                  t.values.begin() + std::ptrdiff_t((j + 1u) * n))});
    }
    return out;
}

// Launch row j's tables (slot `slot`) equal to its slot's one row tables and every block inside its slot's slice; a
// padding row's (slot -1) every entry -1. Mismatches and bytes outside are counted.
size_t bad_row(const dw::StepViews& v, const dw::KvPoolLayout& pool, const std::vector<dw::TableWrite>& w, size_t j,
               size_t rows, int32_t slot) {
    const std::vector<dw::TableWrite> part = row_part(w, j, rows);
    std::vector<dw::TableWrite>       own;
    size_t                            bad = 0u;
    if (slot < 0) {
        for (const dw::TableWrite& t : part) bad += t.values.size() - size_t(std::count(t.values.begin(), t.values.end(), -1));
        return part.empty() ? 1u : bad;
    }
    if (!dw::slot_tables(v, pool, uint32_t(slot), own, nullptr) || own.size() != part.size()) return 1u;
    std::vector<Span> spans;
    for (size_t t = 0; t < part.size(); ++t) {
        bad += part[t].values == own[t].values && part[t].va == own[t].va ? 0u : 1u;
        table_spans(v, pool, part[t], uint32_t(slot), spans);
    }
    for (const Span& s : spans) bad += (s.lo < s.in_lo || s.hi > s.in_hi) ? 1u : 0u;
    return bad;
}

// Launch rows at positions {5, -1, 9, -1} of sink layer `kv`: rows 0 and 2 the one row step's seq_meta and list
// (kv_meta) at their row's stride, rows 1 and 3 padding; the host's entries a row (the ring part under the card's
// top-k on a compressed layer) and the copies that land them. Mismatches are counted.
size_t bad_meta(const dw::DenseKvVa& kv, bool card_topk) {
    const std::vector<int32_t> pos = {5, -1, 9, -1};
    std::vector<int32_t>       seq, list, s, l;
    size_t                     host = 0u, bad = 0u;
    std::string                err;
    if (!ss::layer_meta(kv, pos, card_topk, seq, list, host, err) || seq.size() != 16u ||
        list.size() != pos.size() * kv.list_width) {
        return 1u;
    }
    for (size_t j = 0; j < pos.size(); ++j) {
        if (pos[j] >= 0 && !ss::kv_meta(kv, pos[j], card_topk, s, l, err)) return 1u;
        if (pos[j] < 0) std::tie(s, l) = std::pair{std::vector<int32_t>{0, -1, 0, 0}, std::vector<int32_t>(host, -1)};
        l.resize(kv.list_width, -1);
        bad += std::equal(s.begin(), s.end(), seq.begin() + std::ptrdiff_t(j * 4u)) ? 0u : 1u;
        bad += std::equal(l.begin(), l.end(), list.begin() + std::ptrdiff_t(j * kv.list_width)) ? 0u : 1u;
    }
    const size_t want    = card_topk && dw::reads_compressed(kv) ? kv.window : kv.list_width;
    const auto   copies  = ss::list_copies(kv.list_width, pos.size(), host);
    const bool   one     = host == kv.list_width && copies.size() == 1u && copies[0].second == list.size();
    const bool   per_row = host < kv.list_width && copies.size() == pos.size() &&
                         copies[3].first == 3u * kv.list_width && copies[3].second == host;
    return bad + (host == want ? 0u : 1u) + (one || per_row ? 0u : 1u);
}

// A 4 row bucket's tables: m = 2 padded to 4 (slots 2 and 0, then two padding rows) and m = 4 (slots 3, 1, 0, 2) give
// each real row its slot's tables, every block inside that slot's slice, and a padding row no block; the padding slot
// (4) is past every ring and tail view's slots; the bucket's tables, seq_meta, lists and candidates are its own while
// its KV pool, rings, key pools and tails are the rank's.
void check_batch_tables(const std::string& repo) {
    dw::RankDriver   d;
    dw::StepViews    one;
    dw::KvPoolLayout pool;
    ss::BucketPlan   b;
    Bump             m{0x0000020000000000ull};
    std::string      err;
    const bool       ok = rank_and_bucket(repo, d, one, pool, b, 4u, m, err);
    check(ok, "a 4 row bucket's views are built: " + err);
    if (!ok) return;
    std::vector<dw::TableWrite> two, four;
    const bool tables = dw::batch_slot_tables(b.views, pool, {2, 0, -1, -1}, two, &err) &&
                        dw::batch_slot_tables(b.views, pool, {3, 1, 0, 2}, four, &err);
    const size_t bad2 = tables ? bad_row(b.views, pool, two, 0u, 4u, 2) + bad_row(b.views, pool, two, 1u, 4u, 0) +
                                     bad_row(b.views, pool, two, 2u, 4u, -1) + bad_row(b.views, pool, two, 3u, 4u, -1)
                               : 1u;
    size_t bad4 = tables ? 0u : 1u;
    for (size_t j = 0; tables && j < 4u; ++j) bad4 += bad_row(b.views, pool, four, j, 4u, std::array{3, 1, 0, 2}[j]);
    check(tables && bad2 == 0u, "m = 2 padded to 4: each real row its slot's tables, padding rows no block (" +
                                    std::to_string(bad2) + " wrong): " + err);
    check(tables && bad4 == 0u, "m = 4: every row's blocks inside its own slot (" + std::to_string(bad4) + " wrong)");
    std::vector<dw::TableWrite> none;
    check(!dw::batch_slot_tables(b.views, pool, {}, none, nullptr) && !dw::batch_slot_tables(b.views, pool, {0, 4}, none, nullptr),
          "no rows or a slot past the views is refused");
    bool past = true, own = true, shared = true;
    for (size_t i = 0; i < b.views.kv.size(); ++i) {
        const dw::DenseKvVa &k = b.views.kv[i], &o = one.kv[i];
        past   = past && k.slots == 4u && k.table_rows == 4u;
        own    = own && k.block_va != o.block_va && k.meta_va != o.meta_va && k.mask_va != o.mask_va &&
              (o.table_va == 0u ? k.table_va == 0u : k.table_va != o.table_va);
        shared = shared && k.pool_va == o.pool_va && k.cache_va == o.cache_va && k.pool_rows == o.pool_rows;
    }
    for (const dw::CompressorTailsVa& t : b.views.tails) past = past && t.slots == 4u;
    for (size_t i = 0; i < b.views.indexer.size(); ++i) {
        const dw::IndexerVa &x = b.views.indexer[i], &o = one.indexer[i];
        own    = own && x.cand_va != o.cand_va && x.table_va != o.table_va && x.table_rows == 4u;
        shared = shared && x.keys_va == o.keys_va && x.blocks == o.blocks;
    }
    check(past, "the padding slot 4 is past every ring and tail view's 4 slots (the writers leave it untouched)");
    check(own && shared, "the bucket's tables, seq_meta, lists and candidates are its own; KV, rings and key pools the rank's");
    size_t meta_bad = 0u;
    for (const dw::DenseKvVa& kv : b.views.kv) meta_bad += bad_meta(kv, true) + bad_meta(kv, false);
    check(meta_bad == 0u, "each launch row's seq_meta {4, rows} and list {width, rows} at its stride, padding {0, -1, 0, 0} "
                          "and -1 entries, the card's top-k part left to the card (" + std::to_string(meta_bad) + " wrong)");
}

// A one row step input of `bytes` bytes, all `fill`.
ss::Inputs row_inputs(const act::ActivationPlan& plan, uint8_t fill, int32_t p, int32_t slot, int32_t token) {
    ss::Inputs in;
    for (const act::PlannedBuffer& b : plan.buffers) {
        if (b.kind == act::Role::StepIn) in[b.name] = ss::Bytes(b.bytes, fill);
    }
    in["step.positions"] = ss::raw_bytes(std::vector<int32_t>{p});
    in["step.row_slots"] = ss::raw_bytes(std::vector<int32_t>{slot});
    in["step.token_ids"] = ss::raw_bytes(std::vector<int32_t>{token});
    return in;
}

// A 4 row bucket plans the whole step (card indexer) over its views and the rank's kernels; m = 2 padded to 4 merges
// its rows' step inputs (positions {7, 3, -1, -1}, row slots {2, 0, 4, 4}), every step input a row each; step.logits
// holds a vocab shard a row, row major; an input off its shape is refused naming it.
void check_batch_plan(const std::string& repo) {
    dw::RankDriver   d;
    dw::StepViews    one;
    dw::KvPoolLayout pool;
    ss::BucketPlan   b;
    Bump             m{0x0000020000000000ull};
    std::string      err;
    bool ok = rank_and_bucket(repo, d, one, pool, b, 4u, m, err) && d.plan(fake_addrs(d.graph()), dw::external_views(one), &err);
    ok      = ok && b.driver.compile(whole_options(repo, 4u, true), &err) && b.driver.share_kernels(d, &err) &&
         b.driver.plan(fake_addrs(b.driver.graph()), dw::external_views(b.views), &err);
    check(ok && b.driver.rows() == 4u, "a 4 row bucket plans the whole step over its views: " + err);
    if (!ok) return;
    const act::ActivationPlan& p1 = d.activation_plan();
    std::vector<ss::Inputs>    rows{row_inputs(p1, 1u, 7, 2, 11), row_inputs(p1, 1u, 3, 0, 12)};
    rows.push_back(ss::padding_row(rows[0], 4u));
    rows.push_back(ss::padding_row(rows[0], 4u));
    ss::Inputs in;
    const bool merged = ss::merge_rows(rows, b.driver.activation_plan(), in, err);
    check(merged && in["step.positions"] == ss::raw_bytes(std::vector<int32_t>{7, 3, -1, -1}) &&
              in["step.row_slots"] == ss::raw_bytes(std::vector<int32_t>{2, 0, 4, 4}) &&
              in["step.token_ids"] == ss::raw_bytes(std::vector<int32_t>{11, 12, 0, 0}),
          "m = 2 padded to 4: positions, row slots and tokens a launch row each, padding at -1 and slot 4: " + err);
    size_t per_row = 0u, ins = 0u;
    for (const act::PlannedBuffer& buf : b.driver.activation_plan().buffers) {
        if (buf.kind != act::Role::StepIn) continue;
        const act::PlannedBuffer* o = p1.find(buf.name);
        ins += 1u;
        per_row += o != nullptr && buf.bytes == 4u * o->bytes ? 1u : 0u;
    }
    std::printf("batched step inputs: %zu of %zu hold a row each at 4 rows\n", per_row, ins);
    const act::PlannedBuffer* l4 = b.driver.activation_plan().find("step.logits");
    const act::PlannedBuffer* l1 = p1.find("step.logits");
    uint64_t                  off = 0u, len = 0u;
    check(l4 != nullptr && l1 != nullptr && l4->bytes == 4u * l1->bytes && uint64_t(l4->row_elems) * 4u == l1->bytes &&
              ss::logit_row(l4->bytes, 4u, 3u, off, len) && len == l1->bytes && off == 3u * len,
          "step.logits holds a vocab shard a launch row, row major");
    rows[1]["step.positions"] = ss::Bytes(8u, 0u);
    check(!ss::merge_rows(rows, b.driver.activation_plan(), in, err) && err.find("step.positions") != std::string::npos,
          "a step input off its shape is refused naming it: " + err);
}

// Launch row j's value c of a merged step input as its kernel indexes it: step.ffn_pre is the attention collapse's
// pre, F32 {R, 4} with the row fastest (tpc_arg_bind_dsv4.cpp rule_dsv4_hc_norm_q32: value c of row j at j + R * c);
// every other step input holds its rows one after another.
ss::Bytes kernel_row(const ss::Bytes& merged, const std::string& name, size_t rows, size_t j) {
    const size_t per = merged.size() / rows;
    ss::Bytes    out(per, 0u);
    if (name != "step.ffn_pre") {
        std::memcpy(out.data(), merged.data() + j * per, per);
        return out;
    }
    for (size_t c = 0; c < per / 4u; ++c) std::memcpy(out.data() + c * 4u, merged.data() + (c * rows + j) * 4u, 4u);
    return out;
}

// One launch of `bucket` rows (4 by default) at position `p`: the chat slots in `live` (in order) on one prompt (token
// 671), then padding rows (chat slot `bucket`, past the views' slots) for the slots that finished, each row's
// text_row plus `extra` (the other step inputs), merged for `plan`. Launch row j's slot goes to `slots` (-1 for
// padding).
bool batch_launch(const dw::StepViews& one, uint32_t hc, int32_t p, const std::vector<uint32_t>& live,
                  const ss::Inputs& extra, const act::ActivationPlan& plan, std::vector<ss::Inputs>& rows,
                  std::vector<int32_t>& slots, ss::Inputs& merged, std::string& err, uint32_t bucket = 4u) {
    rows.clear();
    slots.clear();
    for (const uint32_t s : live) {
        rows.push_back(ss::text_row(one, hc, p, 671, s));
        rows.back().insert(extra.begin(), extra.end());
        slots.push_back(int32_t(s));
    }
    while (rows.size() < bucket) {
        rows.push_back(ss::padding_row(rows.front(), bucket));
        slots.push_back(-1);
    }
    return ss::merge_rows(rows, plan, merged, err);
}

// Mismatches of one merged launch: each launch row's every step input, read as its kernel indexes it, against the row's
// own bytes; the identity pre mix {1, 0, 0, 0} on every row (padding too); positions p and -1, slots and the padding
// slot (the launch's rows: past every view's slots).
size_t bad_launch(const std::vector<ss::Inputs>& rows, const std::vector<int32_t>& slots, const ss::Inputs& merged,
                  int32_t p) {
    const int32_t pad_slot = static_cast<int32_t>(rows.size());
    size_t                  bad = 0u;
    const std::vector<float> identity{1.0f, 0.0f, 0.0f, 0.0f};
    for (size_t j = 0; j < rows.size(); ++j) {
        for (const auto& [name, bytes] : merged) {
            const auto it = rows[j].find(name);
            bad += it == rows[j].end() || kernel_row(bytes, name, rows.size(), j) != it->second ? 1u : 0u;
        }
        const auto pre = merged.find("step.ffn_pre");
        bad += pre == merged.end() || kernel_row(pre->second, pre->first, rows.size(), j) != ss::raw_bytes(identity);
        const int32_t pos = slots[j] < 0 ? -1 : p, slot = slots[j] < 0 ? pad_slot : slots[j];
        bad += kernel_row(merged.at("step.positions"), "", rows.size(), j) != ss::raw_bytes(std::vector<int32_t>{pos});
        bad += kernel_row(merged.at("step.row_slots"), "", rows.size(), j) != ss::raw_bytes(std::vector<int32_t>{slot});
    }
    return bad;
}

// The B=4 decode of one prompt on 4 chat slots, positions 0 to 25 (past the 18 row compressor tail ring), slot 1
// finishing at position 22: every launch row reads its own position, slot, compressor RoPE positions and engram
// inputs, and the identity pre mix, the way its kernels index them (the pre mix was merged row major, so launch row 0
// read {1, 1, 1, 1} and rows 1 to 3 zeros: their layer 0 attention ran on a zero stream), and its logits at its row.
// The rank's one row plan of `rows` chat slots and a planned bucket of `rows` launch rows over its views (the batched
// rows checks: 4 rows and slots, or the live B = 8 shape).
struct BucketN {
    uint32_t         rows = 4u;
    dw::RankDriver   d;
    dw::StepViews    one;
    dw::KvPoolLayout pool;
    ss::BucketPlan   b;
    ss::Inputs       extra;  // the engram rows, which only a card's engram host gathers
};

bool plan_bucket(const std::string& repo, BucketN& k, Bump& m, std::string& err) {
    bool ok = rank_and_bucket(repo, k.d, k.one, k.pool, k.b, k.rows, m, err, k.rows) &&
              k.d.plan(fake_addrs(k.d.graph()), dw::external_views(k.one), &err);
    ok = ok && k.b.driver.compile(whole_options(repo, k.rows, true), &err) && k.b.driver.share_kernels(k.d, &err) &&
         k.b.driver.plan(fake_addrs(k.b.driver.graph()), dw::external_views(k.b.views), &err);
    if (!ok) return false;
    for (const auto& x : row_inputs(k.d.activation_plan(), 0u, 0, 0, 0)) {
        if (x.first.find(".eg_rows") != std::string::npos) k.extra.insert(x);
    }
    return true;
}

// The chat slots of `mask` (bit s: slot s live) among the first `n`, in slot order.
std::vector<uint32_t> live_slots(uint32_t mask, uint32_t n = 4u) {
    std::vector<uint32_t> live;
    for (uint32_t s = 0; s < n; ++s) {
        if ((mask >> s) & 1u) live.push_back(s);
    }
    return live;
}

void check_batch_rows(const std::string& repo) {
    BucketN     k;
    Bump        m{0x0000030000000000ull};
    std::string err;
    const bool  ok = plan_bucket(repo, k, m, err);
    check(ok, "a 4 row bucket plans for the batched rows check: " + err);
    if (!ok) return;
    const act::ActivationPlan& plan = k.b.driver.activation_plan();
    const uint32_t             hc   = k.d.graph().spec().residual.hc_mult;
    size_t                     bad = 0u, merged_ok = 0u;
    for (int32_t p = 0; p <= 25; ++p) {
        std::vector<ss::Inputs> rows;
        std::vector<int32_t>    slots;
        ss::Inputs              in;
        const bool merged = batch_launch(k.one, hc, p, live_slots(p >= 22 ? 0xDu : 0xFu), k.extra, plan, rows, slots,
                                         in, err);
        merged_ok += merged ? 1u : 0u;
        bad += merged ? bad_launch(rows, slots, in, p) : 1u;
    }
    const act::PlannedBuffer* l4  = plan.find("step.logits");
    uint64_t                  off = 0u, len = 0u;
    for (uint32_t j = 0; j < 4u; ++j) {
        bad += l4 != nullptr && ss::logit_row(l4->bytes, 4u, j, off, len) && off == j * len ? 0u : 1u;
    }
    check(hc == 4u && merged_ok == 26u && bad == 0u,
          "B=4 positions 0 to 25, slot 1 done at 22: every launch row reads its own inputs and the identity pre mix (" +
              std::to_string(bad) + " wrong): " + err);
}

// Mismatches of the drain launches of planned bucket `k` at position 23 over every live set of its k.rows slots:
// each launch row's merged inputs (bad_launch) and its own slot's tables, padding rows none (bad_row); `cases` counts
// the live sets.
size_t drain_mismatches(BucketN& k, size_t& cases, std::string& err) {
    const act::ActivationPlan& plan = k.b.driver.activation_plan();
    const uint32_t             hc   = k.d.graph().spec().residual.hc_mult;
    size_t                     bad  = 0u;
    for (uint32_t mask = 1u; mask < (1u << k.rows); ++mask, ++cases) {
        std::vector<ss::Inputs>     rows;
        std::vector<int32_t>        slots;
        std::vector<dw::TableWrite> tables;
        ss::Inputs                  in;
        const bool ok_rows = batch_launch(k.one, hc, 23, live_slots(mask, k.rows), k.extra, plan, rows, slots, in, err,
                                          k.rows) &&
                             dw::batch_slot_tables(k.b.views, k.pool, slots, tables, &err);
        bad += ok_rows ? bad_launch(rows, slots, in, 23) : 1u;
        for (size_t j = 0; ok_rows && j < slots.size(); ++j) bad += bad_row(k.b.views, k.pool, tables, j, k.rows, slots[j]);
    }
    return bad;
}

// The Wave 7 B=4 drain tail (slot 0 done first, slots 1 to 3 then stepping with one padding row, slot 3 at launch row
// 2 beside it) and every other way 1 to 3 of 4 slots finish on one step: at position 23, for each live set, every
// launch row reads its own merged inputs and its own slot's tables, padding rows none (drain_mismatches).
void check_drain_launches(const std::string& repo) {
    BucketN     k;
    Bump        m{0x0000040000000000ull};
    std::string err;
    const bool  ok = plan_bucket(repo, k, m, err);
    check(ok, "a 4 row bucket plans for the drain tail check: " + err);
    if (!ok) return;
    size_t       cases = 0u;
    const size_t bad   = drain_mismatches(k, cases, err);
    check(cases == 15u && bad == 0u, "B=4 at position 23, every live set of 4 slots (slots 1, 2, 3 and one padding row "
                                     "among them): each launch row its own inputs and its own slot's tables (" +
                                         std::to_string(bad) + " wrong): " + err);
}

// The Wave 8 B=8 drain (live: slot 0 done first, slots 1 to 7 stepping at position 23 beside one padding row, slots
// 5, 6 and 7 at launch rows 4 to 6 emitting 9361 where slots 1 to 4 emitted EOS) and every other live set of 8 slots:
// each launch row its own inputs and its own slot's tables, padding rows none, so the host gives the upper launch
// rows nothing the lower ones lack.
void check_drain_launches8(const std::string& repo) {
    BucketN     k;
    Bump        m{0x0000050000000000ull};
    std::string err;
    k.rows        = 8u;
    const bool ok = plan_bucket(repo, k, m, err);
    check(ok, "an 8 row bucket of 8 slots plans for the B=8 drain check: " + err);
    if (!ok) return;
    size_t       cases = 0u;
    const size_t bad   = drain_mismatches(k, cases, err);
    check(cases == 255u && bad == 0u, "B=8 at position 23, every live set of 8 slots (slots 1 to 7 and one padding row "
                                      "among them): each launch row its own inputs and its own slot's tables (" +
                                          std::to_string(bad) + " wrong): " + err);
}

// Decode rows of the chat slots in `live` at position `p` (the scheduler's order), each wanting logits.
std::vector<ss::BatchRow> decode_rows(const std::vector<uint32_t>& live, int32_t p) {
    std::vector<ss::BatchRow> rows;
    for (const uint32_t s : live) rows.push_back({s, p, 16, true});
    return rows;
}

// Launch `l` of the decode rows `rows` in a 4 row bucket: real row j at launch row j with its slot and position,
// padding rows after them at slot -1 and position -1, and one logits run over the real rows.
size_t bad_drain_launch(const std::vector<ss::BatchRow>& rows, const ss::Launch& l) {
    const std::vector<int32_t> slots = ss::launch_slots(rows.data(), l), pos = ss::launch_positions(rows.data(), l);
    size_t                     bad   = slots.size() == 4u && pos.size() == 4u ? 0u : 1u;
    for (size_t j = 0; bad == 0u && j < 4u; ++j) {
        const bool real = j < rows.size();
        bad += slots[j] != (real ? int32_t(rows[j].slot_id) : -1) || pos[j] != (real ? rows[j].position : -1) ? 1u : 0u;
        bad += real && l.at[j] != j ? 1u : 0u;
    }
    using Runs = std::vector<std::pair<size_t, size_t>>;
    return bad + (ss::logit_runs(rows.data(), l) == Runs{{0u, rows.size()}} ? 0u : 1u);
}

// After 1 to 3 of 4 slots finish on one step (every live set, slot 3 among them or not), the rest run in one 4 row
// launch at the scheduler's padded bucket, no row serial, each logits row read back to the row that wants it.
void check_drain_rows() {
    size_t bad = 0u;
    for (uint32_t mask = 1u; mask < 16u; ++mask) {
        const std::vector<ss::BatchRow> rows  = decode_rows(live_slots(mask), 23);
        const ss::BatchSplit            split = ss::split_rows(rows.data(), rows.size(), 4u);
        const std::vector<ss::Launch>   ls    = ss::launches(rows.data(), split.batched, 4u, serving_limits());
        const bool one = split.serial.empty() && ls.size() == 1u && ls[0].bucket == 4u && ls[0].at.size() == rows.size();
        bad += one ? bad_drain_launch(rows, ls[0]) : 1u;
    }
    check(bad == 0u, "every live set of 4 slots after a shared finish: one 4 row launch, each row its own slot, "
                     "position and logits row (" + std::to_string(bad) + " wrong)");
}

// Only rows wanting logits are read back, consecutive ones in one run; a prefill chunk reads its last row alone.
void check_logit_runs() {
    const std::vector<ss::BatchRow> rows = {{0u, 1, 1, true}, {1u, 1, 1, false}, {2u, 1, 1, true}, {3u, 1, 1, true}};
    const ss::Launch                l{{0u, 1u, 2u, 3u}, 4u};
    using Runs = std::vector<std::pair<size_t, size_t>>;
    check(ss::logit_runs(rows.data(), l) == Runs{{0u, 1u}, {2u, 2u}}, "rows 0, 2 and 3 want logits: runs {0, 1}, {2, 2}");
    std::vector<ss::BatchRow> chunk;
    add_chunk(chunk, 1u, 0, 6);
    const ss::Launch c{{0u, 1u, 2u, 3u, 4u, 5u}, 8u};
    check(ss::logit_runs(chunk.data(), c) == Runs{{5u, 1u}}, "a prefill chunk reads back its last row only");
    uint64_t off = 0u, len = 0u;
    check(!ss::logit_row(12u, 4u, 0u, off, len) && !ss::logit_row(64u, 4u, 4u, off, len),
          "logits that do not split into whole FP32 rows, or a row past the launch, are refused");
}

// ---- Kernel modes and the row bucket cap (BANZ_DSV41_KERNEL_MODE, BANZ_DSV41_MAX_BATCH_BUCKET) ----

// BANZ_DSV41_KERNEL_MODE: unset, empty and unpack_sram the expanded experts, rgemv and hybrid as named, anything else
// refused naming it. Under hybrid the one row plan and the 16 row bucket compile the expanded experts and the 4, 8, 24
// and 32 row buckets the compact ones; outside hybrid every plan compiles as the environment says.
void check_kernel_modes() {
    using K = ss::Kernels;
    using M = dw::KernelMode;
    std::string                                       err;
    K                                                 k   = K::Rgemv;
    size_t                                            bad = 0u;
    const std::vector<std::pair<const char*, K>> named = {
        {nullptr, K::UnpackSram}, {"", K::UnpackSram}, {"unpack_sram", K::UnpackSram}, {"rgemv", K::Rgemv},
        {"hybrid", K::Hybrid}};
    for (const auto& [value, want] : named) {
        set_env("BANZ_DSV41_KERNEL_MODE", value);
        bad += ss::kernels_from_env(k, err) && k == want ? 0u : 1u;
    }
    set_env("BANZ_DSV41_KERNEL_MODE", "mixed");
    const bool refused = !ss::kernels_from_env(k, err) && err.find("BANZ_DSV41_KERNEL_MODE=mixed") != std::string::npos;
    set_env("BANZ_DSV41_KERNEL_MODE", nullptr);
    check(bad == 0u && refused, "BANZ_DSV41_KERNEL_MODE: unset, empty, unpack_sram, rgemv and hybrid read; mixed refused");
    const std::array<uint32_t, 6> rows   = {1u, 4u, 8u, 16u, 24u, 32u};
    const std::array<M, 6>        hybrid = {M::UnpackSram, M::Rgemv, M::Rgemv, M::UnpackSram, M::Rgemv, M::Rgemv};
    size_t                        off    = 0u;
    for (size_t i = 0; i < rows.size(); ++i) {
        off += ss::bucket_kernels(K::Hybrid, rows[i]) == hybrid[i] ? 0u : 1u;
        const bool env = ss::bucket_kernels(K::Rgemv, rows[i]) == M::Env &&
                         ss::bucket_kernels(K::UnpackSram, rows[i]) == M::Env;
        off += env ? 0u : 1u;
    }
    check(off == 0u, "hybrid: unpack_sram on 1 and 16 rows, rgemv on 4, 8, 24 and 32; other modes as the environment");
}

// BANZ_DSV41_MAX_BATCH_BUCKET: unset 32 under rgemv and 16 under unpack_sram and hybrid; a count takes its largest
// padded row bucket at most it (8 kept, 20 to 16, 3 to 1, past 32 capped); 0, empty, x, -4 and 12x refused naming it.
void check_max_bucket_env() {
    using K = ss::Kernels;
    std::string err;
    uint32_t    b = 0u;
    set_env("BANZ_DSV41_MAX_BATCH_BUCKET", nullptr);
    bool ok = ss::max_batch_bucket(K::Rgemv, b, err) && b == 32u;
    ok      = ok && ss::max_batch_bucket(K::UnpackSram, b, err) && b == 16u;
    ok      = ok && ss::max_batch_bucket(K::Hybrid, b, err) && b == 16u;
    const std::vector<std::pair<const char*, uint32_t>> kept = {
        {"8", 8u}, {"20", 16u}, {"24", 24u}, {"32", 32u}, {"64", 64u}, {"128", 128u}, {"256", 256u}, {"512", 512u}, {"1024", 1024u}, {"2048", 2048u}, {"4096", 4096u}, {"99999999999", 4096u}, {"3", 1u}, {"1", 1u}};
    for (const auto& [value, want] : kept) {
        set_env("BANZ_DSV41_MAX_BATCH_BUCKET", value);
        ok = ok && ss::max_batch_bucket(K::UnpackSram, b, err) && b == want;
    }
    size_t refused = 0u;
    for (const char* bad : {"0", "", "x", "-4", "12x"}) {
        set_env("BANZ_DSV41_MAX_BATCH_BUCKET", bad);
        err.clear();
        const bool no = !ss::max_batch_bucket(K::Hybrid, b, err);
        refused += no && err.find("BANZ_DSV41_MAX_BATCH_BUCKET") != std::string::npos ? 1u : 0u;
    }
    set_env("BANZ_DSV41_MAX_BATCH_BUCKET", nullptr);
    check(ok && refused == 5u, "BANZ_DSV41_MAX_BATCH_BUCKET: defaults 32 rgemv, 16 unpack_sram and hybrid; counts to their "
                               "bucket; 0, empty, x, -4, 12x refused: " + err);
}

// The largest launch of `ls`, and whether every launch's bucket holds it within `cap`.
bool launches_within(const std::vector<ss::Launch>& ls, uint32_t cap) {
    for (const ss::Launch& l : ls) {
        if (l.bucket == 0u || l.bucket > cap || l.at.size() > l.bucket) return false;
    }
    return !ls.empty();
}

// The live B=8 step: slot 0's decode at position 17 beside the 17 row prompts of slots 1 to 7.
std::vector<ss::BatchRow> b8_admit_rows() {
    std::vector<ss::BatchRow> rows = {{0u, 17, 671, true}};
    for (uint32_t s = 1u; s < 8u; ++s) add_chunk(rows, s, 0, 17);
    return rows;
}

// A 16 row cap (unpack_sram's and hybrid's default): no bucket past it, the scheduler's larger padded bucket clamped
// to it, 40 decode rows in launches of 16, 16 and 8, a 17 row prompt beside a decode row and the live B=8 step in
// whole ordered pieces of 16 rows or fewer, and buckets planned to 16 at most. At the default 32 the live B=8 step is
// the 7 launches of the Wave 8 log (18 then 17 rows, every one a 24 row bucket).
void check_bucket_cap() {
    check(ss::bucket_for(17u, 0u, 16u) == 0u && ss::bucket_for(9u, 0u, 16u) == 16u && ss::bucket_for(2u, 24u, 16u) == 0u &&
              ss::bucket_for(3u, 4u, 16u) == 4u && ss::bucket_for(17u, 0u) == 24u,
          "under a 16 row cap no bucket past 16; uncapped as before");
    check(ss::top_bucket(8u, 16u, 16u) == 16u && ss::top_bucket(24u, 16u, 16u) == 16u &&
              ss::top_bucket(8u, 32u, 32u) == 32u && ss::top_bucket(4u, 1u, 1u) == 1u && ss::top_bucket(8u, 16u, 32u) == 16u,
          "plan_buckets plans up to the cap: 16 at 8 or 24 slots under 16, 32 under rgemv, none at a cap of 1");
    const ss::ChunkLimits l16 = limits_at(16u);
    std::vector<ss::BatchRow> decode;
    for (uint32_t s = 0; s < 40u; ++s) decode.push_back({s, 9, 1, true});
    const std::vector<ss::Launch> ld = ss::launches(decode.data(), all_of(decode), 24u, l16);
    check(l16.launch == 16u && l16.chunk == 16u && ld.size() == 3u && ld[0].bucket == 16u && ld[1].at.size() == 16u &&
              ld[2].at.size() == 8u && ld[2].bucket == 8u,
          "40 decode rows under a 16 row cap: launches of 16, 16 and 8, the scheduler's 24 clamped to 16");
    std::vector<ss::BatchRow> mixed = {{0u, 70, 5, true}};
    add_chunk(mixed, 1u, 0, 17);
    const std::vector<ss::Launch> lm = ss::launches(mixed.data(), all_of(mixed), 1u, l16);
    const std::vector<ss::BatchRow> b8 = b8_admit_rows();
    const std::vector<ss::Launch>   l8 = ss::launches(b8.data(), all_of(b8), 1u, l16);
    check(launches_within(lm, 16u) && bad_pieces(mixed, lm) == 0u && launches_within(l8, 16u) && bad_pieces(b8, l8) == 0u,
          "a 17 row prompt beside a decode row, and the live B=8 step, in whole ordered pieces of 16 rows at most");
    const std::vector<ss::Launch> live = ss::launches(b8.data(), all_of(b8), 1u, serving_limits());
    bool                          as_logged = live.size() == 7u && live[0].at.size() == 18u;
    for (const ss::Launch& l : live) as_logged = as_logged && l.bucket == 24u;
    check(as_logged, "the live B=8 step at the default 32 row cap: 7 launches of 24 row buckets (" +
                         std::to_string(live.size()) + "), as the Wave 8 log's 7 x 830 ms prefill");
}

// The addresses the hybrid upload binds (dw::upload_card_weights with a compact graph): the compact graph's slots,
// expert windows and owner table (compact_addrs), then the one row graph's slots.
dw::WeightAddrs hybrid_addrs(const ge::LayerGraph& one, const ge::LayerGraph& compact) {
    dw::WeightAddrs a  = compact_addrs(compact, false);
    uint64_t        va = 0x000000A000000000ull;
    for (const dw::WeightSlot& s : dw::weight_slots(one)) {
        auto& map = s.use == dw::SlotUse::GemmB ? a.op_weight_vas : (s.use == dw::SlotUse::Param ? a.params : a.sources);
        if (map.emplace(s.key, va).second) va += 0x10000000ull;
    }
    return a;
}

// True when environment variable `name` reads `want` (nullptr: unset).
bool env_reads(const char* name, const char* want) {
    const char* v = std::getenv(name);
    return want == nullptr ? v == nullptr : v != nullptr && std::strcmp(v, want) == 0;
}

// The hybrid session's plans over one binding. With BANZ_DSV41_KERNEL_MODE=hybrid set (which the graph compiler alone
// refuses), the one row plan and the 16 row bucket compile the expanded experts (KernelMode::UnpackSram) and the 4 row
// bucket the compact ones (Rgemv), the variable reading hybrid again after each compile; every plan completes over
// the one set of addresses the hybrid upload binds (hybrid_addrs). Unset, an explicit mode compiles and leaves the
// variable unset.
void check_hybrid_plans(const std::string& repo) {
    set_env("BANZ_DSV41_KERNEL_MODE", "hybrid");
    std::string       err;
    dw::RankDriver    one, four, sixteen;
    dw::DriverOptions o1 = whole_options(repo, 1u, true), o4 = whole_options(repo, 4u, true),
                      o16 = whole_options(repo, 16u, true);
    o1.kernel_mode  = ss::bucket_kernels(ss::Kernels::Hybrid, 1u);
    o4.kernel_mode  = ss::bucket_kernels(ss::Kernels::Hybrid, 4u);
    o16.kernel_mode = ss::bucket_kernels(ss::Kernels::Hybrid, 16u);
    bool ok = one.compile(o1, &err) && four.compile(o4, &err) && sixteen.compile(o16, &err);
    const bool kept  = env_reads("BANZ_DSV41_KERNEL_MODE", "hybrid");
    const bool modes = ok && !dw::uses_rgemv(one.graph()) && dw::uses_rgemv(four.graph()) &&
                       !dw::uses_rgemv(sixteen.graph());
    const dw::WeightAddrs addrs = ok ? hybrid_addrs(one.graph(), four.graph()) : dw::WeightAddrs{};
    dw::StepViews         v1, v4, v16;
    for (auto [d, v, rows] : {std::tuple{&one, &v1, 1u}, std::tuple{&four, &v4, 4u}, std::tuple{&sixteen, &v16, 16u}}) {
        *v = fake_views(d->graph(), rows, o1.context_len);
        ok = ok && d->plan(addrs, dw::external_views(*v), &err);
    }
    ge::LayerGraph env_graph;
    dw::DriverOptions oe = o1;
    oe.kernel_mode       = dw::KernelMode::Env;
    const bool env_refused = !dw::compile_graph(oe, env_graph, nullptr);
    set_env("BANZ_DSV41_KERNEL_MODE", nullptr);
    ge::LayerGraph unset_graph;
    const bool unset_ok = dw::compile_graph(o4, unset_graph, &err) && dw::uses_rgemv(unset_graph) &&
                          env_reads("BANZ_DSV41_KERNEL_MODE", nullptr);
    check(ok && kept && modes, "hybrid: the one row plan and the 16 row bucket expanded, the 4 row bucket compact, every "
                               "plan over the one hybrid binding, the variable still hybrid: " + err);
    check(env_refused && unset_ok, "hybrid alone is refused by the compiler (the session names each plan's mode); unset, "
                                   "an explicit mode compiles and leaves it unset: " + err);
}

// A second driver takes the first's loaded kernels (same card address); a driver not compiled yet is refused.
void check_share_kernels(const std::string& repo) {
    dw::RankDriver    a, b, c;
    std::string       err;
    dw::DriverOptions o = window_options(repo, kProbeOps, 1u);
    o.step_inputs       = {"step.hc"};
    dw::DriverOptions o4 = o;
    o4.rows              = 4u;
    ge::TpcKernelImage img{};
    img.name     = "mla_dsa_attn_decode_sink_bf16";
    img.raw_size = 256u;
    img.text_bytes.assign(256u, 0x90u);
    const bool ok = a.compile(o, &err) && b.compile(o4, &err) &&
                    a.registry().register_image(img, 0x0000001900000000ull, &err) && b.share_kernels(a, &err);
    const ge::TpcKernelSlot* s = ok ? b.registry().find(img.name) : nullptr;
    check(s != nullptr && s->loaded && s->hbm_va == 0x0000001900000000ull &&
              b.registry().reload_epoch() == a.registry().reload_epoch(),
          "a bucket driver launches the rank's loaded kernels at their card address: " + err);
    check(!c.share_kernels(a, &err) && !a.share_kernels(c, nullptr), "kernels shared with a driver not compiled are refused");
}

// ---- Wider SRAM tiles ----

constexpr uint64_t kGaudi2Sram = 50329600ull;  // the live window's usable bytes
constexpr uint64_t kMiB        = 1ull << 20u;

bool tile_bytes_are(uint64_t sram, uint64_t want) {
    uint64_t    b = 0u;
    std::string err;
    return dw::tile_buffer_bytes(sram, b, &err) && b == want;
}

void check_tile_budget(const std::string& repo) {
    set_env("BANZ_DSV41_TILE_MIB", nullptr);
    check(tile_bytes_are(kGaudi2Sram, 23u * kMiB), "Gaudi 2's window takes two 23 MiB tile buffers (1 MiB headroom)");
    check(tile_bytes_are(64u * kMiB, 23u * kMiB), "a window past Gaudi 2's stays at the 23 MiB ceiling");
    check(tile_bytes_are(47u * kMiB, 22u * kMiB) && tile_bytes_are(kGaudi2Sram - 1u, 22u * kMiB),
          "a window under Gaudi 2's 48 MiB keeps the 22 MiB ceiling at 2 MiB headroom");
    check(tile_bytes_are(32u * kMiB, 14u * kMiB), "a 32 MiB window takes 14 MiB (2 MiB headroom, whole MiB)");
    check(tile_bytes_are(16u * kMiB, 8u * kMiB), "a window under 20 MiB keeps 8 MiB");
    set_env("BANZ_DSV41_TILE_MIB", "12");
    check(tile_bytes_are(kGaudi2Sram, 12u * kMiB), "BANZ_DSV41_TILE_MIB=12 sets 12 MiB");
    size_t refused = 0u;
    for (const char* bad : {"0", "65", "-3", "12x", "", " 12", "+12"}) {
        set_env("BANZ_DSV41_TILE_MIB", bad);
        uint64_t    b = 0u;
        std::string err;
        refused += !dw::tile_buffer_bytes(kGaudi2Sram, b, &err) && err.find("BANZ_DSV41_TILE_MIB") != std::string::npos;
    }
    check(refused == 7u, "BANZ_DSV41_TILE_MIB 0, 65, -3, 12x, empty, ' 12' and +12 are refused, naming it");
    dw::RankDriver d;
    std::string    err;
    dw::DriverOptions o   = window_options(repo, kProbeOps, 1u);
    o.budget.buffer_bytes = 0u;
    set_env("BANZ_DSV41_TILE_MIB", "abc");
    check(!d.compile(o, &err) && err.find("BANZ_DSV41_TILE_MIB") != std::string::npos,
          "a driver with an auto budget refuses to compile under BANZ_DSV41_TILE_MIB=abc: " + err);
    set_env("BANZ_DSV41_TILE_MIB", nullptr);
    check(dw::DriverOptions{}.budget.buffer_bytes == 8u * kMiB, "a driver keeps 8 MiB tiles unless asked for auto");
}

// Expand and MME records of every tiled GEMM family ("dsv4_shared_down") of a trace.
struct TileFamily {
    size_t x = 0u, t = 0u;
};
std::map<std::string, TileFamily> tile_families(const banz::StepExecTrace& trace) {
    std::map<std::string, TileFamily> out;
    for (const auto& op : trace.ops) {
        const size_t sx = op.op_name.rfind("/x"), st = op.op_name.rfind("/t");
        if (sx != std::string::npos) ++out[op.op_name.substr(0u, sx)].x;
        if (sx == std::string::npos && st != std::string::npos) ++out[op.op_name.substr(0u, st)].t;
    }
    return out;
}

// The whole step at 1 row with tile buffers of `bytes` (0: auto), planned over fake views `v`.
bool whole_at(const std::string& repo, dw::RankDriver& d, uint64_t bytes, dw::StepViews& v, std::string& err) {
    dw::DriverOptions o   = whole_options(repo, 1u, false);
    o.budget.buffer_bytes = bytes;
    if (!d.compile(o, &err)) return false;
    v = fake_views(d.graph(), 1u, o.context_len);
    return d.plan(compact_addrs(d.graph(), false), dw::external_views(v), &err);
}

// Each tile family's records at 8 MiB, the auto buffer and 23 MiB, and layer 0's GEMM shapes (n x k, bands, tiles).
void print_tile_families(const dw::RankDriver& narrow, const dw::RankDriver& wide, const dw::RankDriver& w23) {
    const auto fn = tile_families(narrow.trace()), fw = tile_families(wide.trace()), f3 = tile_families(w23.trace());
    std::printf("tile records, whole step at 1 row (every expert tile planned): %zu ops at 8 MiB, %zu at %llu MiB, "
                "%zu at 23 MiB\n",
                narrow.trace().ops.size(), wide.trace().ops.size(),
                static_cast<unsigned long long>(wide.budget().buffer_bytes / kMiB), w23.trace().ops.size());
    for (const auto& [fam, n] : fn) {
        const TileFamily w = fw.count(fam) > 0u ? fw.at(fam) : TileFamily{};
        const TileFamily t = f3.count(fam) > 0u ? f3.at(fam) : TileFamily{};
        std::printf("  %-20s x %6zu %6zu %6zu   t %6zu %6zu %6zu\n", fam.c_str(), n.x, w.x, t.x, n.t, w.t, t.t);
    }
    for (size_t i = 0; i < narrow.gemms().size() && i < wide.gemms().size(); ++i) {
        const dw::TiledGemm& g = narrow.gemms()[i];
        if (g.layer != narrow.gemms().front().layer) continue;
        std::printf("  L%d %-18s n %6lld k %5lld pieces %3zu tiles %4zu -> %4zu (BF16 %.2f MiB)\n", g.layer,
                    g.op.c_str(), static_cast<long long>(g.plan.n), static_cast<long long>(g.plan.k),
                    g.source.pieces.size(), g.plan.tiles.size(), wide.gemms()[i].plan.tiles.size(),
                    static_cast<double>(g.plan.n * g.plan.k * 2) / static_cast<double>(kMiB));
    }
}

// The whole step at 8 MiB and at the auto buffer: auto is 23 MiB in the CPU window (Gaudi 2's) with both buffers
// inside it, no GEMM takes more tiles, the shared down GEMM fewer, and the step has fewer records; the auto step is
// record for record the explicit 23 MiB one.
void check_tile_counts(const std::string& repo) {
    dw::RankDriver narrow, wide, w23;
    dw::StepViews  vn, vw, v3;
    std::string    err;
    const bool     ok = whole_at(repo, narrow, 8u * kMiB, vn, err) && whole_at(repo, wide, 0u, vw, err) &&
                    whole_at(repo, w23, 23u * kMiB, v3, err);
    check(ok, "the whole step plans at 8 MiB, the auto tile buffer and 23 MiB: " + err);
    if (!ok) return;
    const uint64_t b = wide.budget().buffer_bytes, end = ge::kSyntheticCpuSramBaseAddr + ge::kSramTotalBytes;
    const auto&    s = wide.slots();
    check(b == 23u * kMiB && s[1] >= s[0] + b && s[1] + b <= end, "the CPU window's auto tile buffers: two of 23 MiB");
    check(same_records(wide.trace(), w23.trace()), "the auto tile buffer plans the 23 MiB step record for record");
    size_t worse = 0u, down_narrow = 0u, down_wide = 0u;
    for (size_t i = 0; i < wide.gemms().size() && i < narrow.gemms().size(); ++i) {
        worse += wide.gemms()[i].plan.tiles.size() > narrow.gemms()[i].plan.tiles.size() ? 1u : 0u;
        if (wide.gemms()[i].op != "dsv4_shared_down") continue;
        down_narrow += narrow.gemms()[i].plan.tiles.size();
        down_wide += wide.gemms()[i].plan.tiles.size();
    }
    check(worse == 0u && down_wide > 0u && down_wide < down_narrow &&
              wide.trace().ops.size() < narrow.trace().ops.size(),
          "auto tiles: " + std::to_string(worse) + " GEMMs worse, shared down " + std::to_string(down_narrow) +
              " -> " + std::to_string(down_wide) + " tiles");
    print_tile_families(narrow, wide, w23);
}

// ---- Ping-pong pipelined tiles ----

// The ancestors of every op of a chain segment by its explicit waits alone (no engine queue order): op j waits every
// op of a group it waits for before its barrier group's entry (its own position, or its lead's for a same group op),
// and with them their ancestors. So an op's ancestors are a TPC prefix and an MME prefix of the segment.
struct Anc {
    size_t tpc = 0u, mme = 0u;
};

Anc widen(Anc a, const std::vector<Anc>& tmax, const std::vector<Anc>& mmax) {
    for (Anc last{}; last.tpc != a.tpc || last.mme != a.mme;) {
        last  = a;
        a.tpc = std::max({a.tpc, tmax[last.tpc].tpc, mmax[last.mme].tpc});
        a.mme = std::max({a.mme, tmax[last.tpc].mme, mmax[last.mme].mme});
    }
    return a;
}

std::vector<Anc> chain_ancestors(const std::vector<banz::OpDispatchRecord>& seg) {
    std::vector<Anc>       anc(seg.size()), tmax(seg.size() + 1u), mmax(seg.size() + 1u);
    uint8_t                prev = 0xFFu;
    ge::ChainBarrierMode   lead = ge::ChainBarrierMode::kNone;
    size_t                 entry = 0u;
    for (size_t j = 0; j < seg.size(); ++j) {
        const banz::ChainBarrier b = banz::chain_barrier(seg[j], prev, lead);
        if (!b.same_group) std::tie(entry, lead) = std::tuple(j, b.wait);
        const bool wt = b.wait == ge::ChainBarrierMode::kWaitTpc || b.wait == ge::ChainBarrierMode::kWaitAll;
        const bool wm = b.wait == ge::ChainBarrierMode::kWaitMme || b.wait == ge::ChainBarrierMode::kWaitAll;
        anc[j]         = widen(Anc{wt ? entry : 0u, wm ? entry : 0u}, tmax, mmax);
        const bool mme = seg[j].op_kind == banz::StepOpKind::MME;
        tmax[j + 1u]   = tmax[j];
        mmax[j + 1u]   = mmax[j];
        Anc& m         = mme ? mmax[j + 1u] : tmax[j + 1u];
        m              = Anc{std::max(m.tpc, anc[j].tpc), std::max(m.mme, anc[j].mme)};
        prev           = mme ? ge::kScalGroupMme : ge::kScalGroupTpc;
    }
    return anc;
}

bool waits_on(const std::vector<banz::OpDispatchRecord>& seg, const std::vector<Anc>& anc, size_t j, size_t k) {
    return seg[k].op_kind == banz::StepOpKind::MME ? k < anc[j].mme : k < anc[j].tpc;
}

// The tile index of a tile record ("op/x3.1", "op/t3", "op/t3.r2").
size_t tile_of(const std::string& name) {
    const size_t at = std::max(name.rfind("/x") == std::string::npos ? 0u : name.rfind("/x"),
                               name.rfind("/t") == std::string::npos ? 0u : name.rfind("/t"));
    return std::strtoul(name.c_str() + at + 2u, nullptr, 10);
}

// One pipelined run of a segment: its first and end position, and each tile's expand and MME positions.
struct PipeRun {
    size_t                           first = 0u, end = 0u;
    std::map<size_t, std::vector<size_t>> x, t;
};

// The runs of a segment: each starts at a banked expand that leads with the serial barrier (its tile 0).
std::vector<PipeRun> pipe_runs(const std::vector<banz::OpDispatchRecord>& seg) {
    std::vector<PipeRun> runs;
    for (size_t j = 0; j < seg.size(); ++j) {
        const banz::OpDispatchRecord& op   = seg[j];
        const bool                    head = op.tile_bank != 0u && op.tile_pipe == banz::TilePipe::kOff;
        if (head) runs.push_back(PipeRun{j, j, {}, {}});
        if (op.tile_bank == 0u || runs.empty() || (!head && runs.back().end != j)) continue;
        (op.op_kind == banz::StepOpKind::MME ? runs.back().t : runs.back().x)[tile_of(op.op_name)].push_back(j);
        runs.back().end = j + 1u;
    }
    return runs;
}

struct PipeCheck {
    size_t runs = 0u, overlaps = 0u, raw = 0u, war = 0u, early = 0u, edges = 0u;
};

const std::vector<size_t>& tile_ops(const std::map<size_t, std::vector<size_t>>& m, size_t tile) {
    static const std::vector<size_t> none;
    const auto                       it = m.find(tile);
    return it == m.end() ? none : it->second;
}

// Every expand before its MME (raw), every MME before the expands two tiles on (war), no tile MME waiting for the
// next tile's expands (early), and the op after the run waiting for all of it (edges): counts of misses.
void check_run(const std::vector<banz::OpDispatchRecord>& seg, const std::vector<Anc>& anc, const PipeRun& r,
               PipeCheck& c) {
    const auto miss = [&seg, &anc](size_t j, size_t k) { return waits_on(seg, anc, j, k) ? 0u : 1u; };
    const bool after = r.end < seg.size();
    c.runs += 1u;
    for (const auto& [i, ts] : r.t) {
        for (const size_t t : ts) {
            for (const size_t x : tile_ops(r.x, i)) c.raw += miss(t, x);
            for (const size_t x : tile_ops(r.x, i + 2u)) c.war += miss(x, t);
            c.edges += after ? miss(r.end, t) : 0u;
        }
        const std::vector<size_t>& next = tile_ops(r.x, i + 1u);
        c.overlaps += next.empty() ? 0u : 1u;
        for (const size_t x : next) c.early += 1u - miss(ts.front(), x);
    }
    for (const auto& [i, xs] : r.x) {
        for (const size_t x : xs) c.edges += after ? miss(r.end, x) : 0u;
    }
}

// The pipelined runs of a trace, split into chain segments at every record that is neither TPC nor MME.
PipeCheck check_trace_pipes(const banz::StepExecTrace& trace) {
    PipeCheck                     c;
    std::vector<banz::OpDispatchRecord> seg;
    const auto flush = [&seg, &c] {
        const std::vector<Anc> anc = chain_ancestors(seg);
        for (const PipeRun& r : pipe_runs(seg)) check_run(seg, anc, r, c);
        seg.clear();
    };
    for (const auto& op : trace.ops) {
        if (op.op_kind != banz::StepOpKind::TPC && op.op_kind != banz::StepOpKind::MME) {
            flush();
            continue;
        }
        seg.push_back(op);
    }
    flush();
    return c;
}

std::vector<std::string> sorted_names(const banz::StepExecTrace& t) {
    std::vector<std::string> n;
    for (const auto& op : t.ops) n.push_back(op.op_name);
    std::sort(n.begin(), n.end());
    return n;
}

bool same_records(const banz::StepExecTrace& a, const banz::StepExecTrace& b) {
    if (a.ops.size() != b.ops.size()) return false;
    for (size_t i = 0; i < a.ops.size(); ++i) {
        const auto &x = a.ops[i], &y = b.ops[i];
        if (x.op_name != y.op_name || x.tile_bank != y.tile_bank || x.tile_pipe != y.tile_pipe) return false;
    }
    return true;
}

// A window driver at 8 MiB tiles (several a GEMM) with tile_overlap `overlap` (-1: the environment's).
bool pipe_driver(const std::string& repo, dw::RankDriver& d, const std::vector<std::string>& ops, uint32_t rows,
                 int8_t overlap, std::vector<std::string> inputs, std::string& err) {
    dw::DriverOptions o   = window_options(repo, ops, rows);
    o.step_inputs         = std::move(inputs);
    o.budget.buffer_bytes = 8u * kMiB;
    o.tile_overlap        = overlap;
    return ready(d, o, err);
}

// Unset (the default since the Wave 9 bisect) and BANZ_TILE_OVERLAP=0 the window is record for record off, and
// BANZ_TILE_OVERLAP=1 record for record on: the same records in pipelined runs whose waits hold every hazard and leave
// each tile MME free of the next tile's expands.
void check_pipe_probe(const std::string& repo) {
    dw::RankDriver on, off, unset, killed, asked;
    std::string    err;
    set_env("BANZ_TILE_OVERLAP", nullptr);
    bool ok = pipe_driver(repo, on, kProbeOps, 1u, 1, {"step.hc"}, err) &&
              pipe_driver(repo, off, kProbeOps, 1u, 0, {"step.hc"}, err) &&
              pipe_driver(repo, unset, kProbeOps, 1u, -1, {"step.hc"}, err);
    set_env("BANZ_TILE_OVERLAP", "0");
    ok = ok && pipe_driver(repo, killed, kProbeOps, 1u, -1, {"step.hc"}, err);
    set_env("BANZ_TILE_OVERLAP", "1");
    ok = ok && pipe_driver(repo, asked, kProbeOps, 1u, -1, {"step.hc"}, err);
    set_env("BANZ_TILE_OVERLAP", nullptr);
    check(ok, "the probe window plans with ping-pong tiles on, off, unset and BANZ_TILE_OVERLAP 0 and 1: " + err);
    if (!ok) return;
    check(on.tile_overlap() && !off.tile_overlap() && !unset.tile_overlap() && !killed.tile_overlap() &&
              asked.tile_overlap(),
          "tile_overlap resolves 1, 0, unset (off), BANZ_TILE_OVERLAP=0 (off) and BANZ_TILE_OVERLAP=1 (on)");
    check(same_records(off.trace(), unset.trace()), "unset, the window is record for record overlap off (the default)");
    check(same_records(off.trace(), killed.trace()), "BANZ_TILE_OVERLAP=0, the window is record for record off");
    check(same_records(on.trace(), asked.trace()), "BANZ_TILE_OVERLAP=1, the window is record for record on");
    check(sorted_names(on.trace()) == sorted_names(off.trace()) && !same_records(on.trace(), off.trace()),
          "on, the same records reordered");
    const PipeCheck c = check_trace_pipes(on.trace());
    check(c.runs >= 2u && c.overlaps >= 3u && c.raw == 0u && c.war == 0u && c.early == 0u && c.edges == 0u,
          "pipelined waits: " + std::to_string(c.runs) + " runs, " + std::to_string(c.overlaps) + " overlaps, misses raw " +
              std::to_string(c.raw) + " war " + std::to_string(c.war) + " early " + std::to_string(c.early) +
              " edges " + std::to_string(c.edges));
    const PipeCheck serial = check_trace_pipes(off.trace());
    check(serial.runs == 0u, "off, no record is pipelined");
}

// ---- The card's chain images of a pipelined run (ge::compile_chain_images, the code prepare_chain runs) ----

// A TPC op on every one of the 24 engines (24 signals a op) or an MME op of `tmpl`, tagged `pipe` on `bank`.
struct PipeOp {
    bool           mme  = false;
    banz::TilePipe pipe = banz::TilePipe::kOff;
    uint8_t        bank = 0u;
};

std::vector<ge::ChainOpSpec> pipe_chain(const std::vector<PipeOp>& ops, const ge::MmeDescriptorTemplate& tmpl) {
    std::vector<ge::ChainOpSpec> out;
    uint8_t                      prev = 0xFFu;
    ge::ChainBarrierMode         lead = ge::ChainBarrierMode::kNone;
    for (const PipeOp& p : ops) {
        banz::OpDispatchRecord r{};
        std::tie(r.op_kind, r.tile_pipe, r.tile_bank) = std::tuple(p.mme ? banz::StepOpKind::MME : banz::StepOpKind::TPC,
                                                                   p.pipe, p.bank);
        const banz::ChainBarrier b = banz::chain_barrier(r, prev, lead);
        ge::ChainOpSpec          c{};
        c.engine_group = p.mme ? ge::kScalGroupMme : ge::kScalGroupTpc;
        c.wait_before  = b.wait;
        c.flags        = b.same_group ? ge::kChainOpSameGroupAsPrev : uint8_t(0u);
        lead           = b.same_group ? lead : b.wait;
        prev           = c.engine_group;
        if (p.mme) {
            std::tie(c.mme_tmpl, c.mme_addr_a, c.mme_addr_b, c.mme_addr_c) =
                std::tuple(&tmpl, 0x0000004000000000ull, 0x0000005000000000ull, 0x0000004100000000ull);
        } else {
            c.tpc.kernel_text_hbm_va = 0x0000001800000000ull;
            c.tpc.tensors.resize(1u);
            c.tpc.grid_size[0] = 24u;
        }
        out.push_back(std::move(c));
    }
    return out;
}

// 32 bit words of `img` equal to the monitor arm of SOB `sob` at `target`.
size_t arms(const std::vector<uint8_t>& img, uint16_t sob, uint16_t target) {
    const uint32_t want = ge::make_g2_mon_arm(sob, target, false);
    size_t         n    = 0u;
    for (size_t i = 0; i + 4u <= img.size(); i += 4u) {
        uint32_t w = 0u;
        std::memcpy(&w, img.data() + i, 4u);
        n += w == want ? 1u : 0u;
    }
    return n;
}

// P, X0, X1, T0, X2, T1, T2, Q (P and Q serial TPC ops) compiled to the card's images. TPC SOB 0 counts 24 an op (P
// 24, X0 48, X1 72, X2 96), MME SOB 0 m an MME op. Pipelined: T0 arms TPC 48 (X0, not X1), T1 72 (not X2), T2 96; X2
// arms MME m (T0, not T1) and Q 3m. Serial (no tags): T0 arms 72, so no MME op arms 48.
void check_pipe_images() {
    const auto mme = ge::compile_gaudi2_mme_descriptor(ge::MmeShapeKey{1u, 2048u, 1024u, ge::MmeDType::BF16, 0u, 1u},
                                                       ge::NativeMmeOptions{});
    check(mme.ok, "an MME template for the chain image check: " + mme.error);
    if (!mme.ok) return;
    std::set<uint32_t> engines;
    for (const auto& d : mme.tmpl.descs) engines.insert(d.engine_id);
    const auto m = static_cast<uint16_t>(engines.empty() ? 2u : engines.size());
    using P      = banz::TilePipe;
    const std::vector<PipeOp> piped = {{false, P::kOff, 0u},        {false, P::kOff, 1u},       {false, P::kExpandLead, 2u},
                                       {true, P::kMmeSibling, 1u},  {false, P::kExpandLead, 1u}, {true, P::kMmeSibling, 2u},
                                       {true, P::kMmeLead, 1u},     {false, P::kOff, 0u}};
    std::vector<PipeOp> serial = piped;
    for (PipeOp& p : serial) p = PipeOp{p.mme, P::kOff, 0u};
    const ge::ChainSyncConfig sync{};
    const uint16_t            tpc = sync.tpc_sobs[0], mmes = sync.mme_sobs[0];
    ge::CompiledChainImages   a{}, s{};
    std::string               err;
    const bool ok = ge::compile_chain_images(pipe_chain(piped, mme.tmpl), sync, ge::ChainBuildOptions{}, a, &err) &&
                    ge::compile_chain_images(pipe_chain(serial, mme.tmpl), sync, ge::ChainBuildOptions{}, s, &err);
    check(ok, "the pipelined and serial chains compile to card images: " + err);
    if (!ok) return;
    check(arms(a.mme_img, tpc, 48u) > 0u && arms(a.mme_img, tpc, 72u) > 0u && arms(a.mme_img, tpc, 96u) > 0u,
          "pipelined images: T0 waits X0 only (TPC 48), T1 through X1 (72), T2 every expand (96)");
    check(arms(a.tpc_img, mmes, m) > 0u && arms(a.tpc_img, mmes, uint16_t(2u * m)) == 0u &&
              arms(a.tpc_img, mmes, uint16_t(3u * m)) > 0u,
          "pipelined images: X2 waits T0 only (MME " + std::to_string(m) + "), the op after the run every MME");
    check(arms(s.mme_img, tpc, 48u) == 0u && arms(s.mme_img, tpc, 72u) > 0u,
          "serial images: T0 waits X0 and X1 (TPC 72), no MME op waits X0 alone");
}

// The routed expert window at 4 rows (one MME a row): runs never cross an expert span, so the skip plan has the same
// blocks, the waits hold, and the sparse step runs on a chain port twice.
void check_pipe_experts(const std::string& repo) {
    dw::RankDriver on, off;
    std::string    err;
    size_t         reads = 0u;
    const std::vector<std::string> in = {"L0.ffn_in", "L0.ffn_in_q8"};
    const dw::FastPath fp{true, true, fake_picks(reads)};
    const bool ok = pipe_driver(repo, on, kMoeOps, 4u, 1, in, err) && pipe_driver(repo, off, kMoeOps, 4u, 0, in, err) &&
                    on.enable_fast_path(fp, &err) && off.enable_fast_path(fp, &err);
    check(ok && on.skips() != nullptr && off.skips() != nullptr, "the 4 row expert window plans pipelined: " + err);
    if (!ok || on.skips() == nullptr || off.skips() == nullptr) return;
    check(on.skips()->blocks == off.skips()->blocks, "pipelined expert runs keep " +
                                                         std::to_string(off.skips()->blocks) + " whole skip blocks");
    const PipeCheck c = check_trace_pipes(on.trace());
    check(c.runs > 0u && c.raw == 0u && c.war == 0u && c.early == 0u && c.edges == 0u,
          "pipelined expert waits: " + std::to_string(c.runs) + " runs, " + std::to_string(c.overlaps) + " overlaps");
    banz::testing::RecordingPort port;
    port.chain_sync = true;
    on.executor().set_launch_port(&port);
    const bool one = on.executor().execute_live_step(on.request(), on.buffers(kArenaVa)).ok;
    const bool two = on.executor().execute_live_step(on.request(), on.buffers(kArenaVa)).ok;
    const size_t chains = banz::testing::count_calls(port.log.names(), 0u, port.log.names().size(), "launch_chain");
    check(one && two && chains > 0u, "the pipelined sparse step runs chained twice (" + std::to_string(chains) + ")");
    on.executor().set_launch_port(nullptr);
}

// ---- The kept chains, least recently used first out ----

// A chain port with room for `room` chain images at once over a RecordingPort (which records every call): a prepare
// past the room is refused as the card's scal_allocate_buffer refusal reads. `prepared` and `freed` list the images in
// order; `peak` is the most held at once.
class PoolPort final : public banz::LaunchPort {
public:
    PoolPort(banz::testing::RecordingPort& inner, size_t images) : in(inner), room(images) {}

    banz::testing::RecordingPort& in;
    size_t                        room    = 0u;
    size_t                        peak    = 0u;
    size_t                        refused = 0u;
    std::set<uint64_t>            live;
    std::vector<uint64_t>         prepared, freed;
    std::vector<ge::ChainBuildOptions> opts_seen;  // every prepare's build options

    bool is_open() const noexcept override { return in.is_open(); }
    bool poisoned() const noexcept override { return in.poisoned(); }
    void set_abort(ge::AbortCoordinator* c, uint64_t e) noexcept override { in.set_abort(c, e); }
    uint64_t           kernel_epoch() const noexcept override { return in.kernel_epoch(); }
    bool               has_qman_chain_sync() const noexcept override { return in.has_qman_chain_sync(); }
    ge::TpcBinningInfo tpc_binning() const noexcept override { return in.tpc_binning(); }
    uint32_t           chain_num_tpc() const noexcept override { return in.chain_num_tpc(); }

    bool prepare_chain(const std::vector<ge::ChainOpSpec>& ops, ge::PreparedChain& out,
                       const ge::ChainBuildOptions& opts, std::string* err) override {
        if (live.size() >= room) {
            ++refused;
            if (err != nullptr) *err = "scal_allocate_buffer(PreparedChain) failed";
            return false;
        }
        opts_seen.push_back(opts);
        if (!in.prepare_chain(ops, out, opts, err)) return false;
        live.insert(out.tpc_exec_dev_va);
        prepared.push_back(out.tpc_exec_dev_va);
        peak = std::max(peak, live.size());
        return true;
    }
    bool launch_chain_sync(const ge::PreparedChain& c, ge::LaunchTimingUs* t, std::string* err) override {
        return in.launch_chain_sync(c, t, err);
    }
    void free_prepared_chain(ge::PreparedChain& c) noexcept override {
        if (live.erase(c.tpc_exec_dev_va) > 0u) freed.push_back(c.tpc_exec_dev_va);
        in.free_prepared_chain(c);
    }
    bool has_async_chain() const noexcept override { return in.has_async_chain(); }
    bool launch_chain_async(const ge::PreparedChain& c, std::string* err) override { return in.launch_chain_async(c, err); }
    bool wait_chain(std::string* err) override { return in.wait_chain(err); }
    bool prepare_tpc_launch(const ge::TpcLaunchParams& p, ge::PreparedLaunch& out, std::string* err,
                            bool icache) override {
        return in.prepare_tpc_launch(p, out, err, icache);
    }
    bool prepare_mme_launch(const ge::MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c,
                            ge::PreparedLaunch& out, std::string* err) override {
        return in.prepare_mme_launch(t, a, b, c, out, err);
    }
    bool launch_prepared_sync(const ge::PreparedLaunch& l, ge::LaunchTimingUs* t, std::string* err,
                              uint64_t hash) override {
        return in.launch_prepared_sync(l, t, err, hash);
    }
    void free_prepared_launch(ge::PreparedLaunch& l) noexcept override { in.free_prepared_launch(l); }
    bool launch_tpc_sync(const ge::TpcLaunchParams& p, ge::LaunchTimingUs* t, std::string* err) override {
        return in.launch_tpc_sync(p, t, err);
    }
    bool launch_mme_sync(const ge::MmeDescriptorTemplate& tm, uint64_t a, uint64_t b, uint64_t c,
                         ge::LaunchTimingUs* t, std::string* err) override {
        return in.launch_mme_sync(tm, a, b, c, t, err);
    }
    bool memcpy_h2d(uint64_t dst, uint64_t src, uint64_t bytes, double* us, std::string* err) override {
        return in.memcpy_h2d(dst, src, bytes, us, err);
    }
};

// One live step of `d` (its own buffers at kArenaVa); its first error into `err`.
bool live_step(dw::RankDriver& d, std::string& err) {
    const banz::StepExecTrace t = d.executor().execute_live_step(d.request(), d.buffers(kArenaVa));
    err                         = t.errors.empty() ? std::string() : t.errors.front();
    return t.ok;
}

// A sparse driver on `port` (a chain port over `rec`); false when it does not plan.
bool chain_driver(const std::string& repo, dw::RankDriver& d, banz::testing::RecordingPort& rec, PoolPort& port) {
    size_t reads = 0u;
    if (!sparse_driver(repo, d, reads, true)) return false;
    rec.chain_sync = true;
    d.executor().set_launch_port(&port);
    return true;
}

// BANZ_CHAIN_CACHE_CAP=2: a step of P chains keeps its 2 newest and frees the other P - 2 in prepare order (each segment
// launches once a step, so launch order is prepare order), each counted by chain_evictions; a cap of P keeps every
// chain, so the next step prepares none and frees none; a malformed cap means none.
void check_chain_cap(const std::string& repo) {
    constexpr size_t             kCap = 2u;
    banz::testing::RecordingPort rec;
    PoolPort                     port(rec, size_t(1) << 20u);
    dw::RankDriver               d;  // after the port: it frees its chains through it first
    if (!chain_driver(repo, d, rec, port)) return;
    std::string  err;
    set_env("BANZ_CHAIN_CACHE_CAP", nullptr);
    const bool   one = live_step(d, err);
    const size_t p   = port.prepared.size();
    d.executor().clear_prepared_cache();
    const size_t   mark = port.prepared.size(), fmark = port.freed.size();
    const uint64_t ev0  = banz::chain_evictions();
    set_env("BANZ_CHAIN_CACHE_CAP", std::to_string(kCap).c_str());
    const bool   two  = live_step(d, err);
    const size_t gone = p > kCap ? p - kCap : 0u;
    const std::vector<uint64_t> oldest(port.prepared.begin() + std::ptrdiff_t(mark),
                                       port.prepared.begin() + std::ptrdiff_t(mark + gone));
    const std::vector<uint64_t> freed(port.freed.begin() + std::ptrdiff_t(fmark), port.freed.end());
    check(one && two && p > kCap + 1u && d.executor().kept_chain_count() == kCap && port.live.size() == kCap &&
              freed == oldest && banz::chain_evictions() - ev0 == gone,
          "a cap of 2 keeps the 2 newest of " + std::to_string(p) + " chains and frees " + std::to_string(freed.size()) +
              " oldest first (" + std::to_string(banz::chain_evictions() - ev0) + " evictions): " + err);
    set_env("BANZ_CHAIN_CACHE_CAP", std::to_string(p).c_str());
    const bool   three = live_step(d, err);
    const size_t at    = port.prepared.size();
    const uint64_t ev1 = banz::chain_evictions();
    const bool   four  = live_step(d, err);
    check(three && four && port.prepared.size() == at && banz::chain_evictions() == ev1 &&
              d.executor().kept_chain_count() == p,
          "a cap of " + std::to_string(p) + " keeps every chain: the next step prepares and frees none");
    set_env("BANZ_CHAIN_CACHE_CAP", "lots");
    const bool none = banz::chain_cache_cap() == 0u;
    set_env("BANZ_CHAIN_CACHE_CAP", nullptr);
    check(none && banz::chain_cache_cap() == 0u, "BANZ_CHAIN_CACHE_CAP unset or malformed means no cap");
    d.executor().set_launch_port(nullptr);
}

// A card out of chain image room at half the chains a step needs: the step completes, the refused prepares freeing the
// oldest chains (chain_evictions counts them) and never holding more images than the room; with async chains the
// same, draining before it frees, never freeing one in flight.
void check_chain_room(const std::string& repo, bool async) {
    banz::testing::RecordingPort rec;
    PoolPort                     port(rec, size_t(1) << 20u);
    dw::RankDriver               d;
    if (!chain_driver(repo, d, rec, port)) return;
    std::string err;
    const bool  one = live_step(d, err);
    const size_t p  = port.prepared.size();
    d.executor().clear_prepared_cache();
    port.room          = std::max<size_t>(1u, p / 2u);
    rec.async_chain    = async;
    const uint64_t ev0 = banz::chain_evictions();
    set_env("BANZ_ASYNC_CHAIN", async ? "1" : nullptr);
    port.peak      = 0u;
    const bool two = live_step(d, err);
    set_env("BANZ_ASYNC_CHAIN", nullptr);
    const std::string mode = async ? "async" : "synchronous";
    check(one && two && port.refused > 0u && port.peak <= port.room && banz::chain_evictions() > ev0 &&
              rec.freed_in_flight == 0u && rec.in_flight == 0u,
          "a " + mode + " step of " + std::to_string(p) + " chains runs in room for " + std::to_string(port.room) + " (" +
              std::to_string(port.refused) + " refused, at most " + std::to_string(port.peak) + " held, " +
              std::to_string(rec.freed_in_flight) + " freed in flight): " + err);
    d.executor().set_launch_port(nullptr);
}

// No room for even one chain: nothing to free, so the step fails with the card's own error.
void check_chain_no_room(const std::string& repo) {
    banz::testing::RecordingPort rec;
    PoolPort                     port(rec, 0u);
    dw::RankDriver               d;
    if (!chain_driver(repo, d, rec, port)) return;
    std::string err;
    const bool  ran = live_step(d, err);
    check(!ran && port.refused == 1u && err.find("prepare_chain failed at op") != std::string::npos &&
              banz::chain_out_of_room(err),
          "no chain image room at all fails with the card's error: " + err);
    d.executor().set_launch_port(nullptr);
}

// Two executors on one card: the second's step out of room frees the first's chains (the least recently launched).
void check_chain_room_shared(const std::string& repo) {
    banz::testing::RecordingPort rec;
    PoolPort                     port(rec, size_t(1) << 20u);
    dw::RankDriver               a, b;
    if (!chain_driver(repo, a, rec, port) || !chain_driver(repo, b, rec, port)) return;
    std::string  err;
    const bool   one  = live_step(a, err);
    const size_t p    = a.executor().kept_chain_count();
    port.room         = p + p / 4u + 1u;
    const bool   two  = live_step(b, err);
    check(one && two && port.refused > 0u && a.executor().kept_chain_count() < p &&
              b.executor().kept_chain_count() == p && port.peak <= port.room,
          "the second executor's step frees the first's oldest chains: " + std::to_string(a.executor().kept_chain_count()) +
              " of " + std::to_string(p) + " left: " + err);
    a.executor().set_launch_port(nullptr);
    b.executor().set_launch_port(nullptr);
}

// ---- The long2k prefill and the failing batched step's labels ----

// 2048 prompt rows of one slot from position 0 under the live hybrid shape (16 row chunks and launches, 144 row rings
// at window 128, 20 row tails at ratio 4): 128 launches of 16 rows in the 16 row bucket, positions in order.
void check_long2k_launches() {
    std::vector<ss::BatchRow> rows;
    add_chunk(rows, 0u, 0, 2048);
    ss::ChunkLimits l;
    std::tie(l.chunk, l.tail_room, l.ring, l.ring_room, l.launch) = std::tuple(16u, 17u, 144u, 17u, 16u);
    const std::vector<ss::Launch> ls = ss::launches(rows.data(), all_of(rows), 0u, l);
    bool    clean = ls.size() == 128u;
    int32_t next  = 0;
    for (const ss::Launch& x : ls) {
        clean = clean && x.bucket == 16u && x.at.size() == 16u;
        for (const size_t i : x.at) clean = clean && rows[i].position == next++;
    }
    check(clean, "2048 prompt rows run in " + std::to_string(ls.size()) + " launches of 16 rows in the 16 row bucket");
    ss::Rank r;
    r.max_bucket = 16u;
    r.kernels    = ss::Kernels::Hybrid;
    check(!ls.empty() && ss::launch_label(ls[2], 2u, ls.size()) == "launch 3 of 128 (16 rows in the 16 row bucket)" &&
              ss::batch_label(r, 2048u, 0u) ==
                  "batched step of 2048 rows (scheduler bucket 0, launches of up to 16 rows, hybrid)",
          "a failing batched step names its launch and the launch bucket, not the scheduler's bucket 0");
}

// ---- Prefill chunks with dense routed experts (BANZ_DSV41_PREFILL_DENSE_MOE) and the eviction tiers ----

// Picks that alternate every read between rank 0's local experts 0 and 95 (global 0 and 380): two expert masks whose
// skip blocks split the expert tiles at different places.
dw::HostCopy alternating_picks(size_t& reads) {
    return [&reads](uint64_t, void* host, uint64_t bytes, bool to_device, std::string* err) {
        if (to_device || bytes < sizeof(int32_t)) {
            if (err != nullptr) *err = "alternating picks: unexpected copy";
            return false;
        }
        std::memset(host, 0xFF, bytes);  // -1: no pick
        const int32_t pick = reads % 2u == 0u ? 0 : 380;
        std::memcpy(host, &pick, sizeof(pick));
        ++reads;
        return true;
    };
}

// Layer 0's routed MoE window at `rows` rows with fast path `fp`.
bool moe_rows_driver(const std::string& repo, dw::RankDriver& d, uint32_t rows, const dw::FastPath& fp,
                     std::string& err) {
    dw::DriverOptions o = window_options(repo, kMoeOps, rows);
    o.step_inputs       = {"L0.ffn_in", "L0.ffn_in_q8"};
    return ready(d, o, err) && d.enable_fast_path(fp, &err);
}

void check_prefill_dense_flag() {
    set_env("BANZ_DSV41_PREFILL_DENSE_MOE", nullptr);
    const dw::FastPath unset = dw::fast_path_from_env({});
    set_env("BANZ_DSV41_PREFILL_DENSE_MOE", "0");
    const dw::FastPath off = dw::fast_path_from_env({});
    set_env("BANZ_DSV41_PREFILL_DENSE_MOE", "1");
    const dw::FastPath on = dw::fast_path_from_env({});
    set_env("BANZ_DSV41_PREFILL_DENSE_MOE", nullptr);
    check(!unset.prefill_dense_moe && !off.prefill_dense_moe && on.prefill_dense_moe &&
              !dw::FastPath{}.prefill_dense_moe,
          "BANZ_DSV41_PREFILL_DENSE_MOE is on only at 1");
    check(dw::prefill_dense(on, 16u, false) && dw::prefill_dense(on, 32u, false) && !dw::prefill_dense(on, 8u, false) &&
              !dw::prefill_dense(on, 1u, false) && !dw::prefill_dense(on, 16u, true) &&
              !dw::prefill_dense(unset, 16u, false),
          "dense only at 16 rows and up, with expanded experts, while the switch is on");
}

// BANZ_CHAIN_DELTA_COMPACTION: on only at 1; on, every chain is prepared delta packed, off as before.
void check_chain_delta_flag(const std::string& repo) {
    set_env("BANZ_CHAIN_DELTA_COMPACTION", "0");
    const bool zero = banz::chain_delta_compaction();
    set_env("BANZ_CHAIN_DELTA_COMPACTION", "1");
    const bool one = banz::chain_delta_compaction();
    set_env("BANZ_CHAIN_DELTA_COMPACTION", nullptr);
    check(!zero && one && !banz::chain_delta_compaction(), "BANZ_CHAIN_DELTA_COMPACTION is on only at 1");
    std::vector<uint8_t> packed;
    for (const char* v : {static_cast<const char*>(nullptr), "1"}) {
        banz::testing::RecordingPort rec;
        PoolPort                     port(rec, size_t(1) << 20u);
        dw::RankDriver               d;
        if (!chain_driver(repo, d, rec, port)) return;
        set_env("BANZ_CHAIN_DELTA_COMPACTION", v);
        std::string err;
        const bool  ok = live_step(d, err);
        set_env("BANZ_CHAIN_DELTA_COMPACTION", nullptr);
        packed.push_back(ok && !port.opts_seen.empty() &&
                                 std::all_of(port.opts_seen.begin(), port.opts_seen.end(),
                                             [v](const ge::ChainBuildOptions& o) {
                                                 return o.enable_qman_delta_compaction == (v != nullptr);
                                             })
                             ? 1u
                             : 0u);
        d.executor().set_launch_port(nullptr);
    }
    check(packed == std::vector<uint8_t>{1u, 1u}, "chains are prepared delta packed only under the switch");
}

// The MME launches of `port` from index `from` on, as a set of (A, B, C).
std::set<std::array<uint64_t, 3>> mme_set(const banz::testing::RecordingPort& port, size_t from) {
    return std::set<std::array<uint64_t, 3>>(port.mme_abc.begin() + std::ptrdiff_t(from), port.mme_abc.end());
}

// The 16 row dense window: every expert tile with no read back and no fallback, its second chunk preparing no chain,
// and a superset of the sparse chunk's MME launches at the same A, B and C (the same tiles over the same inputs, so
// the rows the combine reads are the same bytes). The sparse chunk with new picks prepares new chains every chunk.
void check_prefill_dense_step(const std::string& repo) {
    size_t             reads = 0u;
    std::string        err;
    dw::RankDriver     dense, sparse;
    const dw::FastPath sp{true, true, alternating_picks(reads)};
    dw::FastPath       fp = sp;
    fp.prefill_dense_moe  = true;
    const bool ok = moe_rows_driver(repo, dense, 16u, fp, err) && moe_rows_driver(repo, sparse, 16u, sp, err);
    check(ok && dense.skips() == nullptr && sparse.skips() != nullptr,
          "16 rows plan dense under prefill_dense_moe and sparse by default: " + err);
    if (!ok) return;
    banz::testing::RecordingPort port;
    port.chain_sync = true;
    dense.executor().set_launch_port(&port);
    const uint64_t fb = banz::fallback_count(), p0 = banz::chain_prepares();
    const bool     one = live_step(dense, err);
    const uint64_t p1  = banz::chain_prepares();
    const size_t   all = port.mme_abc.size();
    const bool     two = live_step(dense, err);
    // The port records a chained MME when its chain is prepared: a second chunk on kept chains adds none.
    check(one && two && reads == 0u && all == count_mme(dense) && port.mme_abc.size() == all &&
              banz::fallback_count() == fb,
          "the 16 row dense chunk chains all " + std::to_string(all) + " of " + std::to_string(count_mme(dense)) +
              " MMEs once (" + std::to_string(port.mme_abc.size()) + " after two chunks), reads " +
              std::to_string(reads) + " picks, counts " + std::to_string(banz::fallback_count() - fb) +
              " fallbacks: " + err);
    check(p1 > p0 && banz::chain_prepares() == p1 && dense.executor().kept_chain_count() == p1 - p0,
          "the second dense chunk prepares no chain (" + std::to_string(p1 - p0) + " kept from the first)");
    const std::set<std::array<uint64_t, 3>> dense_mmes = mme_set(port, 0u);
    dense.executor().set_launch_port(nullptr);
    sparse.executor().set_launch_port(&port);
    const size_t   at = port.mme_abc.size();
    const uint64_t s0 = banz::chain_prepares();
    const bool     three = live_step(sparse, err);
    const uint64_t s1 = banz::chain_prepares();
    const bool     four = live_step(sparse, err);
    const std::set<std::array<uint64_t, 3>> sparse_mmes = mme_set(port, at);
    check(three && four && reads == 2u && s1 > s0 && banz::chain_prepares() > s1,
          "sparse 16 row chunks with new picks prepare the new picks' expert blocks every chunk");
    check(!sparse_mmes.empty() && sparse_mmes.size() < dense_mmes.size() &&
              std::includes(dense_mmes.begin(), dense_mmes.end(), sparse_mmes.begin(), sparse_mmes.end()),
          "every sparse MME launch is a dense one at the same A, B and C (" + std::to_string(sparse_mmes.size()) +
              " of " + std::to_string(dense_mmes.size()) + ")");
    sparse.executor().set_launch_port(nullptr);
}

// Out of chain room during a 16 row chunk: the chunk frees its own chains (tier 0) and never the one row decode
// chains (tier 1), so the decode step after it prepares nothing.
void check_evict_tiers(const std::string& repo) {
    check(banz::chain_evict_tier(1u) == 1u && banz::chain_evict_tier(4u) == 1u && banz::chain_evict_tier(8u) == 1u &&
              banz::chain_evict_tier(16u) == 0u && banz::chain_evict_tier(32u) == 0u,
          "chains of 16 rows and up are evicted before 1, 4 and 8 row chains");
    banz::testing::RecordingPort rec;
    PoolPort                     port(rec, size_t(1) << 20u);
    dw::RankDriver               decode, chunk;  // after the port: they free their chains through it first
    size_t                       reads = 0u;
    std::string                  err;
    const dw::FastPath           sp{true, true, fake_picks(reads)};  // sparse: the chunk splits into several chains
    if (!chain_driver(repo, decode, rec, port) || !moe_rows_driver(repo, chunk, 16u, sp, err)) {
        check(false, "the decode and 16 row chunk windows plan: " + err);
        return;
    }
    chunk.executor().set_launch_port(&port);
    const bool               one = live_step(decode, err);
    const size_t             p1  = decode.executor().kept_chain_count();
    const std::set<uint64_t> hot = port.live;
    const bool               two = live_step(chunk, err);
    const size_t             p16 = chunk.executor().kept_chain_count();
    chunk.executor().clear_prepared_cache();
    port.room          = p1 + std::max<size_t>(1u, p16 / 2u);
    port.refused       = 0u;
    const uint64_t ev0 = banz::chain_evictions();
    const bool     three = live_step(chunk, err);
    bool           kept  = decode.executor().kept_chain_count() == p1;
    for (const uint64_t va : hot) kept = kept && port.live.count(va) > 0u;
    check(one && two && three && p16 >= 2u && port.refused > 0u && banz::chain_evictions() > ev0 && kept &&
              port.live.size() <= port.room,
          "a 16 row chunk out of room frees its own chains, all " + std::to_string(p1) + " decode chains stay (" +
              std::to_string(port.refused) + " refused): " + err);
    const uint64_t c0   = banz::chain_prepares();
    const bool     four = live_step(decode, err);
    check(four && banz::chain_prepares() == c0, "the decode step after the chunk prepares no chain");
    decode.executor().set_launch_port(nullptr);
    chunk.executor().set_launch_port(nullptr);
}

// ---- FP32 collectives on Direct-RoCE (BANZ_DSV41_ROCE_FP32=1) ----

constexpr size_t kRoceN = 40000u;  // FP32 values: three 16,384 value receive slot chunks of 64 KiB

// Records 0 (a BF16 X) and 1 (an FP32 X of kRoceN values at arena offset 0) of a two collective plan.
act::ActivationPlan collective_plan() {
    act::ActivationPlan p;
    p.buffers.resize(2u);
    p.buffers[0].name   = "L0.moe_y";
    p.buffers[0].dtype  = ge::kTpcDtFp32;
    p.buffers[0].bytes  = kRoceN * sizeof(float);
    p.buffers[1].name   = "L0.attn_out";
    p.buffers[1].dtype  = ge::kTpcDtBf16;
    p.buffers[1].bytes  = 4096u;
    p.buffers[1].offset = kRoceN * sizeof(float);
    p.records.resize(2u);
    for (uint32_t i = 0u; i < 2u; ++i) {
        act::ParamBinding x;
        x.param  = "X";
        x.role   = act::Role::InOut;
        x.buffer = 1u - i;
        p.records[i].params.push_back(x);
    }
    return p;
}

banz::OpDispatchRecord collective_rec(uint32_t idx, const char* name) {
    banz::OpDispatchRecord rec{};
    rec.dispatch_idx = idx;
    rec.op_name      = name;
    return rec;
}

// The synthetic TP4 mesh's wire: each RDMA write copied host to host, both completions posted.
banz::RoceOrShmCollective::SyntheticWireDispatchFn synthetic_wire(banz::RoceOrShmCollective& coll) {
    return [&coll](uint32_t src_r, uint32_t dst_r, uint32_t, uint32_t src_nic, uint32_t dst_nic, uint32_t src_qpn,
                   uint32_t dst_qpn, const banz::G2NicSqWqe& wqe) {
        const uint64_t lva = (uint64_t(wqe.local_address_hi) << 32u) | wqe.local_address_lo;
        const uint64_t rva = (uint64_t(wqe.remote_address_hi) << 32u) | wqe.remote_address_lo;
        std::memcpy(reinterpret_cast<void*>(rva), reinterpret_cast<const void*>(lva), wqe.size);
        banz::G2NicCqeRaw rcqe{}, tcqe{};
        rcqe.data[0] = (1u << 24u) | (src_qpn & 0x00FFFFFFu);
        rcqe.data[1] = static_cast<uint32_t>(wqe.wqe_index);
        rcqe.data[3] = static_cast<uint32_t>(wqe.size);
        tcqe.data[0] = dst_qpn & 0x00FFFFFFu;
        tcqe.data[2] = wqe.tag;
        tcqe.data[3] = static_cast<uint32_t>(wqe.size);
        (void)coll.roce_card(src_r)->push_synthetic_cqe_for_test(src_nic, rcqe);
        (void)coll.roce_card(dst_r)->push_synthetic_cqe_for_test(dst_nic, tcqe);
    };
}

// The FP32 sum of the slots in rank order, ((r0 + r1) + r2) + r3, as the card kernel sums them.
bool host_fp32_sum4(const banz::DeterministicReduceDesc& d, std::string* err) {
    if (d.world_size != 4u || d.elem_bytes != sizeof(float)) {
        if (err != nullptr) *err = "fp32 sum4: not a TP4 FP32 slice";
        return false;
    }
    auto* out = reinterpret_cast<float*>(d.dst_hbm_va);
    for (size_t i = 0u; i < d.numel; ++i) {
        float s = reinterpret_cast<const float*>(d.slot_hbm_vas[0])[i];
        for (uint32_t r = 1u; r < 4u; ++r) s += reinterpret_cast<const float*>(d.slot_hbm_vas[r])[i];
        out[i] = s;
    }
    return true;
}

// Rank r's partial: value 0 cancels across ranks (1e20, -1e20, 1, 1: only rank order gives 2), the rest varied.
std::vector<float> rank_partial(uint32_t r) {
    std::vector<float> v(kRoceN + 4096u / sizeof(float), 0.0f);
    const float head[4] = {1e20f, -1e20f, 1.0f, 1.0f};
    v[0] = head[r];
    for (size_t i = 1u; i < kRoceN; ++i) v[i] = float(int(i % 97u) - 48) * 0.0078125f + float(r) * 0.3f;
    return v;
}

// Four rank threads on a synthetic TP4 mesh: the FP32 record sums on Direct-RoCE in rank order in place (value 0
// gives 2), the BF16 record goes to the host callback, every rank's buffer bit equal to the host rank order sum.
void check_roce_fp32_collective() {
    banz::RoceCollectiveConfig cfg{};
    cfg.roce_scratch_bytes = 64u * 1024u;
    cfg.links_per_peer     = 3u;
    banz::RoceOrShmCollective coll;
    std::string               err;
    const bool up = coll.init_synthetic_mesh_for_cpu_test(cfg, 4u, synthetic_wire(coll), nullptr, nullptr, &err);
    check(up, "the synthetic TP4 mesh comes up: " + err);
    if (!up) return;
    coll.set_deterministic_reduce_fp32_hook(host_fp32_sum4, {}, true);
    const act::ActivationPlan          plan = collective_plan();
    std::array<std::vector<float>, 4u> arena;
    std::vector<float>                 want(kRoceN, 0.0f);
    for (uint32_t r = 0u; r < 4u; ++r) arena[r] = rank_partial(r);
    for (size_t i = 0u; i < kRoceN; ++i) want[i] = ((arena[0][i] + arena[1][i]) + arena[2][i]) + arena[3][i];
    std::array<ss::Rank, 4u> ranks;
    std::atomic<int>         host_calls{0}, fails{0};
    std::vector<std::thread> threads;
    for (uint32_t r = 0u; r < 4u; ++r) {
        ranks[r].rank = r;
        ranks[r].roce = &coll;
        threads.emplace_back([&, r] {
            dw::CollectiveCb host = [&host_calls](const banz::OpDispatchRecord&, uint64_t, std::string*) {
                return ++host_calls > 0;
            };
            dw::CollectiveCb cb = ss::roce_fp32_collective(ranks[r], plan, reinterpret_cast<uint64_t>(arena[r].data()),
                                                           std::move(host));
            std::string e;
            const bool  ok = cb(collective_rec(0u, "L0.mixer_allreduce"), 0u, &e) &&
                            cb(collective_rec(1u, "L0.ffn_allreduce"), 0u, &e);
            if (!ok) std::fprintf(stderr, "rank %u: %s\n", r, e.c_str());
            fails += ok ? 0 : 1;
        });
    }
    for (std::thread& t : threads) t.join();
    bool same = true;
    for (uint32_t r = 0u; r < 4u; ++r) same = same && std::memcmp(arena[r].data(), want.data(), kRoceN * 4u) == 0;
    check(fails == 0 && host_calls == 4 && same && arena[0][0] == 2.0f,
          "FP32 records sum on Direct-RoCE in rank order (value 0 is " + std::to_string(arena[0][0]) +
              "), BF16 records stay on the host callback (" + std::to_string(host_calls.load()) + " calls)");
    for (ss::Rank& r : ranks) r.roce = nullptr;
}

// BANZ_DSV41_ROCE_FP32=1 with no Direct-RoCE: the FP32 record fails closed naming the switch, the BF16 one still
// reaches the host; four ranks with no open card all leave the vote at once, none with a collective; unset, the vote
// is never taken.
void check_roce_fp32_fail_closed() {
    const act::ActivationPlan plan  = collective_plan();
    std::vector<float>        arena = rank_partial(0u);
    ss::Rank                  r;
    int                       host_calls = 0;
    dw::CollectiveCb          host = [&host_calls](const banz::OpDispatchRecord&, uint64_t, std::string*) {
        return ++host_calls > 0;
    };
    dw::CollectiveCb cb = ss::roce_fp32_collective(r, plan, reinterpret_cast<uint64_t>(arena.data()), std::move(host));
    std::string e;
    const bool  bf16 = cb(collective_rec(0u, "L0.mixer_allreduce"), 0u, &e);
    const bool  fp32 = cb(collective_rec(1u, "L0.ffn_allreduce"), 0u, &e);
    check(bf16 && !fp32 && host_calls == 1 && e.find("BANZ_DSV41_ROCE_FP32=1") != std::string::npos,
          "with no Direct-RoCE the FP32 record fails closed: " + e);
    ss::Config cfg;
    cfg.world = 4u;
    std::array<ss::Rank, 4u> ranks;
    set_env("BANZ_DSV41_ROCE_FP32", "1");
    std::vector<std::thread> threads;
    for (uint32_t i = 0u; i < 4u; ++i) {
        ranks[i].cfg  = &cfg;
        ranks[i].rank = i;
        threads.emplace_back([&ranks, i] { ss::open_roce_fp32(ranks[i], true); });
    }
    for (std::thread& t : threads) t.join();
    bool none = true;
    for (const ss::Rank& x : ranks) none = none && x.roce == nullptr && x.roce_mesh != nullptr;
    set_env("BANZ_DSV41_ROCE_FP32", nullptr);
    ss::Rank off;
    off.cfg = &cfg;
    ss::open_roce_fp32(off, true);
    check(none && off.roce_mesh == nullptr && !ss::roce_fp32_on(),
          "4 ranks with no open card leave the vote together with no collective; unset, no vote is taken");
}

// ---- The batch diff trace (BANZ_DSV41_TRACE_BATCH_DIFF=1) ----

// The like rows a launch compares: the drain tails (B=8: slots 1 to 7 beside a padding row; B=4: slots 1 to 3) pair
// launch row 0 with the last real row; a different first token moves the pair; a prefill chunk or a 2 row bucket has
// none.
void check_trace_rows() {
    std::vector<ss::BatchRow> rows;
    for (uint32_t s = 1; s < 8u; ++s) rows.push_back({s, 20, 9, true});
    const ss::Launch    b8{{0u, 1u, 2u, 3u, 4u, 5u, 6u}, 8u}, b4{{0u, 1u, 2u}, 4u}, b2{{0u, 1u}, 2u};
    const dw::TraceRows p8 = ss::trace_rows(rows.data(), b8), p4 = ss::trace_rows(rows.data(), b4);
    rows[0].token          = 5;
    const dw::TraceRows moved = ss::trace_rows(rows.data(), b8), none2 = ss::trace_rows(rows.data(), b2);
    std::vector<ss::BatchRow> chunk;
    add_chunk(chunk, 0u, 0, 8);
    const dw::TraceRows none = ss::trace_rows(chunk.data(), ss::Launch{all_of(chunk), 8u});
    check(p8.valid && p8.lo == 0u && p8.hi == 6u && p8.token == 9 && p8.position == 20 && p4.valid && p4.lo == 0u &&
              p4.hi == 2u && moved.valid && moved.lo == 1u && moved.hi == 6u && !none.valid && !none2.valid,
          "the trace pairs a lower half row with the last like upper half row");
}

std::vector<uint8_t> bf16_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint32_t w = std::bit_cast<uint32_t>(v[i]);
        const uint16_t h = static_cast<uint16_t>(w >> 16u);
        std::memcpy(out.data() + i * 2u, &h, 2u);
    }
    return out;
}

void check_row_diff() {
    const std::vector<uint8_t> a = bf16_bytes({1.0f, 2.0f, 3.0f, -4.0f}), b = bf16_bytes({1.0f, 2.5f, 3.0f, -4.0f});
    const dw::RowDiff          d = dw::row_diff(a.data(), b.data(), a.size(), ge::kTpcDtBf16);
    const std::vector<float>   f = {1.0f, std::numeric_limits<float>::quiet_NaN()}, g = {1.0f, 7.0f};
    const dw::RowDiff          n = dw::row_diff(reinterpret_cast<const uint8_t*>(f.data()),
                                                reinterpret_cast<const uint8_t*>(g.data()), 8u, ge::kTpcDtFp32);
    const std::vector<int32_t> i = {3, -9}, j = {3, 11};
    const dw::RowDiff          k = dw::row_diff(reinterpret_cast<const uint8_t*>(i.data()),
                                                reinterpret_cast<const uint8_t*>(j.data()), 8u, ge::kTpcDtInt32);
    const dw::RowDiff          same = dw::row_diff(a.data(), a.data(), a.size(), ge::kTpcDtBf16);
    check(d.values == 4u && d.differ == 1u && d.first == 1u && d.max_abs == 0.5 && n.differ == 1u &&
              std::isinf(n.max_abs) && k.differ == 1u && k.max_abs == 20.0 && same.differ == 0u,
          "row_diff counts BF16, F32 (NaN against a number: infinite) and I32 differences");
}

size_t trace_value_bytes(ge::TpcTensorDataType dt) {
    switch (dt) {
    case ge::kTpcDtInt8:
    case ge::kTpcDtUint8: return 1u;
    case ge::kTpcDtInt16:
    case ge::kTpcDtUint16:
    case ge::kTpcDtBf16:
    case ge::kTpcDtFp16: return 2u;
    case ge::kTpcDtInt32:
    case ge::kTpcDtUint32:
    case ge::kTpcDtFp32: return 4u;
    default: return 0u;
    }
}

// The buffers of record `op` the trace compares (written, exactly `rows` rows of row_elems values).
std::vector<uint32_t> traced_buffers(const dw::RankDriver& d, const banz::OpDispatchRecord& op) {
    std::vector<uint32_t>      out;
    const act::ActivationPlan& plan = d.activation_plan();
    if (op.op_name.find('/') != std::string::npos || op.dispatch_idx >= plan.records.size()) return out;
    for (const act::ParamBinding& p : plan.records[op.dispatch_idx].params) {
        if ((p.role != act::Role::Out && p.role != act::Role::InOut) || p.buffer >= plan.buffers.size()) continue;
        const act::PlannedBuffer& b   = plan.buffers[p.buffer];
        const uint64_t            row = uint64_t(b.row_elems) * trace_value_bytes(b.dtype);
        if (row > 0u && b.row_elems != d.rows() && row * d.rows() == b.bytes) out.push_back(p.buffer);
    }
    return out;
}

// Arena offset of launch row 3 of buffer `b` (a 4 row plan).
uint64_t row3_offset(const act::PlannedBuffer& b) {
    return b.offset + 3u * (b.bytes / 4u);
}

// The mark: launch row 3 of the first buffer the second checked record writes (`marked_off`), and the first record
// the trace reads that row from (an arena region reused by liveness may be an earlier buffer's), with that buffer.
bool trace_target(const dw::RankDriver& d, uint64_t& marked_off, std::string& writer, std::string& name) {
    const act::ActivationPlan& plan = d.activation_plan();
    size_t                     seen = 0u;
    for (const auto& op : d.trace().ops) {
        const std::vector<uint32_t> bufs = traced_buffers(d, op);
        if (bufs.empty() || ++seen < 2u) continue;
        marked_off = row3_offset(plan.buffers[bufs.front()]);
        break;
    }
    for (const auto& w : d.trace().ops) {
        for (const uint32_t i : traced_buffers(d, w)) {
            if (seen < 2u || row3_offset(plan.buffers[i]) != marked_off) continue;
            writer = "record " + std::to_string(w.dispatch_idx) + " L" + std::to_string(w.layer_idx) + "." + w.op_name + " ";
            name   = plan.buffers[i].name;
            return true;
        }
    }
    return false;
}

// A fake card copy: zeros, but `marked` bytes of 0x3F at `marked_va` (one launch row of one buffer).
dw::HostCopy marked_copy(const std::shared_ptr<uint64_t>& marked_va) {
    return [marked_va](uint64_t va, void* host, uint64_t bytes, bool to_device, std::string* err) {
        if (to_device) {
            if (err != nullptr) *err = "marked copy: no writes";
            return false;
        }
        std::memset(host, va == *marked_va ? 0x3F : 0x00, bytes);
        return true;
    };
}

// (a) the trace arms only on rank 0 at 4 or more rows with tiles serial; (b) armed with no rows, or rows that agree,
// the step's launches are byte for byte the untraced step's and nothing is reported; (c) one launch row of one buffer
// marked: the first record writing that buffer is reported, with the buffer and the max_abs_diff.
void check_batch_diff_trace(const std::string& repo) {
    dw::RankDriver    d, plain, one_row;
    std::string       err;
    dw::DriverOptions o  = window_options(repo, kProbeOps, 4u);
    o.step_inputs        = {"step.hc"};
    dw::DriverOptions o1 = o;
    o1.rows              = 1u;
    const auto marked    = std::make_shared<uint64_t>(0u);
    const bool ok = ready(d, o, err) && ready(plain, o, err) && ready(one_row, o1, err) &&
                    d.enable_fast_path(dw::FastPath{true, false, marked_copy(marked), false, true}, &err) &&
                    plain.enable_fast_path(dw::FastPath{true, false, marked_copy(marked), false, false}, &err) &&
                    one_row.enable_fast_path(dw::FastPath{true, false, marked_copy(marked), false, true}, &err);
    check(ok && d.traces_batch_diff() && !plain.traces_batch_diff() && !one_row.traces_batch_diff(),
          "the trace arms on rank 0 at 4 rows, never at 1 row or unasked: " + err);
    uint64_t    marked_off = 0u;
    std::string writer, name;
    if (!ok || !trace_target(d, marked_off, writer, name)) {
        check(false, "the probe has a record the trace compares");
        return;
    }
    banz::testing::RecordingPort port_a, port_b;
    plain.executor().set_launch_port(&port_a);
    d.executor().set_launch_port(&port_b);
    std::string  e1, e2, e3;
    const size_t at_a = port_a.log.bytes().size(), at_b = port_b.log.bytes().size();  // past the attach's set_abort
    const bool   untraced = live_step(plain, e1) && live_step(d, e2);
    const std::string base = port_a.log.bytes().substr(at_a), first = port_b.log.bytes().substr(at_b);
    d.set_trace_rows(dw::TraceRows{true, 1u, 3u, 9, 20});
    const bool        agreed = live_step(d, e3);
    const std::string second = port_b.log.bytes().substr(at_b + first.size());
    check(untraced && agreed && first == base && second == base && dw::batch_diff_report().empty(),
          "rows that agree report nothing and launch as the untraced step (" + std::to_string(base.size()) + ", " +
              std::to_string(first.size()) + " and " + std::to_string(second.size()) + " log bytes): " + e1 + e2 + e3);
    *marked                       = kArenaVa + marked_off;
    const bool        marked_step = live_step(d, e3);
    const std::string line        = dw::batch_diff_report();
    check(marked_step && line.find("first differ after " + writer) != std::string::npos &&
              line.find("buffer " + name + " ") != std::string::npos &&
              line.find("max_abs_diff") != std::string::npos && line.find("rows 1 and 3") != std::string::npos,
          "the first record writing the marked buffer is reported: " + line + " (" + writer + name + ")");
    *marked = 0u;
    plain.executor().set_launch_port(nullptr);
    d.executor().set_launch_port(nullptr);
}

// ---- DSpark / MTP (BANZ_DSV41_NEXTN): the hidden tap, the weight gate, the rollback seam and the greedy verify ----

namespace sv = banz::dsv41::serve;
namespace mt = banz::dsv41::mtp;
namespace p3 = banz_glm53_p3;

const std::vector<std::string> kTapNames = {"L36.hc", "L37.hc", "L38.hc"};

// The whole 1214 step at `rows` rows with DSpark's hidden tap pinned (whole_step with DriverOptions::hidden_tap).
bool tap_step(const std::string& repo, dw::RankDriver& d, uint32_t rows, dw::StepViews& v, std::string& err) {
    dw::DriverOptions o = whole_options(repo, rows, false);
    o.hidden_tap.assign(dw::kMtpTapLayers.begin(), dw::kMtpTapLayers.end());
    if (!d.compile(o, &err)) return false;
    v = fake_views(d.graph(), rows, o.context_len);
    return d.plan(compact_addrs(d.graph(), false), dw::external_views(v), &err);
}

uint64_t align256(uint64_t v) { return (v + 255u) / 256u * 256u; }

// Records binding plan buffer `index` (a writer and its readers all reach a moved buffer through it).
size_t bindings_of(const act::ActivationPlan& p, uint32_t index) {
    size_t n = 0u;
    for (const act::RecordBinding& r : p.records) {
        for (const act::ParamBinding& b : r.params) n += b.role != act::Role::Weight && b.buffer == index ? 1u : 0u;
    }
    return n;
}

// Off (NEXTN=0, the plan every earlier wave ran) against on: the same trace and every buffer at its offset, the three
// taps moved past the old arena end in their own 256 B aligned regions, each bound by its writer and its readers.
void check_mtp_tap_plan(const std::string& repo) {
    dw::RankDriver off, on;
    dw::StepViews  v_off, v_on;
    std::string    err;
    const bool     ok = whole_step(repo, off, 4u, false, v_off, err) && tap_step(repo, on, 4u, v_on, err);
    check(ok && off.tap_buffers().empty() && on.tap_buffers() == kTapNames,
          "the 4 row step plans with the tap off and on (on pins L36.hc, L37.hc, L38.hc): " + err);
    if (!ok) return;
    const act::ActivationPlan &a = off.activation_plan(), &b = on.activation_plan();
    bool     same = a.buffers.size() == b.buffers.size() && same_records(off.trace(), on.trace());
    uint64_t end  = align256(a.arena_bytes);
    size_t   bound = 0u;
    for (size_t i = 0; same && i < a.buffers.size(); ++i) {
        const bool tap = std::find(kTapNames.begin(), kTapNames.end(), a.buffers[i].name) != kTapNames.end();
        same           = same && a.buffers[i].name == b.buffers[i].name && a.buffers[i].bytes == b.buffers[i].bytes;
        same           = same && (tap || a.buffers[i].offset == b.buffers[i].offset);
        if (!tap) continue;
        same = same && b.buffers[i].offset == end && b.buffers[i].bytes == 4u * 4u * 5120u * 2u;
        end  = align256(end + b.buffers[i].bytes);
        bound += bindings_of(b, uint32_t(i)) >= 2u ? 1u : 0u;
    }
    check(same && b.arena_bytes == end && bound == 3u,
          "on: every other buffer keeps its offset, the taps sit back to back past the off arena end (" +
              std::to_string(a.arena_bytes) + " to " + std::to_string(b.arena_bytes) + " B), each bound by writer and readers");
}

void check_mtp_tap_refusals() {
    std::vector<std::string> names;
    std::string              err;
    const std::vector<std::string> want = {"L1.hc", "L0.hc"};
    check(dw::hidden_tap_buffers({0u, 1u, 2u}, {2u, 1u}, names, &err) && names == want,
          "a target reads the executed layer before it: " + err);
    check(!dw::hidden_tap_buffers({0u, 1u}, {0u}, names, &err) && err.find("first compiled") != std::string::npos,
          "the first compiled layer is refused: " + err);
    check(!dw::hidden_tap_buffers({0u, 1u}, {39u}, names, &err) && err.find("39") != std::string::npos,
          "a target not compiled is refused naming it: " + err);
    act::ActivationPlan p;
    p.buffers.push_back({"step.token_ids", act::Role::StepIn, ge::kTpcDtFp32, 1u, 4u, 0u, 0u, 0u});
    p.buffers.push_back({"L0.hc", act::Role::Out, ge::kTpcDtBf16, 8u, 512u, 256u, 1u, 2u});
    p.arena_bytes = 768u;
    check(!dw::pin_buffers(p, {"L9.hc"}, &err) && err.find("L9.hc") != std::string::npos, "an unknown buffer is refused");
    check(!dw::pin_buffers(p, {"step.token_ids"}, &err), "a step input is refused (the step never writes it)");
    check(dw::pin_buffers(p, {}, &err) && p.arena_bytes == 768u && p.buffers[1].offset == 256u, "no names: untouched");
    check(dw::pin_buffers(p, {"L0.hc", "L0.hc"}, &err) && p.buffers[1].offset == 768u && p.arena_bytes == 1280u,
          "a name given twice moves once: " + err);
}

// The tap read back: launch rows 1 and 2 of 4, every tap collapsed and placed in target order. Each BF16 value of the
// arena is its element index mod 7 (exact means in quarters).
void check_mtp_tap_read(const std::string& repo) {
    dw::RankDriver d;
    dw::StepViews  v;
    std::string    err;
    if (!tap_step(repo, d, 4u, v, err)) return check(false, "the tap plan for the read back: " + err);
    const dw::HostCopy copy = [](uint64_t va, void* host, uint64_t bytes, bool to_device, std::string*) {
        auto* out = static_cast<uint16_t*>(host);
        for (uint64_t k = 0; k < bytes / 2u; ++k) {
            out[k] = uint16_t(std::bit_cast<uint32_t>(float(((va - kArenaVa) / 2u + k) % 7u)) >> 16u);
        }
        return !to_device;
    };
    std::vector<uint16_t> out;
    const bool            ok = ss::read_hidden_tap(d, kArenaVa, 1u, 2u, copy, out, err);
    size_t                bad = out.size() == 2u * 3u * 5120u ? 0u : 1u;
    for (size_t j = 0; ok && bad == 0u && j < 2u; ++j) {
        for (size_t t = 0; t < 3u; ++t) {
            const uint64_t base = d.activation_plan().find(kTapNames[t])->offset / 2u + (1u + j) * 4u * 5120u;
            for (size_t c = 0; c < 5120u; c += 997u) {
                float sum = 0.0f;
                for (size_t k = 0; k < 4u; ++k) sum += float((base + k * 5120u + c) % 7u);
                const float got = std::bit_cast<float>(uint32_t(out[(j * 3u + t) * 5120u + c]) << 16u);
                bad += got == sum / 4.0f ? 0u : 1u;
            }
        }
    }
    check(ok && bad == 0u, "rows 1 and 2 of the 4 row launch read back as {2, 15360} BF16 hc means in target order: " + err);
    check(!ss::read_hidden_tap(d, kArenaVa, 3u, 2u, copy, out, err), "rows past the launch are refused");
    const dw::RankDriver none;
    check(!ss::read_hidden_tap(none, kArenaVa, 0u, 1u, copy, out, err), "a driver with no tap is refused");
}

uint16_t bf16_of(float f) { return uint16_t(std::bit_cast<uint32_t>(f) >> 16u); }

// The hc mean rounds to BF16 nearest with ties to even, the reference's narrow.
void check_mtp_collapse() {
    const std::vector<float> row = {1.0f, 1.0f, 1.0f, 1.015625f,                  // 1 + 2^-8: tie, even 1.0
                                    1.0078125f, 1.0078125f, 1.0078125f, 1.0234375f,  // 1 + 1.5 / 128: tie, up
                                    2.0f, 4.0f, 6.0f, 8.0f};                       // exact 5
    std::vector<uint16_t> raw;  // {1 row, 4 copies, 3 columns}: copy k, column c at k * 3 + c
    for (size_t k = 0; k < 4u; ++k) {
        for (size_t c = 0; c < 3u; ++c) raw.push_back(bf16_of(row[c * 4u + k]));
    }
    std::vector<uint16_t> out;
    std::string           err;
    const bool ok = dw::collapse_hc_rows(reinterpret_cast<const uint8_t*>(raw.data()), raw.size() * 2u, 1u, 4u, 3u, out, &err);
    check(ok && out == std::vector<uint16_t>{0x3F80u, 0x3F82u, bf16_of(5.0f)},
          "hc means round to BF16 nearest even (1.0, 1.015625, 5.0): " + err);
    check(!dw::collapse_hc_rows(reinterpret_cast<const uint8_t*>(raw.data()), 10u, 1u, 4u, 3u, out, &err),
          "bytes off rows x hc x hidden are refused");
}

// The weight gate: the merged map of every DSpark tensor passes; one missing is refused naming it; a pack with no
// rank files is refused naming the rank before any card opens.
void check_mtp_weight_gate() {
    mt::MtpGraphPlan plan;
    std::string      err;
    check(mt::MtpGraphPlan::build(mt::kDefaultMtpMaxSlots, plan, &err, 4u, 0u), "the TP4 rank 0 DSpark plan: " + err);
    ge::BnzwWeightMap map;
    for (const mt::MtpTensorSpec& t : plan.required_tensors(mt::SharedExpertInventoryMode::MergedCardMap)) {
        map.by_name[t.name] = ge::BnzwTensorView{0x1000u, 256u, t.dtype, t.shape};
    }
    check(dw::validate_mtp_weights(map, 4u, 0u, &err), "every DSpark tensor (742) passes: " + err);
    map.by_name.erase("mtp.2.markov_head.head.weight");
    const bool refused = !dw::validate_mtp_weights(map, 4u, 0u, &err);
    check(refused && err.find("1 missing") != std::string::npos, "one missing tensor fails closed naming it: " + err);
    size_t matched = 0u;
    check(!dw::validate_mtp_pack("/nonexistent-pack", 4u, matched, &err) && err.find("rank 0") != std::string::npos &&
              matched == 0u,
          "a pack with no rank files fails closed at rank 0: " + err);
}

// A one layer engram table set the n-gram code runs on (identity token map, 8-gram, one head).
dw::EngramTables tiny_engram() {
    dw::EngramTables t;
    t.layer_ids   = {2u};
    t.max_ngram   = 8u;
    t.heads       = 1u;
    t.pad         = 0;
    t.token_map.resize(128u);
    for (uint32_t i = 0; i < 128u; ++i) t.token_map[i] = i + 1u;
    t.multipliers = {3, 5, 7, 11, 13, 17, 19, 23};
    t.primes      = {101, 103, 107, 109, 113, 127, 131};
    t.offsets.assign(7u, 0);
    return t;
}

bool same_ngram(const dw::NgramState& a, const dw::NgramState& b) {
    return a.recent == b.recent && a.seen == b.seen;
}

// The state of `tokens` fed one position at a time (step_inputs' engram_hash).
bool advance(const dw::EngramTables& t, dw::NgramState& s, const std::vector<int32_t>& tokens, std::string& err) {
    for (const int32_t tok : tokens) {
        const int64_t        id = tok;
        std::vector<int64_t> out(t.cols() * t.layers());
        if (!dw::engram_hash(t, s, &id, nullptr, 1u, out.data(), &err)) return false;
    }
    return true;
}

// The rollback seam: a verify of anchor + 5 drafts advances the n-gram history over all 6 rows; rollback to the kept
// 1, 3 or 6 rows (0/5, 2/5 and 5/5 accepted) equals a history that never saw the rejected rows.
void check_mtp_ngram_rollback() {
    const dw::EngramTables t = tiny_engram();
    std::vector<int32_t>   seq;
    for (int32_t i = 0; i < 18; ++i) seq.push_back(int32_t((i * 37 + 5) % 120));
    std::string    err;
    size_t         bad = 0u;
    for (const size_t kept : {size_t(1u), size_t(3u), size_t(6u)}) {
        dw::NgramState dirty, clean, back;
        const std::vector<int32_t> before(seq.begin(), seq.begin() + 12), fed(seq.begin() + 12, seq.end());
        std::vector<int32_t>       keep(seq.begin(), seq.begin() + std::ptrdiff_t(12u + kept));
        const bool ok = advance(t, dirty, before, err) && advance(t, dirty, fed, err) && advance(t, clean, keep, err);
        const std::vector<int32_t> tail(keep.end() - 7, keep.end());
        bad += ok && ss::ngram_after(t, tail, keep.size(), back, err) && same_ngram(back, clean) ? 0u : 1u;
        bad += kept < 6u && same_ngram(dirty, clean) ? 1u : 0u;  // the dirty history differs from the kept one
    }
    check(bad == 0u, "rollback to 0/5, 2/5 and 5/5 accepted restores the kept rows' n-gram history: " + err);
    dw::NgramState short_seq, want;
    const std::vector<int32_t> four(seq.begin(), seq.begin() + 4);
    check(advance(t, want, four, err) && ss::ngram_after(t, four, 4u, short_seq, err) && same_ngram(short_seq, want),
          "a sequence shorter than the look back rolls back whole: " + err);
    check(!ss::ngram_after(t, four, 9u, short_seq, err), "a tail shorter than the look back of 9 positions is refused");
    ss::Rank    r;
    ss::Config  cfg;
    r.cfg = &cfg;
    check(!ss::rollback_slot(r, 0u, four, 4u, err) && err.find("engram") != std::string::npos,
          "rollback_slot with no engram tables fails closed: " + err);
}

// max_verify_depth: the read split's ring (window + chunk) takes back 16 drafts at the 16 row chunk (the tightest of
// ring room and tail room); the combined read's 128 row ring takes back 1 (a rejected row there overwrites a window
// key the next step reads). NEXTN=0 leaves every plan's options without a tap; NEXTN on taps layers 37, 38 and 39.
void check_mtp_verify_room() {
    ss::Rank   r;
    ss::Config cfg;
    r.cfg        = &cfg;
    r.chunk      = 16u;
    r.max_bucket = 16u;
    dw::DenseKvVa kv;
    kv.window = 128u;
    kv.ring   = 128u + 16u;
    r.views.kv.push_back(kv);
    dw::CompressorTailsVa tail;
    tail.ratio = 4u;
    tail.ring  = ss::tail_rows(16u);
    r.views.tails.push_back(tail);
    const uint32_t split = ss::max_verify_depth(r);
    r.views.kv[0].ring   = 128u;
    const uint32_t whole = ss::max_verify_depth(r);
    check(split == 16u && whole == 1u, "verify room: split read " + std::to_string(split) + " drafts, combined read " +
                                           std::to_string(whole));
    const ge::SramWindow sram{0x1000u, 1u << 20u};
    cfg.layers                 = 40u;
    const dw::DriverOptions o0 = ss::options(r, sram, 8u);
    cfg.mtp                    = true;
    const dw::DriverOptions o1 = ss::options(r, sram, 8u);
    check(o0.hidden_tap.empty() && o1.hidden_tap == std::vector<uint32_t>{37u, 38u, 39u},
          "NEXTN=0 plans no tap; NEXTN on taps layers 37, 38 and 39 in every bucket");
}

// ---- The greedy verify loop on a card free model ----

constexpr size_t kSpecVocab = 64u;

// A card free model with the card's state split: each slot's KV (the token fed at each position, a row rewriting its
// own position) and its host n-gram look back (FedTail: every fed row advances it, rejected ones too, until
// rollback_slot moves it back). A row's greedy pick mixes the look back and the KV three positions back, so a stale
// look back, a row at the wrong position or a lost KV row changes the output.
class SpecModel final : public sv::Stepper, public sv::BatchStepper {
public:
    struct Slot {
        std::vector<int32_t> kv;
        sv::FedTail          look;
    };
    std::vector<Slot> slots     = std::vector<Slot>(4u);
    uint32_t          depth_cap = 16u;
    uint32_t          rollbacks = 0u;
    size_t            widest    = 0u;  // the most rows of one step_batch

    bool reset(std::string& err) override { return reset_slot(0u, err); }
    bool reset_slot(uint32_t slot, std::string& err) override {
        if (slot >= slots.size()) return (err = "no slot", false);
        slots[slot] = Slot{};
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 64ull << 30u; }
    uint32_t max_verify_depth() const override { return depth_cap; }
    bool step(int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string& err) override {
        return row(0u, p, token, want, logits, err);
    }
    bool step_slot(uint32_t slot, int32_t p, int32_t token, bool want, std::vector<float>& logits,
                   std::string& err) override {
        return row(slot, p, token, want, logits, err);
    }
    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& out,
                    std::string& err) override {
        widest = std::max(widest, rows.size());
        out.assign(rows.size(), {});
        for (size_t i = 0; i < rows.size(); ++i) {
            if (!row(rows[i].slot_id, rows[i].position, rows[i].token, rows[i].want_logits, out[i], err)) return false;
        }
        return true;
    }
    // The decoder's tail must be the slot's kept KV's last tokens.
    bool rollback_slot(uint32_t slot, std::span<const int32_t> tail, uint64_t committed, std::string& err) override {
        if (slot >= slots.size() || committed > slots[slot].kv.size()) return (err = "rollback past the KV", false);
        const std::vector<int32_t>& kv = slots[slot].kv;
        const size_t keep = std::min<size_t>(committed, sv::kTailTokens);
        const auto   from = kv.begin() + std::ptrdiff_t(committed - keep);
        if (!std::equal(tail.begin(), tail.end(), from, from + std::ptrdiff_t(keep))) {
            return (err = "rollback tail is not the kept KV's", false);
        }
        slots[slot].look.tokens.assign(tail.begin(), tail.end());
        slots[slot].look.fed = committed;
        ++rollbacks;
        return true;
    }

private:
    static int32_t pick(const Slot& s, int32_t p) {
        uint64_t h = s.look.fed * 1315423911ull;
        for (const int32_t t : s.look.tokens) h = h * 131u + uint64_t(t);
        if (p >= 3) h ^= uint64_t(s.kv[size_t(p - 3)]) * 2654435761ull;
        return int32_t(2u + h % (kSpecVocab - 2u));  // never the EOS id 1
    }
    bool row(uint32_t slot, int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string& err) {
        if (slot >= slots.size() || p < 0 || size_t(p) > slots[slot].kv.size()) return (err = "row off its KV", false);
        Slot& s = slots[slot];
        s.kv.resize(size_t(p));  // rows past p are stale: no row reads them before it is written again
        s.kv.push_back(token);
        s.look.push(token);
        logits.clear();
        if (want) {
            logits.assign(kSpecVocab, 0.0f);
            logits[size_t(pick(s, p))] = 10.0f;
        }
        return true;
    }
};

// Drafts from the plain run's fed tokens (`truth` a slot): right for the first `good` of a proposal, then wrong.
class OracleDrafts final : public sv::DraftSource {
public:
    std::vector<std::vector<int32_t>> truth = std::vector<std::vector<int32_t>>(4u);
    uint32_t                          good  = 0u;
    uint64_t                          kept  = 0u;

    bool draft(uint32_t slot, int32_t p, int32_t, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        for (uint32_t i = 0; i < depth; ++i) {
            const size_t  at    = size_t(p) + 1u + i;
            const int32_t right = at < truth[slot].size() ? truth[slot][at] : 2;
            out.push_back(i < good ? right : (right == 2 ? 3 : 2));
        }
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t n, std::string&) override {
        kept += n;
        return true;
    }
};

// Every "tok" of the frames of request `id` (any id when 0), in order.
std::vector<int32_t> frame_tokens(const std::vector<std::string>& frames, uint64_t id = 0u) {
    std::vector<int32_t> out;
    for (const std::string& f : frames) {
        const size_t at = f.find("\"tok\":");
        if (at == std::string::npos) continue;
        if (id != 0u && f.find("\"id\":" + std::to_string(id) + ",") == std::string::npos) continue;
        out.push_back(int32_t(std::strtol(f.c_str() + at + 6u, nullptr, 10)));
    }
    return out;
}

std::string spec_request(uint64_t id, uint32_t max_tokens, bool v2) {
    return std::string("{\"cmd\":\"") + (v2 ? "enqueue\",\"req_id\":" : "generate\",\"id\":") + std::to_string(id) +
           ",\"prompt_ids\":[5,6,7,8,9],\"max_tokens\":" + std::to_string(max_tokens) + ",\"temperature\":0.0}";
}

// Protocol v1, one request: the plain greedy decode, then speculative decode with `good` right drafts of 5.
struct V1Run {
    std::vector<int32_t> tokens;
    sv::SpecStats        stats;
    uint32_t             rollbacks = 0u;
    size_t               widest    = 0u;
    std::vector<int32_t> fed;  // slot 0's KV after the run
};

V1Run run_v1(OracleDrafts* drafts, const char* nextn, uint32_t depth_cap = 16u) {
    std::vector<std::string> frames;
    sv::Wire                 wire([&frames](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire);
    SpecModel                model;
    model.depth_cap = depth_cap;
    sv::Loop                       loop(model, wire, inbox, kSpecVocab, 512u);
    std::optional<sv::SpecDecoder> spec;
    if (drafts != nullptr) spec.emplace(model, *drafts, mt::parse_mtp_config(nextn));
    loop.set_speculation(spec.has_value() ? &*spec : nullptr);
    inbox.line(spec_request(7u, 23u, false));
    p3::StdioGenerateReq req;
    const bool           ok = inbox.next(req) && loop.serve(req);
    V1Run                out{ok ? frame_tokens(frames) : std::vector<int32_t>{}, {}, model.rollbacks, model.widest,
              model.slots[0].kv};
    if (spec.has_value()) out.stats = spec->stats();
    return out;
}

void check_mtp_v1_parity() {
    const V1Run plain = run_v1(nullptr, "0");
    check(plain.tokens.size() == 23u && plain.widest == 0u, "the plain greedy run emits 23 tokens on one row steps");
    for (const uint32_t good : {0u, 2u, 5u}) {
        OracleDrafts drafts;
        drafts.good     = good;
        drafts.truth[0] = plain.fed;
        const V1Run run = run_v1(&drafts, "5");
        std::printf("mtp v1 %u/5 right drafts: %llu of %llu accepted in %llu verifies, %u rollbacks, %zu tokens\n",
                    good, static_cast<unsigned long long>(run.stats.accepted),
                    static_cast<unsigned long long>(run.stats.drafted),
                    static_cast<unsigned long long>(run.stats.verifies), run.rollbacks, run.tokens.size());
        const bool  all = good == 5u;
        const bool  counts = good == 0u  ? run.stats.accepted == 0u
                             : all        ? run.stats.accepted == run.stats.drafted
                                          : run.stats.accepted > 0u && run.stats.accepted <= 2u * run.stats.verifies &&
                                       run.stats.accepted < run.stats.drafted;
        check(run.tokens == plain.tokens && run.stats.verifies > 0u && run.widest == 6u && counts &&
                  (all ? run.rollbacks == 0u : run.rollbacks > 0u) &&
                  drafts.kept == run.stats.accepted + run.stats.verifies,
              "v1 " + std::to_string(good) + "/5 right drafts: tokens identical to plain greedy, " +
                  std::to_string(run.stats.accepted) + " of " + std::to_string(run.stats.drafted) + " accepted in " +
                  std::to_string(run.stats.verifies) + " verifies, " + std::to_string(run.rollbacks) + " rollbacks");
    }
    OracleDrafts narrow;
    narrow.good     = 5u;
    narrow.truth[0] = plain.fed;
    const V1Run one = run_v1(&narrow, "5", 1u);
    check(one.tokens == plain.tokens && one.widest == 2u, "a 1 draft verify room (combined read) verifies 2 rows");
    const V1Run off = run_v1(&narrow, "0");
    check(off.tokens == plain.tokens && off.stats.verifies == 0u && off.widest == 0u, "NEXTN=0 steps one row as before");
    check(sv::format_mtp_stats(sv::SpecStats{12u, 7u, 3u}) == "[STATS] mtp accepted=7 drafted=12 verifies=3",
          "the stats line names accepted and drafted");
}

// Protocol v2 with two greedy requests in flight: BatchLoop steps each slot's anchor and drafts in one step_batch.
std::vector<std::vector<int32_t>> run_v2(SpecModel& model, OracleDrafts* drafts, sv::SpecStats& stats) {
    std::vector<std::string> frames;
    sv::Wire                 wire([&frames](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true);
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 4u;
    cfg.max_positions = 512u;
    sv::BatchLoop                  loop(model, wire, inbox, kSpecVocab, cfg);
    std::optional<sv::SpecDecoder> spec;
    if (drafts != nullptr) spec.emplace(model, *drafts, mt::parse_mtp_config("auto"));
    loop.set_speculation(spec.has_value() ? &*spec : nullptr);
    inbox.line(spec_request(1u, 19u, true));
    inbox.line(spec_request(2u, 27u, true));
    for (int i = 0; i < 200 && (i == 0 || !loop.scheduler().empty()); ++i) {
        if (!loop.tick()) break;
    }
    if (spec.has_value()) stats = spec->stats();
    return {frame_tokens(frames, 1u), frame_tokens(frames, 2u)};
}

void check_mtp_v2_parity() {
    SpecModel                               plain_model;
    sv::SpecStats                           none;
    const std::vector<std::vector<int32_t>> plain = run_v2(plain_model, nullptr, none);
    check(plain[0].size() == 19u && plain[1].size() == 27u, "the plain B=2 run emits 19 and 27 tokens");
    for (const uint32_t good : {0u, 2u, 5u}) {
        SpecModel    model;
        OracleDrafts drafts;
        drafts.good  = good;
        drafts.truth = {plain_model.slots[0].kv, plain_model.slots[1].kv, {}, {}};
        sv::SpecStats stats;
        const bool    same = run_v2(model, &drafts, stats) == plain;
        std::printf("mtp v2 B=2 %u/5 right drafts: %llu of %llu accepted in %llu verifies, %u rollbacks\n", good,
                    static_cast<unsigned long long>(stats.accepted), static_cast<unsigned long long>(stats.drafted),
                    static_cast<unsigned long long>(stats.verifies), model.rollbacks);
        check(same && stats.verifies > 0u && model.widest >= 12u && (good == 5u) == (model.rollbacks == 0u),
              "v2 B=2 " + std::to_string(good) + "/5 right drafts: both requests identical to plain greedy (" +
                  std::to_string(stats.accepted) + " of " + std::to_string(stats.drafted) + " accepted, " +
                  std::to_string(model.widest) + " row steps)");
    }
}

class CountingWrongDrafts final : public sv::DraftSource {
public:
    uint64_t draft_calls = 0u;
    uint64_t commit_calls = 0u;

    bool draft(uint32_t, int32_t, int32_t anchor, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        ++draft_calls;
        out.assign(depth, anchor == 2 ? 3 : 2);
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t, std::string&) override {
        ++commit_calls;
        return true;
    }
};

void check_suffix_drafter_integration() {
    SpecModel plain_model;
    sv::SpecStats none;
    const std::vector<int32_t> plain = run_v2(plain_model, nullptr, none)[0];

    // 1. Default ON (BANZ_DSV41_SUFFIX_DRAFT unset): second chat matching first chat hits suffix trie and skips neural draft.
    set_env("BANZ_DSV41_SUFFIX_DRAFT", nullptr);
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&frames](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true);
        SpecModel                model;
        CountingWrongDrafts      drafts;
        banz::dsv41::sched::SchedConfig cfg{};
        cfg.max_slots     = 4u;
        cfg.max_positions = 512u;
        sv::BatchLoop   loop(model, wire, inbox, kSpecVocab, cfg);
        sv::SpecDecoder spec(model, drafts, mt::parse_mtp_config("5"));
        loop.set_speculation(&spec);

        inbox.line(spec_request(11u, 19u, true));
        for (int i = 0; i < 100 && (i == 0 || !loop.scheduler().empty()); ++i) {
            if (!loop.tick()) break;
        }
        const uint64_t calls_after_r1 = drafts.draft_calls;
        inbox.line(spec_request(12u, 19u, true));
        for (int i = 0; i < 100 && (i == 0 || !loop.scheduler().empty()); ++i) {
            if (!loop.tick()) break;
        }
        const std::vector<int32_t> r1 = frame_tokens(frames, 11u);
        const std::vector<int32_t> r2 = frame_tokens(frames, 12u);
        const sv::SpecStats        st = spec.stats();
        const std::string          sl = sv::format_mtp_stats(st);
        check(spec.suffix_enabled() && r1 == plain && r2 == plain && st.suffix_hits > 0u &&
                  st.suffix_accepted > 0u && st.suffix_drafted >= st.suffix_accepted &&
                  drafts.draft_calls < calls_after_r1 + 4u &&
                  sl.find("suffix_hits=") != std::string::npos && sl.find("suffix_accepted=") != std::string::npos,
              "suffix drafter: cross-chat repeat hits trie, skips neural draft, preserves greedy parity");
    }

    // 2. Sampled suffix propose_batch returns exact q_rows and skips DraftSource::draft_batch.
    {
        SpecModel           model;
        CountingWrongDrafts drafts;
        sv::SpecDecoder     spec(model, drafts, mt::parse_mtp_config("5"));
        const std::vector<int32_t> hist{10, 11, 12, 13, 14};
        spec.observe_chat(100u, hist);
        spec.forget_chat(100u);
        const std::vector<int32_t> tail{10, 11};
        spec.observe_chat(101u, tail);
        std::vector<sv::SpecLane> lanes{sv::SpecLane{0u, 2, 11, {}, 0u, 0u, {}, {}, 101u, false}};
        banz::spec::SampleShape   sampled{};
        sampled.temperature = 0.8f;
        const std::vector<sv::DraftReq> reqs{
            sv::DraftReq{0u, 2, 11, 3u, sampled, banz::spec::DrawKey{42u, 101u}, 0u, 101u}};
        std::vector<sv::BatchRow> brows;
        std::string               err;
        const bool                ok = spec.propose_batch(lanes, {0u}, reqs, brows, err);
        check(ok && lanes[0].from_suffix && lanes[0].drafts == std::vector<int32_t>({12, 13, 14}) &&
                  lanes[0].q_rows.size() == 3u && drafts.draft_calls == 0u,
              "suffix drafter: sampled propose_batch emits lossless q_rows with 0 neural draft calls: " + err);
    }

    // 3. BANZ_DSV41_SUFFIX_DRAFT=0 disables suffix drafting cleanly.
    set_env("BANZ_DSV41_SUFFIX_DRAFT", "0");
    {
        SpecModel           model;
        CountingWrongDrafts drafts;
        sv::SpecDecoder     spec(model, drafts, mt::parse_mtp_config("5"));
        const std::vector<int32_t> hist{10, 11, 12, 13, 14};
        spec.observe_chat(200u, hist);
        spec.forget_chat(200u);
        const std::vector<int32_t> tail{10, 11};
        spec.observe_chat(201u, tail);
        sv::SpecLane              lane{0u, 2, 11, {}, 0u, 0u, {}, {}, 201u, false};
        std::vector<sv::BatchRow> brows;
        std::string               err;
        const bool                ok = spec.propose(lane, 3u, brows, err);
        check(!spec.suffix_enabled() && ok && !lane.from_suffix && spec.stats().suffix_hits == 0u &&
                  drafts.draft_calls == 1u,
              "BANZ_DSV41_SUFFIX_DRAFT=0 disables suffix trie and routes to neural draft");
    }
    set_env("BANZ_DSV41_SUFFIX_DRAFT", nullptr);
}

void check_goodput_k_integration() {
    SpecModel     plain_model;
    sv::SpecStats none;
    const std::vector<int32_t> plain = run_v2(plain_model, nullptr, none)[0];

    set_env("BANZ_DSV41_SUFFIX_DRAFT", "0");
    set_env("BANZ_DSV41_GOODPUT_K", "1");
    set_env("BANZ_SPEC_STEP_CURVE", "1:10.0:3.0,2:12.0:3.0");
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&frames](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true);
        SpecModel                model;
        CountingWrongDrafts      drafts;
        banz::dsv41::sched::SchedConfig cfg{};
        cfg.max_slots     = 4u;
        cfg.max_positions = 512u;
        sv::BatchLoop   loop(model, wire, inbox, kSpecVocab, cfg);
        sv::SpecDecoder spec(model, drafts, mt::parse_mtp_config("5"));
        loop.set_speculation(&spec);

        inbox.line(spec_request(31u, 19u, true));
        for (int i = 0; i < 100 && (i == 0 || !loop.scheduler().empty()); ++i) {
            if (!loop.tick()) break;
        }
        const std::vector<int32_t> got = frame_tokens(frames, 31u);
        check(spec.goodput_enabled() && got == plain && spec.stats().verifies < 12u,
              "BANZ_DSV41_GOODPUT_K=1 shrinks K on 0%-accept high-entropy slot while keeping exact tokens (" +
                  std::to_string(spec.stats().verifies) + " verifies)");

        // Per-slot differentiation: high-accept chat keeps drafts while low-accept chat shrinks K.
        sv::SpecDecoder spec2(model, drafts, mt::parse_mtp_config("5"));
        sv::SpecLane hi{0u, 1, 5, {6, 7, 8, 9, 10}, 0u, 0u, {}, {}, 501u, false};
        sv::SpecLane lo{1u, 1, 5, {6, 7, 8, 9, 10}, 0u, 0u, {}, {}, 502u, false};
        const std::vector<int32_t> hi_toks{6, 7, 8, 9, 10, 11};
        const std::vector<int32_t> lo_toks{2, 2, 2, 2, 2, 2};
        std::string                err;
        for (int k = 0; k < 4; ++k) {
            check(spec2.accept_greedy(hi, hi_toks, err), "goodput hi accept");
            check(spec2.accept_greedy(lo, lo_toks, err), "goodput lo accept");
        }
        const std::vector<uint32_t> ks = spec2.plan_depths({501u, 502u}, {0u, 1u}, {5u, 5u});
        check(ks.size() == 2u && ks[0] > ks[1] && ks[1] == 0u,
              "BANZ_DSV41_GOODPUT_K=1 keeps K=" + std::to_string(ks[0]) + " on high-accept lane and shrinks K=" +
                  std::to_string(ks[1]) + " on low-accept lane");
    }
    set_env("BANZ_DSV41_GOODPUT_K", nullptr);
    set_env("BANZ_SPEC_STEP_CURVE", nullptr);
    set_env("BANZ_DSV41_SUFFIX_DRAFT", nullptr);
}

} // namespace

// ---- The DSpark graphs (Wave 13): commit and draft plans, rings, tap rows, the Markov head, fail closed ----

constexpr const char* kMtpPack = "/mnt/data1/banz-packs/deepseek_v4_1_flash_1214_tp4";

// The rank's one row options as the session gives them on Gaudi 2's whole window: every backbone layer and the auto
// tile buffer (23 MiB a buffer, the live budget).
dw::DriverOptions mtp_one(const std::string& repo) {
    dw::DriverOptions o;
    o.spec_path           = repo + "/models/deepseek_v4_1_flash_1214.json";
    o.budget.buffer_bytes = 0u;
    for (uint32_t l = 0; l < 40u; ++l) o.layers.push_back(l);
    return o;
}

// A TP4 rank 0 with DSpark on and `slots` chat slots on the CPU: a backbone driver of layers 0 and 1 (the kernels the
// DSpark plans share), RoPE tables at fake addresses, and every DSpark slot (session mtp_slots) bound to `addrs` when
// given, else to fake addresses.
bool mtp_cpu_rank(const std::string& repo, ss::Config& cfg, ss::Rank& r, uint32_t slots, std::string& err,
                  const dw::WeightAddrs* addrs = nullptr) {
    cfg.mtp       = true;
    cfg.max_slots = slots;
    r.cfg         = &cfg;
    dw::DriverOptions back = mtp_one(repo);
    back.layers            = {0u, 1u};
    std::vector<dw::WeightSlot> mtp;
    if (!r.driver.compile(back, &err) || !ss::mtp_slots(r, mtp_one(repo), mtp, err)) return false;
    r.addrs = addrs != nullptr ? *addrs : slot_addrs(mtp);
    Bump m{0x0000030000000000ull};
    for (const ge::RopeTableKey& k : dw::rope_keys(r.driver.graph())) {
        r.views.rope.push_back({k, 128u, 4096u, m.take(128u * 4096u * 4u)});
    }
    return true;
}

// Every DSpark plan of a CPU rank (session build_mtp), memory from a bump allocator.
bool mtp_cpu_plans(const std::string& repo, ss::Config& cfg, ss::Rank& r, ss::MtpRank& m, std::string& err,
                   const dw::WeightAddrs* addrs = nullptr) {
    auto             bump = std::make_shared<Bump>(Bump{0x0000040000000000ull});
    const ss::TakeFn take = [bump](uint64_t bytes) { return bump->take(bytes); };
    return mtp_cpu_rank(repo, cfg, r, 4u, err, addrs) && ss::build_mtp(r, mtp_one(repo), take, m, err);
}

// One plan's verdict: the compile report clean (no error, missing kernel or unread spec key), the trace with no
// error and the activation plan complete; `line` gets its record count, arena and tile buffers.
bool mtp_plan_clean(const ss::MtpPlan& p, std::string& line) {
    const ge::CompileVerificationReport& rep  = p.driver.graph().verification();
    const act::ActivationPlan&           plan = p.driver.activation_plan();
    line = std::to_string(p.rows) + " rows: " + std::to_string(p.driver.graph().total_op_count()) + " graph ops, " +
           std::to_string(p.driver.trace().ops.size()) + " records, " + std::to_string(p.driver.gemms().size()) +
           " tiled GEMMs, arena " + std::to_string(plan.arena_bytes) + " B, tile buffers 2 x " +
           std::to_string(p.driver.budget().buffer_bytes >> 20u) + " MiB, " + std::to_string(rep.errors.size()) +
           " errors, " + std::to_string(rep.missing_kernels.size() + rep.unhandled_spec_keys.size()) + " warnings";
    return rep.ok && rep.errors.empty() && rep.missing_kernels.empty() && rep.unhandled_spec_keys.empty() &&
           p.driver.trace().ok && p.driver.trace().errors.empty() && plan.complete();
}

// One live step of plan `p` on a recording port under the serving fast path the session arms (arm_mtp: sparse experts
// reading fake picks back, prepared and chained launches), its kernels registered and collectives answered on the
// host: every record binds and launches. `reads` counts the router read backs.
bool mtp_port_step(ss::MtpPlan& p, size_t& reads, std::string& err) {
    if (!register_trace_kernels(p.driver.trace(), p.driver.registry())) return (err = "kernel registry", false);
    if (!p.driver.enable_fast_path(dw::fast_path_from_env(fake_picks(reads)), &err)) return false;
    banz::testing::RecordingPort port;
    banz::LiveStepBuffers        b = p.driver.buffers(kArenaVa);
    b.collective_cb = [](const banz::OpDispatchRecord&, uint64_t, std::string*) { return true; };
    p.driver.executor().set_launch_port(&port);
    const banz::StepExecTrace live = p.driver.executor().execute_live_step(p.driver.request(), b);
    p.driver.executor().set_launch_port(nullptr);
    if (!live.ok) err = live.errors.empty() ? std::string("refused") : live.errors[0];
    return live.ok;
}

// The commit plans (1, 4, 8, 16 rows) and the draft plan (5 rows) compile, tile on the 23 MiB budget, plan every
// activation and run a step on the recording port with no error, warning, unrouted record or gap.
void check_mtp_plans(const std::string& repo) {
    ss::Config  cfg;
    ss::Rank    r;
    ss::MtpRank m;
    std::string err;
    const bool  ok = mtp_cpu_plans(repo, cfg, r, m, err);
    check(ok && m.commits.size() == ss::kMtpCommitRows.size() && m.draft != nullptr,
          "every DSpark plan builds (commits of 1, 4, 8, 16 rows, the 5 row draft): " + err);
    if (!ok) return;
    std::vector<ss::MtpPlan*> plans{m.draft.get()};
    for (const auto& c : m.commits) plans.push_back(c.get());
    for (ss::MtpPlan* p : plans) {
        std::string line, why;
        const bool  draft = p == m.draft.get();
        const bool  clean = mtp_plan_clean(*p, line);
        std::printf("DSpark %s plan, %s\n", draft ? "draft" : "commit", line.c_str());
        check(clean && p->driver.budget().buffer_bytes == 23ull << 20u, std::string("the DSpark ") +
                  (draft ? "draft" : "commit") + " plan of " + line + " is clean on the 23 MiB budget");
        size_t     reads = 0u;
        const bool ran   = mtp_port_step(*p, reads, why);
        check(ran && reads == (draft ? 3u : 0u), "the DSpark plan of " + std::to_string(p->rows) + " rows runs (" +
                                                     std::to_string(reads) + " router read backs): " + why);
    }
    std::printf("DSpark rings: %u pool rows a slot (3 stages, 2 blocks each), %llu B for 4 slots\n", m.pool.rows,
                static_cast<unsigned long long>(uint64_t(m.pool.rows) * 512u * 2u * 4u));
}

// The graphs' shape: the commit graph opens stage 0 with the tap's FP8 grid, main_proj and main_norm and runs each
// stage's window KV alone (no embedding, no head); the draft graph embeds, runs three window blocks of 128 experts top
// 3 whose list holds the window and the draft block, then mtp_final_norm and the head.
void check_mtp_graph_shape(const std::string& repo) {
    ge::LayerGraph    commit, draft;
    std::string       err;
    dw::DriverOptions c = ss::mtp_options(mtp_one(repo), dw::GraphKind::MtpCommit, 4u);
    dw::DriverOptions d = ss::mtp_options(mtp_one(repo), dw::GraphKind::MtpDraft, 5u);
    const bool        ok = dw::compile_graph(c, commit, &err) && dw::compile_graph(d, draft, &err);
    check(ok, "both DSpark graphs compile: " + err);
    if (!ok) return;
    std::vector<std::string> ops0, ops1;
    for (const auto& op : commit.layers()[0].ops) ops0.push_back(op.name);
    for (const auto& op : commit.layers()[1].ops) ops1.push_back(op.name);
    const std::vector<std::string> kv = {"mla_qkv_a_proj", "mla_kv_norm", "mla_kv_rope", "mla_kv_act_quant",
                                         "kv_win_write"};
    std::vector<std::string> want0 = {"mtp_tap_act_quant", "mtp_main_proj", "mtp_main_norm"};
    want0.insert(want0.end(), kv.begin(), kv.end());
    check(commit.selected_layer_ids() == std::vector<uint32_t>{40u, 41u, 42u} && commit.prologue_ops().empty() &&
              commit.epilogue_ops().empty() && ops0 == want0 && ops1 == kv,
          "the commit graph: stage 0 makes main_x, every stage writes its window KV, no embedding or head");
    const ge::OpAttentionPayload* ap = nullptr;
    const ge::OpMoeDispatchPayload* route = nullptr;
    for (const auto& op : draft.layers()[2].ops) {
        if (op.name == "attn_causal_paged") ap = std::get_if<ge::OpAttentionPayload>(&op.payload);
        if (op.name == "moe_route") route = std::get_if<ge::OpMoeDispatchPayload>(&op.payload);
    }
    const auto& epi = draft.epilogue_ops();
    const bool attn = ap != nullptr && ap->sparse_topk == 133u && ap->list_window == 128u &&
                      ap->mask_mode == ge::AttentionMaskMode::DSASparse;
    const bool moe  = route != nullptr && route->n_routed_experts == 128u && route->top_k == 3u &&
                     route->n_local_experts == 32u;
    check(attn && moe && draft.prologue_ops().size() == 1u && epi.size() == 2u && epi[0].name == "mtp_final_norm" &&
              epi[1].name == "lm_head_sram_shortlist",
          "the draft graph: window blocks of 133 list entries and 128 experts top 3 (32 a rank), mtp_final_norm, head");
    dw::DriverOptions bad = c;
    bad.layers            = {40u};
    ge::LayerGraph g;
    check(!dw::compile_graph(bad, g, &err) && err.find("every stage layer") != std::string::npos,
          "a DSpark graph of one stage is refused naming the stage layers: " + err);
}

// Every rank file's table of contents merged as the card upload merges it (rank `own`'s tensors, then every rank's
// shared expert pieces as "<name>@r<rank>"), at fake addresses; false when a rank file does not open.
bool merged_toc(uint32_t own, ge::BnzwWeightMap& map, std::string& err) {
    map = ge::BnzwWeightMap{};
    for (uint32_t r = 0; r < 4u; ++r) {
        ge::BnzwLoader loader;
        if (!loader.open(std::string(kMtpPack) + "/rank" + std::to_string(r) + ".bnzw", true, &err)) return false;
        const ge::BnzwWeightMap one = loader.build_weight_views(0x0000600000000000ull * (r + 1u));
        for (const auto& [name, view] : one.by_name) {
            if (r == own) map.by_name[name] = view;
            if (name.find("shared_experts.") != std::string::npos) map.by_name[dw::piece_name(name, r)] = view;
        }
    }
    return true;
}

// Against the real pack's schema: every slot of both DSpark graphs binds by name, dtype and shape from rank 0's
// merged upload map, and every DSpark plan builds over those bound addresses.
void check_mtp_real_toc(const std::string& repo) {
    if (!std::filesystem::exists(std::string(kMtpPack) + "/rank0.bnzw")) {
        std::printf("SKIP: the real pack is not at %s\n", kMtpPack);
        return;
    }
    ge::BnzwWeightMap map;
    std::string       err;
    ss::Config        cfg;
    ss::Rank          r;
    cfg.mtp = true;
    r.cfg   = &cfg;
    std::vector<dw::WeightSlot> slots;
    dw::WeightAddrs             bound;
    const bool ok = merged_toc(0u, map, err) && ss::mtp_slots(r, mtp_one(repo), slots, err) &&
                    dw::bind_slots(slots, map, bound, &err);
    std::printf("DSpark slots bound from the real rank 0 map: %zu slots (%zu GEMM B, %zu params, %zu pieces)\n",
                slots.size(), bound.op_weight_vas.size(), bound.params.size(), bound.sources.size());
    check(ok, "every DSpark slot binds from the real rank0..3 TOC by name, dtype and shape: " + err);
    if (!ok) return;
    ss::Config  cfg2;
    ss::Rank    r2;
    ss::MtpRank m;
    check(mtp_cpu_plans(repo, cfg2, r2, m, err, &bound), "every DSpark plan builds over the real TOC's slots: " + err);
}

// Fail closed: a DSpark tensor missing from the upload is refused naming it (main_proj's scale, the last stage's
// norm); a pack without the Markov head and a bad BANZ_DSV41_NEXTN are refused before any card opens.
void check_mtp_fail_closed(const std::string& repo) {
    ss::Config cfg;
    ss::Rank   r;
    cfg.mtp = true;
    r.cfg   = &cfg;
    std::vector<dw::WeightSlot> slots;
    std::string                 err;
    check(ss::mtp_slots(r, mtp_one(repo), slots, err), "the DSpark slots: " + err);
    ge::BnzwWeightMap full;
    for (const dw::WeightSlot& s : slots) full.by_name[s.tensor] = ge::BnzwTensorView{0x1000u, 256u, s.dtype, s.shape};
    dw::WeightAddrs out;
    check(dw::bind_slots(slots, full, out, &err), "every DSpark slot binds from a full map: " + err);
    for (const char* name : {"mtp.0.main_proj.scale", "mtp.2.norm.weight", "mtp.1.ffn.experts.4.w2.weight"}) {
        ge::BnzwWeightMap less = full;
        less.by_name.erase(name);
        check(!dw::bind_slots(slots, less, out, &err) && err.find(name) != std::string::npos,
              std::string("a missing ") + name + " fails closed naming it: " + err);
    }
    dw::MarkovTables t;
    check(!dw::load_markov_tables("/nonexistent-pack/rank0.bnzw", t, &err) && t.embed.empty(),
          "a pack with no rank file has no Markov head: " + err);
    ss::Config off;
    off.mtp = false;
    r.cfg   = &off;
    check(ss::mtp_slots(r, mtp_one(repo), slots, err) && slots.empty(), "NEXTN off binds no DSpark slot");
    for (const char* raw : {"6", "-1", "two", "5x"}) {
        bool ok = true;
        (void)sv::mtp::parse_mtp_config(raw, &ok);
        check(!ok, std::string("BANZ_DSV41_NEXTN=") + raw + " is refused");
    }
}

// The real Markov head: two FP32 tables of 129,280 x 256 from rank 0's BF16 tensors, every value finite.
void check_mtp_markov_real() {
    if (!std::filesystem::exists(std::string(kMtpPack) + "/rank0.bnzw")) return;
    dw::MarkovTables t;
    std::string      err;
    const bool       ok = dw::load_markov_tables(std::string(kMtpPack) + "/rank0.bnzw", t, &err);
    size_t           bad = 0u;
    for (const float v : t.embed) bad += std::isfinite(v) ? 0u : 1u;
    for (const float v : t.head) bad += std::isfinite(v) ? 0u : 1u;
    check(ok && t.vocab == 129280u && t.rank == 256u && t.embed.size() == 129280u * 256u &&
              t.head.size() == t.embed.size() && bad == 0u && t.pairs().ready(),
          "the real Markov head loads as two finite FP32 tables of 129280 x 256: " + err);
}

// The host ring: lists of the window's committed rows then the draft rows, rows it does not hold left out, the
// rollback cut, the tap log, the top candidates and the pack names.
void check_mtp_host_ring() {
    dw::MtpRing          ring;
    std::vector<int32_t> meta, list;
    std::string          err;
    check(ring.draft_lists(0, 5u, 133u, meta, list, &err) && meta.size() == 20u && list.size() == 665u &&
              list[0] == 0 && list[4] == 4 && list[5] == -1 && meta[3] == 5 && meta[4] == 160 && meta[5] == 1,
          "a new sequence lists the 5 draft rows alone: " + err);
    ring.committed(0, 300u);
    bool lists = ring.draft_lists(300, 5u, 133u, meta, list, &err) && meta[3] == 133;
    lists      = lists && list[0] == int32_t(172u % 160u) && list[127] == int32_t(299u % 160u) &&
            list[128] == int32_t(300u % 160u) && list[132] == int32_t(304u % 160u);
    check(lists && std::equal(list.begin(), list.begin() + 133, list.begin() + 133),
          "a full window lists positions 172 to 299 oldest first, then the 5 draft rows, every row alike: " + err);
    ring.drafted(300, 5u);
    ring.committed(300, 2u);
    const mt::KvRollbackPlan cut = mt::compute_kv_rollback_plan(300u, 2u, 5u, 128u, 160u);
    ring.taken_back(cut);
    check(cut.valid && ring.holds(301) && !ring.holds(302) && !ring.holds(304) &&
              ring.draft_lists(303, 5u, 133u, meta, list, &err) && meta[3] == 127 + 5,
          "after 2 kept of 5 the rejected rows are cut and the gap at 302 is left out of the next list: " + err);
    check(!ring.draft_lists(10, 5u, 4u, meta, list, &err), "a list past its width is refused");
    dw::MtpTapLog log(4u, 160u);
    log.put(7, std::vector<uint16_t>{1, 2, 3, 4});
    log.put(167, std::vector<uint16_t>{5, 6, 7, 8});
    log.put(8, std::vector<uint16_t>{1, 2});
    check(log.row(7) == nullptr && log.row(167) != nullptr && log.row(167)[3] == 8 && log.row(8) == nullptr,
          "the tap log keeps the newest position of a ring row and ignores a row of another width");
    std::vector<int32_t> ids;
    std::vector<float>   vals;
    const float          nan = std::numeric_limits<float>::quiet_NaN();
    dw::top_candidates(std::vector<float>{1.0f, 3.0f, nan, 3.0f, 2.0f}, 3u, ids, vals);
    check(ids == std::vector<int32_t>{1, 3, 4} && vals == std::vector<float>{3.0f, 3.0f, 2.0f},
          "top candidates: best first, ties to the lower id, NaN left out");
    check(dw::mtp_tensor_name("layers.41.attn.wq_a.weight", 40u) == "mtp.1.attn.wq_a.weight" &&
              dw::mtp_tensor_name("layers.40.ffn.shared_experts.w1.weight@r3", 40u) ==
                  "mtp.0.ffn.shared_experts.w1.weight@r3" &&
              dw::mtp_tensor_name("layers.39.attn.wq_a.weight", 40u) == "layers.39.attn.wq_a.weight" &&
              dw::mtp_tensor_name("head.weight", 40u) == "head.weight",
          "stage layer tensors take their pack names, backbone ones stay");
}

// What a slot's rings owe (mtp_commit_runs): the logged rows of the window the ring does not hold, in runs of
// consecutive positions of at most 16 rows; and the Markov walk (mtp_walk): each pick the argmax of a draft row's
// candidates plus the pair term from the pick before it.
void check_mtp_runs_and_walk() {
    dw::MtpRing   ring;
    dw::MtpTapLog log(4u, 160u);
    for (int32_t p = 0; p < 40; ++p) {
        if (p != 10) log.put(p, std::vector<uint16_t>{uint16_t(p), 0, 0, 0});
    }
    using Runs = std::vector<std::pair<int32_t, uint32_t>>;
    check(dw::mtp_commit_runs(ring, log, 40, 16u) == Runs{{0, 10u}, {11, 16u}, {27, 13u}},
          "a gap at 10 splits the runs, 16 rows at most a run");
    ring.committed(0, 20u);
    check(dw::mtp_commit_runs(ring, log, 40, 16u) == Runs{{20, 16u}, {36, 4u}}, "rows the ring holds are not owed");
    std::vector<uint16_t> rows;
    check(log.gather(11, 3u, rows) && rows.size() == 12u && rows[0] == 11u && rows[8] == 13u &&
              !log.gather(9, 2u, rows) && rows.empty(),
          "a run's rows gather back to back; a run over an unlogged row is refused");
    for (int32_t p = 140; p < 300; ++p) log.put(p, std::vector<uint16_t>{1, 2, 3, 4});
    const dw::MtpRing fresh;
    const Runs        late = dw::mtp_commit_runs(fresh, log, 300, 16u);
    check(late.size() == 8u && late.front() == std::pair<int32_t, uint32_t>{172, 16u} && late.back().first == 284,
          "only the window before the draft is owed: positions 172 to 299 in 8 runs of 16");
    const std::vector<float> embed = {1.0f, 0.0f, 0.0f, 2.0f}, head = {0.0f, 0.0f, 5.0f, 0.0f};
    const banz::spec::PairTables         pairs{embed.data(), head.data(), 1u, 4u};
    const float                          inf = std::numeric_limits<float>::infinity();
    const std::vector<std::vector<float>> logits = {{0.0f, 3.0f, 2.0f, -inf}, {0.0f, 3.0f, 2.0f, 1.0f}};
    const sv::mtp::MtpConfig             cfg{};
    check(ss::mtp_walk(cfg, pairs, logits, 0, 2u, 2u) == std::vector<int32_t>{2, 1},
          "the pair term after anchor 0 lifts token 2 (2 + 5 over 3), then token 1 after 2 (no pair term)");
    check(ss::mtp_walk(cfg, pairs, logits, 0, 2u, 1u) == std::vector<int32_t>{1, 1},
          "one candidate a row: token 2 is not a candidate of the first row");
    check(ss::mtp_walk(cfg, pairs, logits, 0, 1u, 2u).size() == 1u && ss::mtp_walk(cfg, pairs, {}, 0, 5u, 2u).empty(),
          "the walk stops at the depth and at the rows given");
}

// The host side of one draft, verify and commit at p = 100 after 100 committed positions: the draft block's rows leave
// the lists, the verify keeps 3 rows (anchor and 2 drafts), the plan's cut names the 2 rejected rows, and the commit
// owes exactly the kept rows 100 to 102.
void check_mtp_draft_cycle() {
    dw::MtpRing   ring;
    dw::MtpTapLog log(4u, 160u);
    for (int32_t q = 0; q < 105; ++q) log.put(q, std::vector<uint16_t>{1, 1, 1, 1});
    ring.committed(0, 100u);
    ring.drafted(100, 5u);
    const mt::KvRollbackPlan cut = mt::compute_kv_rollback_plan(100u, 3u, 5u, 128u, 160u);
    ring.taken_back(cut);
    const std::vector<std::pair<int32_t, uint32_t>> owed = dw::mtp_commit_runs(ring, log, 103, 16u);
    check(cut.valid && cut.truncated_count == 2u && owed == std::vector<std::pair<int32_t, uint32_t>>{{100, 3u}},
          "after 3 kept of the block the commit owes rows 100 to 102 alone");
    ring.committed(100, 3u);
    check(ring.holds(102) && !ring.holds(103) && !ring.holds(104) && dw::mtp_commit_runs(ring, log, 103, 16u).empty(),
          "the kept rows are held, the rejected rows are not, and nothing more is owed");
}

// Setup's shape check, the tap rows a launch logs and the draft logits gather.
void check_mtp_session_host(const std::string& repo) {
    ss::Config  cfg;
    ss::Rank    r;
    ss::MtpRank m;
    std::string err;
    if (!mtp_cpu_plans(repo, cfg, r, m, err)) return check(false, "the DSpark plans for the host checks: " + err);
    check(ss::mtp_shape_ok(m, err), "the planned rings match the host drafter: " + err);
    ss::MtpRank wide;
    wide.views = m.views;
    wide.views.kv[1].list_width += 1u;
    check(!ss::mtp_shape_ok(wide, err) && err.find("41") != std::string::npos, "a list width off is refused: " + err);
    const std::vector<ss::BatchRow> rows = {{1u, 7, 3, true}, {0u, 5, 4, false}, {0u, 200, 5, true}};
    ss::Launch l;
    l.at     = {2u, 0u, 1u};
    l.bucket = 4u;
    const std::vector<ss::TapRow> fed = ss::launch_tap_rows(rows.data(), l);
    check(fed.size() == 2u && fed[0].row == 0u && fed[0].position == 200 && fed[1].row == 1u && fed[1].slot == 1u,
          "launch row j is rows[at[j]]; slot 0's position 5 is past the ring of its newest, 200, and is not read");
    std::vector<std::vector<float>> joined;
    const std::vector<std::vector<float>> shards = {std::vector<float>(10u, 1.0f), std::vector<float>(10u, 2.0f)};
    check(ss::gather_draft_rows(shards, 4u, joined, err) && joined.size() == 5u &&
              joined[4] == std::vector<float>{1.0f, 1.0f, 2.0f, 2.0f},
          "two ranks' shards of 5 rows join into rows of the whole vocab: " + err);
    check(!ss::gather_draft_rows({std::vector<float>(9u, 0.0f)}, 9u, joined, err) &&
              !ss::gather_draft_rows(shards, 5u, joined, err),
          "a shard off 5 rows and a vocab off are refused");
}

// The steps' inputs: a commit of 3 rows on the 4 row plan repeats its last row (position, slot and tap) in the padding
// row; the draft block feeds the anchor then the noise id at 5 consecutive positions of its slot.
void check_mtp_inputs(const std::string& repo) {
    ss::Config  cfg;
    ss::Rank    r;
    ss::MtpRank m;
    std::string err;
    if (!mtp_cpu_plans(repo, cfg, r, m, err)) return check(false, "the DSpark plans for the inputs: " + err);
    const size_t          width = mt::kDefaultMtpConcatHidden;
    std::vector<uint16_t> tap(3u * width);
    for (size_t i = 0; i < tap.size(); ++i) tap[i] = uint16_t(i / width + 1u);
    ss::Inputs   in;
    ss::MtpPlan* four = ss::commit_plan(m, 3u);
    const bool   ok   = four != nullptr && four->rows == 4u &&
                    ss::mtp_commit_inputs(*four, 4u, 2u, 50, 3u, tap.data(), in, err);
    check(ok && in["step.positions"] == ss::raw_bytes(std::vector<int32_t>{50, 51, 52, 52}) &&
              in["step.row_slots"] == ss::raw_bytes(std::vector<int32_t>{2, 2, 2, 2}) &&
              in["step.tap"].size() == 4u * width * 2u && in["step.tap"][3u * width * 2u] == 3u,
          "a 3 row commit on the 4 row plan repeats its last row: " + err);
    check(ss::commit_plan(m, ss::kMtpCommitRows.back() + 1u) == nullptr &&
              !ss::mtp_commit_inputs(*four, 4u, 2u, 50, 5u, tap.data(), in, err),
          "rows past largest commit plan have no commit plan and 5 rows do not fit the 4 row plan");
    const bool d = ss::mtp_draft_inputs(*m.draft, 4u, 1u, 90, 777, in, err);
    check(d && in["step.token_ids"] == ss::raw_bytes(std::vector<int32_t>{777, 128799, 128799, 128799, 128799}) &&
              in["step.positions"] == ss::raw_bytes(std::vector<int32_t>{90, 91, 92, 93, 94}) &&
              in["step.row_slots"] == ss::raw_bytes(std::vector<int32_t>{1, 1, 1, 1, 1}),
          "the draft block: the anchor then 4 noise ids at positions 90 to 94 of slot 1: " + err);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_dsv41_fast_path REPO_ROOT\n");
        return 2;
    }
    const std::string repo = argv[1];
    check_pitch_keys();
    check_pitch_descriptors();
    check_pitched_probe(repo);
    check_owned_experts();
    check_sparse_step(repo);
    check_dense_parity_flag(repo);
    check_buckets();
    check_reused_plan(repo);
    check_fallback_counter();
    check_dual_step_gate();
    check_driver_single_row(repo);
    check_kept_bindings(repo);
    check_kept_rebind(repo);
    check_block_skip(repo);
    check_stable_chains(repo);
    check_chain_cache_hit(repo);
    check_status_step(repo);
    check_row_buckets_plan(repo);
    check_down_rows(repo);
    check_sparse_rows(repo);
    check_long_context(repo);
    check_compact_window(repo);
    check_compact_views(repo);
    check_compact_refusals(repo);
    check_owner_upload(repo);
    check_compact_whole_step(repo);
    check_default_identical(repo);
    check_compact_chains(repo);
    check_slot_isolation(repo);
    check_one_slot_views(repo);
    check_async_chains(repo);
    check_async_epoch(repo);
    check_async_cap(repo);
    check_meta_slab(repo);
    check_batch_buckets();
    check_batch_split();
    check_prefill_chunk_env();
    check_prefill_chunk32(repo);
    check_prefill_pieces();
    check_widen_rings(repo);
    check_batch_tables(repo);
    check_batch_plan(repo);
    check_batch_rows(repo);
    check_drain_launches(repo);
    check_drain_launches8(repo);
    check_drain_rows();
    check_logit_runs();
    check_kernel_modes();
    check_max_bucket_env();
    check_bucket_cap();
    check_hybrid_plans(repo);
    check_share_kernels(repo);
    check_tile_budget(repo);
    check_tile_counts(repo);
    check_pipe_probe(repo);
    check_pipe_images();
    check_pipe_experts(repo);
    check_chain_cap(repo);
    check_chain_room(repo, false);
    check_chain_room(repo, true);
    check_chain_no_room(repo);
    check_chain_room_shared(repo);
    check_long2k_launches();
    check_prefill_dense_flag();
    check_chain_delta_flag(repo);
    check_prefill_dense_step(repo);
    check_evict_tiers(repo);
    check_roce_fp32_collective();
    check_roce_fp32_fail_closed();
    check_trace_rows();
    check_row_diff();
    check_batch_diff_trace(repo);
    check_mtp_tap_plan(repo);
    check_mtp_tap_refusals();
    check_mtp_tap_read(repo);
    check_mtp_collapse();
    check_mtp_weight_gate();
    check_mtp_ngram_rollback();
    check_mtp_verify_room();
    check_mtp_v1_parity();
    check_mtp_v2_parity();
    check_suffix_drafter_integration();
    check_goodput_k_integration();
    check_mtp_plans(repo);
    check_mtp_graph_shape(repo);
    check_mtp_real_toc(repo);
    check_mtp_fail_closed(repo);
    check_mtp_markov_real();
    check_mtp_host_ring();
    check_mtp_runs_and_walk();
    check_mtp_draft_cycle();
    check_mtp_session_host(repo);
    check_mtp_inputs(repo);
    std::printf("test_dsv41_fast_path: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
