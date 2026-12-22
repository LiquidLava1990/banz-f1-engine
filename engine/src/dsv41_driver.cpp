// SPDX-License-Identifier: Apache-2.0
// One rank's DeepSeek V4.1 1214 step on the general executor (dsv41_driver.hpp).
#include "banz/dsv41_driver.hpp"

#include "banz/bnzw_loader.hpp"
#include "banz/direct_scal.hpp"
#include "banz/dsv41_mtp_graph.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/record_passes.hpp"
#include "banz/weight_upload.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace banz::dsv41 {
namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

std::string record_key(const OpDispatchRecord& op) {
    return op.layer_idx >= 0 ? "L" + std::to_string(op.layer_idx) + "." + op.op_name : op.op_name;
}

std::string first_errors(const std::vector<std::string>& errors) {
    std::string out;
    for (size_t i = 0; i < errors.size() && i < 3u; ++i) out += (i > 0u ? "; " : "") + errors[i];
    return errors.size() > 3u ? out + " (+" + std::to_string(errors.size() - 3u) + " more)" : out;
}

// `p`, or a provider that adds nothing when the step reads no External view.
binders::TensorProvider or_none(binders::TensorProvider p) {
    if (p) return p;
    return [](const OpDispatchRecord&, const ge::LayerOpNode&, binders::OpBindInput&, binders::TensorTable&,
              std::string*) { return true; };
}

// The card's SRAM window when one is given, else the CPU dry run's.
std::pair<uint64_t, uint64_t> sram_window(const DriverOptions& o) {
    if (o.sram_base != 0u) return {o.sram_base, o.sram_bytes};
    return {ge::kSyntheticCpuSramBaseAddr, ge::kSramTotalBytes};
}

bool env_is(const char* name, const char* value) {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, value) == 0;
}

constexpr uint64_t kMiB          = 1ull << 20u;
constexpr uint64_t kTileFloor    = 8u * kMiB;   // the tile buffer of a small window, and the auto floor
constexpr uint64_t kTileCeiling  = 22u * kMiB;  // a window below Gaudi 2's: two of them, 2 MiB headroom
constexpr uint64_t kTileHeadroom = 2u * kMiB;
constexpr uint64_t kSmallSram    = 20u * kMiB;
constexpr uint64_t kTileMaxMiB   = 64u;
// Gaudi 2's whole 48 MiB window (ge::kSramTotalBytes, 48 MiB less the 2 KiB SCAL keeps): two 23 MiB buffers ran
// there live with 0 errors (Wave 7), leaving 1.94 MiB of the window, so it takes 23 MiB a buffer at 1 MiB headroom.
constexpr uint64_t kLargeSram         = ge::kSramTotalBytes;
constexpr uint64_t kLargeTileCeiling  = 23u * kMiB;
constexpr uint64_t kLargeTileHeadroom = 1u * kMiB;

// BANZ_DSV41_TILE_MIB as bytes into `out` (true, out 0, when unset); false with the reason when it is not a whole
// MiB count from 1 to kTileMaxMiB.
bool env_tile_bytes(uint64_t& out, std::string* err) {
    out             = 0u;
    const char* raw = std::getenv("BANZ_DSV41_TILE_MIB");
    if (raw == nullptr) return true;
    const bool               digits = raw[0] != '\0' && std::strspn(raw, "0123456789") == std::strlen(raw);
    const unsigned long long mib    = digits ? std::strtoull(raw, nullptr, 10) : 0u;
    if (mib == 0u || mib > kTileMaxMiB) {
        return fail(err, std::string("dsv41 driver: BANZ_DSV41_TILE_MIB=") + raw + " is not a whole MiB count from 1 to " +
                             std::to_string(kTileMaxMiB) + " (unset it for the auto tile buffer)");
    }
    out = mib * kMiB;
    return true;
}

// The auto tile buffer of a window (tile_buffer_bytes without the variable).
uint64_t auto_tile_bytes(uint64_t sram_bytes) noexcept {
    if (sram_bytes < kSmallSram) return kTileFloor;
    const bool     large    = sram_bytes >= kLargeSram;
    const uint64_t headroom = large ? kLargeTileHeadroom : kTileHeadroom;
    const uint64_t ceiling  = large ? kLargeTileCeiling : kTileCeiling;
    const uint64_t usable   = sram_bytes - ge::kSramReservedBottom;
    const uint64_t half     = usable > headroom ? (usable - headroom) / 2u : 0u;
    return std::max(kTileFloor, std::min(ceiling, half / kMiB * kMiB));
}

// One live step's sparse routed experts: each layer's picked local experts, read back right after its router. A
// layer not read back yet runs every tile. Records are looked up by dispatch index in the skip plan (no names hashed
// per record), and a skipped block is passed over whole.
struct SparseMoeStep {
    std::shared_ptr<const SkipPlan> skips;
    const act::ActivationPlan*      plan     = nullptr;
    uint64_t                        arena_va = 0u;
    HostCopy                        copy;
    uint32_t                        world = 1u, rank = 0u, n_local = 0u;
    std::vector<ExpertMask>         active;  // by layer
    std::vector<uint8_t>            read;    // by layer: 1 once its picks are read back
};

// The router's I32 picks of the layer of `op` (every row, every k) read off the card into its layer's mask.
bool read_picks(SparseMoeStep& s, const OpDispatchRecord& op, std::string* err) {
    const std::string         name = "L" + std::to_string(op.layer_idx) + ".topk_ids";
    const act::PlannedBuffer* b    = s.plan->find(name);
    if (b == nullptr || b->dtype != ge::kTpcDtInt32 || b->bytes == 0u || b->bytes % sizeof(int32_t) != 0u) {
        return fail(err, "sparse routed experts: the plan has no I32 buffer " + name);
    }
    std::vector<int32_t> ids(b->bytes / sizeof(int32_t));
    if (!s.copy(s.arena_va + b->offset, ids.data(), b->bytes, false, err)) return false;
    const auto layer = static_cast<size_t>(op.layer_idx);
    if (layer >= s.active.size()) return true;  // a layer without routed expert tiles has nothing to skip
    s.active[layer] = owned_experts(ids, s.world, s.rank, s.n_local);
    s.read[layer]   = 1u;
    return true;
}

// The skip entry of `op`: its plan position's, when that is a routed expert tile of the op's own layer and name.
const SkipEntry* skip_entry(const SparseMoeStep& s, const OpDispatchRecord& op) {
    if (op.dispatch_idx >= s.skips->at.size()) return nullptr;
    const SkipEntry& e = s.skips->at[op.dispatch_idx];
    if (e.layer < 0 || e.layer != op.layer_idx) return nullptr;
    return &e;
}

bool skips_op(const SparseMoeStep& s, const OpDispatchRecord& op) {
    const SkipEntry* e = skip_entry(s, op);
    if (e == nullptr || s.read[static_cast<size_t>(e->layer)] == 0u) return false;
    return !covers_active(ExpertSpan{e->layer, e->first, e->last}, s.active[static_cast<size_t>(e->layer)]);
}

StepOpHooks sparse_hooks(std::shared_ptr<SparseMoeStep> s) {
    StepOpHooks h;
    h.sync_after = [](const OpDispatchRecord& op) { return op.layer_idx >= 0 && op.op_name == kRouterOp; };
    h.after      = [s](const OpDispatchRecord& op, std::string* err) { return read_picks(*s, op, err); };
    h.skip       = [s](const OpDispatchRecord& op) { return skips_op(*s, op); };
    h.block      = [s](const OpDispatchRecord& op) {
        const SkipEntry* e = skip_entry(*s, op);
        return e != nullptr ? e->rest : 0u;
    };
    return h;
}

bool is_expert_tile(const OpDispatchRecord& op) {
    return op.layer_idx >= 0 && op.op_name.rfind("dsv4_moe_", 0) == 0u;
}

// The skip entry of one record: its span in `index` when it is a routed expert tile.
SkipEntry entry_of(const OpDispatchRecord& op, const MoeTileIndex& index) {
    if (!is_expert_tile(op)) return SkipEntry{};
    const auto it = index.find(record_key(op));
    if (it == index.end()) return SkipEntry{};
    return SkipEntry{op.layer_idx, it->second.first, it->second.last, 1u, std::hash<std::string>{}(op.op_name)};
}

bool same_span(const SkipEntry& a, const SkipEntry& b) {
    return a.layer >= 0 && a.layer == b.layer && a.first == b.first && a.last == b.last;
}

constexpr const char* kKernelModeEnv = "BANZ_DSV41_KERNEL_MODE";

// The lock every graph compile holds while layer_graph.cpp reads BANZ_DSV41_KERNEL_MODE (KernelMode).
std::mutex& kernel_mode_lock() {
    static std::mutex mu;
    return mu;
}

// BANZ_DSV41_KERNEL_MODE as `mode` names it while it lives, restored after (unset again when it was unset); Env
// leaves it as it is.
class KernelModeEnv {
public:
    explicit KernelModeEnv(KernelMode mode) : mode_(mode) {
        if (mode_ == KernelMode::Env) return;
        const char* was = std::getenv(kKernelModeEnv);
        had_            = was != nullptr;
        saved_          = had_ ? was : "";
        ::setenv(kKernelModeEnv, mode_ == KernelMode::Rgemv ? "rgemv" : "unpack_sram", 1);
    }
    ~KernelModeEnv() {
        if (mode_ == KernelMode::Env) return;
        if (had_) {
            ::setenv(kKernelModeEnv, saved_.c_str(), 1);
        } else {
            ::unsetenv(kKernelModeEnv);
        }
    }
    KernelModeEnv(const KernelModeEnv&)            = delete;
    KernelModeEnv& operator=(const KernelModeEnv&) = delete;

private:
    KernelMode  mode_ = KernelMode::Env;
    bool        had_  = false;
    std::string saved_;
};

ge::DsparkGraph dspark_of(GraphKind kind) noexcept {
    if (kind == GraphKind::MtpCommit) return ge::DsparkGraph::MtpCommit;
    return kind == GraphKind::MtpDraft ? ge::DsparkGraph::MtpDraft : ge::DsparkGraph::Backbone;
}

ge::CompileOptions compile_options(const DriverOptions& opts) {
    ge::CompileOptions o{};
    o.mode                  = opts.mode;
    o.world_size            = opts.world;
    o.rank                  = opts.rank;
    o.context_len           = opts.context_len;
    o.layer_ids             = opts.layers;
    o.dsv41_indexer_on_card = opts.indexer_on_card;
    o.dspark_graph          = dspark_of(opts.graph);
    std::tie(o.sram_base_addr, o.sram_size_bytes) = sram_window(opts);
    return o;
}

constexpr const char* kMainProjOp = "mtp_main_proj";

// The commit graph's main_proj as one expanded GEMM on its first stage layer: B [hidden, taps x hidden] stored whole
// in mtp.0.main_proj (FP8 E4M3 with block 32 E8M0 scales).
GemmSource main_proj_source(const ge::LayerGraph& graph) {
    const int64_t h = graph.spec().hidden_size, k = h * int64_t(mtp::kDefaultMtpTapCount);
    GemmSource    s;
    s.key    = "L" + std::to_string(mtp_backbone_layers(graph)) + "." + kMainProjOp;
    s.expand = Expand::Fp8Block32;
    s.n      = h;
    s.k      = k;
    s.pieces = {BPiece{"mtp.0.main_proj.weight", "mtp.0.main_proj.scale", 0, 0, h, k}};
    return s;
}

// main_proj tiled within `budget`, its last tile in slot 1: it runs first, so the kv_a after it starts in slot 0 as
// tile_gemms planned (the two tile buffers keep alternating through the step).
bool main_proj_tiles(const ge::LayerGraph& graph, const TileBudget& budget, TiledGemm& out, std::string* err) {
    out.source = main_proj_source(graph);
    out.op     = kMainProjOp;
    out.layer  = static_cast<int32_t>(mtp_backbone_layers(graph));
    out.batch  = 1u;
    std::string why;
    bool        ok = plan_tiles(out.source, budget, 0u, out.plan, &why);
    if (ok && !out.plan.tiles.empty() && out.plan.tiles.back().slot == 0u) {
        ok = plan_tiles(out.source, budget, 1u, out.plan, &why);
    }
    return ok || fail(err, "dsv41 driver: DSpark main_proj tiles: " + why);
}

// The FP8 weight and scale slots of every piece of `g` (as dsv41_weights lays an FP8 source out).
void add_fp8_source_slots(const GemmSource& g, std::vector<WeightSlot>& out) {
    constexpr int64_t kScaleBlock = 32;
    for (const BPiece& p : g.pieces) {
        out.push_back(WeightSlot{p.weight, p.weight, ge::BnzwDType::F8_E4M3, {p.rows, p.cols}, SlotUse::Source});
        out.push_back(WeightSlot{p.scale, p.scale, ge::BnzwDType::F8_E8M0, {p.rows / kScaleBlock, p.cols / kScaleBlock},
                                 SlotUse::Source});
    }
}

// The DSpark graph's own slots past weight_slots: the commit graph's main_proj pieces and main_norm, the draft graph's
// last stage norm.
void add_mtp_head_slots(const ge::LayerGraph& graph, std::vector<WeightSlot>& out) {
    const int64_t     h    = graph.spec().hidden_size;
    const std::string last = "mtp." + std::to_string(mtp::kDefaultMtpStages - 1u) + ".";
    if (graph.options().dspark_graph == ge::DsparkGraph::MtpDraft) {
        out.push_back(
            WeightSlot{"mtp_final_norm|weight", last + "norm.weight", ge::BnzwDType::BF16, {h}, SlotUse::Param});
    }
    if (graph.options().dspark_graph != ge::DsparkGraph::MtpCommit) return;
    add_fp8_source_slots(main_proj_source(graph), out);
    const std::string norm = "L" + std::to_string(mtp_backbone_layers(graph)) + ".mtp_main_norm|weight";
    out.push_back(WeightSlot{norm, "mtp.0.main_norm.weight", ge::BnzwDType::BF16, {h}, SlotUse::Param});
}

} // namespace

bool compile_graph(const DriverOptions& opts, ge::LayerGraph& out, std::string* err) {
    ge::ModelGraphSpec spec{};
    std::string        why;
    if (!ge::ModelGraphSpec::load_file(opts.spec_path, spec, &why)) {
        return fail(err, "dsv41 driver: spec " + opts.spec_path + " does not load: " + why);
    }
    // A TP-sharded MoE pack holds every layer expert on every rank, a 1 / world slice wide. Its MTP block stays EP.
    if (opts.tp_sharded_moe && opts.graph == GraphKind::Backbone) spec.sharding.ep_mode = kTpShardedExperts;
    ge::CompileVerificationReport rep{};
    bool                          ok = false;
    {
        const std::lock_guard<std::mutex> lock(kernel_mode_lock());
        const KernelModeEnv               mode(opts.kernel_mode);
        ok = ge::LayerGraph::compile(spec, compile_options(opts), out, &rep) && rep.ok;
    }
    if (!ok) {
        return fail(err, "dsv41 driver: the 1214 does not compile at TP" + std::to_string(opts.world) + " rank " +
                             std::to_string(opts.rank) + " (" + std::to_string(rep.missing_kernels.size()) +
                             " missing kernels): " + first_errors(rep.errors));
    }
    return true;
}

SkipPlan skip_plan(const StepExecTrace& trace, const MoeTileIndex& index) {
    SkipPlan p;
    p.at.reserve(trace.ops.size());
    for (const OpDispatchRecord& op : trace.ops) {
        p.at.push_back(entry_of(op, index));
        if (p.at.back().layer >= 0) p.layers = std::max(p.layers, static_cast<uint32_t>(p.at.back().layer) + 1u);
    }
    for (size_t i = p.at.size(); i-- > 0u;) {
        if (p.at[i].layer < 0) continue;
        const bool joined = i + 1u < p.at.size() && same_span(p.at[i], p.at[i + 1u]);
        p.at[i].rest      = joined ? p.at[i + 1u].rest + 1u : 1u;
        p.blocks += joined ? 0u : 1u;
    }
    return p;
}

FastPath fast_path_from_env(HostCopy copy) {
    FastPath fp;
    fp.sparse_moe = !env_is("BANZ_DSV41_DENSE_MOE", "1");
    fp.prepared   = !env_is("BANZ_DSV41_PREPARED", "0");
    fp.chained    = !env_is("BANZ_DSV41_CHAIN", "0");
    fp.copy       = std::move(copy);
    fp.trace_batch_diff = env_is("BANZ_DSV41_TRACE_BATCH_DIFF", "1");
    fp.prefill_dense_moe = env_is("BANZ_DSV41_PREFILL_DENSE_MOE", "1");
    if (const char* mr = std::getenv("BANZ_DSV41_PREFILL_DENSE_MIN_ROWS")) {
        char* end = nullptr;
        const unsigned long v = std::strtoul(mr, &end, 10);
        if (end != mr && *end == '\0' && v >= 1ul && v <= 4096ul) {
            fp.prefill_dense_min_rows = static_cast<uint32_t>(v);
        }
    }
    const bool compact_mode = env_is(kKernelModeEnv, "rgemv") || env_is(kKernelModeEnv, "hybrid");
    if (env_is("BANZ_DSV41_K3_MOE", "1") && !compact_mode) {
        note_fallback("k3_moe", "BANZ_DSV41_K3_MOE=1: K3 runs under BANZ_DSV41_KERNEL_MODE=rgemv or hybrid; the sparse "
                                "host skip runs");
    }
    return fp;
}

bool prefill_dense(const FastPath& fp, uint32_t rows, bool compact) noexcept {
    const uint32_t min_rows = fp.prefill_dense_min_rows > 0u ? fp.prefill_dense_min_rows : kPrefillDenseRows;
    return fp.prefill_dense_moe && !compact && rows >= min_rows;
}

bool tile_buffer_bytes(uint64_t sram_bytes, uint64_t& out, std::string* err) {
    if (!env_tile_bytes(out, err)) return false;
    if (out == 0u) out = auto_tile_bytes(sram_bytes);
    return true;
}

ExpertMask owned_experts(const std::vector<int32_t>& ids, uint32_t world, uint32_t rank, uint32_t n_local) {
    ExpertMask mask;
    const int64_t w = std::max(1u, world);
    for (const int32_t e : ids) {
        if (e < 0 || e % w != rank) continue;
        const int64_t l = e / w;
        if (l < n_local && l < static_cast<int64_t>(kMaxLocalExperts)) mask.set(static_cast<size_t>(l));
    }
    return mask;
}

// ---- The batch diff trace (BANZ_DSV41_TRACE_BATCH_DIFF=1, TraceRows) ----

struct BatchDiffTrace {
    uint32_t    rows       = 0u;  // the plan's launch rows
    std::string last_equal = "the step's start";
    uint64_t    compared   = 0u;  // row pairs compared, every step
};

namespace {

// Bytes a value of `dt`; 0 for a type the trace leaves alone.
size_t value_bytes(ge::TpcTensorDataType dt) noexcept {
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

const char* dtype_name(ge::TpcTensorDataType dt) noexcept {
    switch (dt) {
    case ge::kTpcDtBf16: return "bf16";
    case ge::kTpcDtFp32: return "f32";
    case ge::kTpcDtInt32: return "i32";
    case ge::kTpcDtFp16: return "f16 bits";
    default: return "int";
    }
}

template <typename T>
T load(const uint8_t* p) noexcept {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

// One value of `dt` at `p`: BF16 and F32 as floats, every other type as its integer (F16 as its bits).
double value_at(const uint8_t* p, ge::TpcTensorDataType dt) noexcept {
    switch (dt) {
    case ge::kTpcDtBf16: return static_cast<double>(std::bit_cast<float>(uint32_t(load<uint16_t>(p)) << 16u));
    case ge::kTpcDtFp32: return static_cast<double>(load<float>(p));
    case ge::kTpcDtInt8: return static_cast<double>(load<int8_t>(p));
    case ge::kTpcDtInt16: return static_cast<double>(load<int16_t>(p));
    case ge::kTpcDtInt32: return static_cast<double>(load<int32_t>(p));
    case ge::kTpcDtUint8: return static_cast<double>(p[0]);
    case ge::kTpcDtUint32: return static_cast<double>(load<uint32_t>(p));
    default: return static_cast<double>(load<uint16_t>(p));
    }
}

double abs_diff(double a, double b) noexcept {
    if (std::isnan(a) != std::isnan(b)) return std::numeric_limits<double>::infinity();
    return std::isnan(a) ? 0.0 : std::fabs(a - b);
}

std::atomic<bool>& batch_diff_done() noexcept {
    static std::atomic<bool> done{false};
    return done;
}

std::mutex& batch_diff_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

std::string& batch_diff_line() {
    static std::string line;
    return line;
}

// One step's trace: the plan and arena it reads, the copy it reads through and the rows it compares.
struct BatchDiffStep {
    std::shared_ptr<BatchDiffTrace> trace;
    const act::ActivationPlan*      plan     = nullptr;
    uint64_t                        arena_va = 0u;
    HostCopy                        copy;
    TraceRows                       pair;
    size_t                          records  = 0u;  // the plan's record count: the last one also compares step.logits
};

// The records the trace compares after: every record that is not a tile record ("<op>/x.." or "<op>/t..": a tile
// writes part of its GEMM's C), and the plan's last record.
bool traced(const BatchDiffStep& s, const OpDispatchRecord& op) {
    if (batch_diff_done().load(std::memory_order_relaxed)) return false;
    return op.op_name.find('/') == std::string::npos || op.dispatch_idx + 1u == s.records;
}

void report(BatchDiffStep& s, const OpDispatchRecord& op, const act::PlannedBuffer& b, const RowDiff& d) {
    const std::string kernel = op.tpc_kernel_name.empty() ? step_op_kind_name(op.op_kind) : op.tpc_kernel_name;
    char              tail[256];
    std::snprintf(tail, sizeof(tail), "%zu of %zu values differ, max_abs_diff %.9g at value %zu", d.differ, d.values,
                  d.max_abs, d.first);
    const std::string line = "[TRACE_BATCH_DIFF] rank 0, " + std::to_string(s.trace->rows) + " launch rows: rows " +
                             std::to_string(s.pair.lo) + " and " + std::to_string(s.pair.hi) + " (token " +
                             std::to_string(s.pair.token) + ", position " + std::to_string(s.pair.position) +
                             ") first differ after record " + std::to_string(op.dispatch_idx) + " " + record_key(op) +
                             " (layer " + std::to_string(op.layer_idx) + ", " + kernel + "), buffer " + b.name + " (" +
                             dtype_name(b.dtype) + ", " + std::to_string(b.row_elems) + " values a row): " + tail +
                             "; last equal check after " + s.trace->last_equal + "; " +
                             std::to_string(s.trace->compared) + " row pairs compared";
    const std::lock_guard<std::mutex> lock(batch_diff_mutex());
    if (batch_diff_done().exchange(true)) return;
    batch_diff_line() = line;
    std::fprintf(stderr, "%s\n", line.c_str());
    std::fflush(stderr);
}

// The trace stops for good when the card cannot be read; the step itself goes on as it would without it.
void give_up(const std::string& why) {
    if (batch_diff_done().exchange(true)) return;
    std::fprintf(stderr, "[TRACE_BATCH_DIFF] stopped: %s\n", why.c_str());
}

// Rows lo and hi of buffer `b` after record `op`, reported when they differ. Only a buffer of exactly the plan's rows
// of row_elems values is compared (a row fastest or expert major layout is left alone, as is one whose row count
// equals its row width, where the layout is ambiguous). False once a difference is reported or the trace gave up.
bool compare_buffer(BatchDiffStep& s, const OpDispatchRecord& op, const act::PlannedBuffer& b) {
    const uint64_t rows = s.trace->rows;
    const uint64_t row  = uint64_t(b.row_elems) * value_bytes(b.dtype);
    if (row == 0u || b.row_elems == rows || row * rows != b.bytes) return true;
    std::vector<uint8_t> lo(row), hi(row);
    std::string          why;
    const uint64_t       at = s.arena_va + b.offset;
    if (!s.copy(at + s.pair.lo * row, lo.data(), row, false, &why) ||
        !s.copy(at + s.pair.hi * row, hi.data(), row, false, &why)) {
        give_up("reading " + b.name + " after " + record_key(op) + ": " + why);
        return false;
    }
    s.trace->compared += 1u;
    const RowDiff d = row_diff(lo.data(), hi.data(), row, b.dtype);
    if (d.differ == 0u) return true;
    report(s, op, b, d);
    return false;
}

// Every buffer record `op` writes (Out or InOut), and step.logits after the plan's last record.
void check_after(BatchDiffStep& s, const OpDispatchRecord& op) {
    if (op.dispatch_idx >= s.plan->records.size()) return;
    for (const act::ParamBinding& p : s.plan->records[op.dispatch_idx].params) {
        const bool writes = p.role == act::Role::Out || p.role == act::Role::InOut;
        if (writes && p.buffer < s.plan->buffers.size() && !compare_buffer(s, op, s.plan->buffers[p.buffer])) return;
    }
    const act::PlannedBuffer* logits = op.dispatch_idx + 1u == s.records ? s.plan->find("step.logits") : nullptr;
    if (logits != nullptr && !compare_buffer(s, op, *logits)) return;
    s.trace->last_equal = "record " + std::to_string(op.dispatch_idx) + " " + record_key(op);
}

// `h` with the trace's syncs and read backs added: the inner hooks keep their own syncs and read backs.
void add_trace_hooks(StepOpHooks& h, std::shared_ptr<BatchDiffStep> s) {
    auto inner_sync  = h.sync_after;
    auto inner_after = h.after;
    h.sync_after     = [inner_sync, s](const OpDispatchRecord& op) {
        return (inner_sync && inner_sync(op)) || traced(*s, op);
    };
    h.after = [inner_sync, inner_after, s](const OpDispatchRecord& op, std::string* err) {
        if (inner_sync && inner_sync(op) && inner_after && !inner_after(op, err)) return false;
        if (traced(*s, op)) check_after(*s, op);
        return true;
    };
}

// The trace of a driver of `o` with ping-pong tiles `overlap`, when it may arm: rank 0, 4 or more launch rows, tiles
// serial and a host copy to read the rows; a refusal says why once on stderr.
std::shared_ptr<BatchDiffTrace> arm_batch_diff(const DriverOptions& o, bool overlap, const HostCopy& copy) {
    if (o.rank != 0u || o.rows < 4u) return nullptr;
    const std::string plan = "rank 0, " + std::to_string(o.rows) + " row plan";
    if (overlap || !copy) {
        std::fprintf(stderr, "[TRACE_BATCH_DIFF] %s: not armed (%s)\n", plan.c_str(),
                     overlap ? "BANZ_TILE_OVERLAP=1 pipelines the tiles; set it to 0" : "no host copy");
        return nullptr;
    }
    std::fprintf(stderr, "[TRACE_BATCH_DIFF] armed: %s, two like rows compared after every record but tile records\n",
                 plan.c_str());
    auto t  = std::make_shared<BatchDiffTrace>();
    t->rows = o.rows;
    return t;
}

} // namespace

RowDiff row_diff(const uint8_t* a, const uint8_t* b, size_t bytes, ge::TpcTensorDataType dtype) {
    RowDiff      d;
    const size_t vb = value_bytes(dtype);
    if (vb == 0u || a == nullptr || b == nullptr) return d;
    d.values = bytes / vb;
    for (size_t i = 0; i < d.values; ++i) {
        if (std::memcmp(a + i * vb, b + i * vb, vb) == 0) continue;
        d.first   = d.differ == 0u ? i : d.first;
        d.differ += 1u;
        d.max_abs = std::max(d.max_abs, abs_diff(value_at(a + i * vb, dtype), value_at(b + i * vb, dtype)));
    }
    return d;
}

std::string batch_diff_report() {
    const std::lock_guard<std::mutex> lock(batch_diff_mutex());
    return batch_diff_line();
}

bool RankDriver::compile_graph(std::string* err) {
    return dsv41::compile_graph(opts_, graph_, err);
}

// Plain BF16 GEMMs (the tile pass refuses an RMW add or split K record), the two SRAM tile buffers first in the
// arena, and the record pass: tiles, the dense test KV in place of the INT4 round trip, then the window.
bool RankDriver::make_executor(std::string* err) {
    const auto [base, bytes] = sram_window(opts_);
    sram_                    = std::make_unique<ge::SramArena>(base, bytes);
    for (uint64_t& slot : slots_) {
        const std::optional<uint64_t> va = sram_->alloc(opts_.budget.buffer_bytes);
        if (!va.has_value()) {
            return fail(err, "dsv41 driver: the SRAM window of " + std::to_string(bytes) +
                                 " B has no room for two tile buffers of " + std::to_string(opts_.budget.buffer_bytes) +
                                 " B (lower BANZ_DSV41_TILE_MIB or the DriverOptions budget)");
        }
        slot = *va;
    }
    StepExecConfig cfg{};
    if (cfg.enable_sram_ping_pong) {  // its EDMA banks start at the arena bottom too: they would share the tiles' SRAM
        return fail(err, "dsv41 driver: the executor's SRAM ping-pong banks would overlap the tile buffers; the 1214 "
                         "step runs with enable_sram_ping_pong off");
    }
    cfg.world_size              = opts_.world;
    cfg.rank                    = opts_.rank;
    cfg.enable_mme_rmw_residual = false;
    cfg.enable_split_k_mme      = false;
    cfg.enable_dual_step_ab     = false; // dsv41 node-order activation_plan expects unsplit L<n>.q
    cfg.enable_mme_fp8_out      = false;
    cfg.use_prepared_launches   = opts_.prepared_launches;
    exec_ = std::make_unique<StepExecutor>(graph_, mme_, reg_, *sram_, cfg);
    uint32_t dense_min_rows = kPrefillDenseRows;
    if (const char* mr = std::getenv("BANZ_DSV41_PREFILL_DENSE_MIN_ROWS")) {
        char* end = nullptr;
        const unsigned long v = std::strtoul(mr, &end, 10);
        if (end != mr && *end == '\0' && v >= 1ul && v <= 4096ul) dense_min_rows = static_cast<uint32_t>(v);
    }
    const bool mtp_dense = opts_.graph != GraphKind::Backbone && !compact_ && opts_.rows >= 20u &&
                           env_is("BANZ_DSV41_MTP_DENSE", "1");
    const bool merge_routed = env_is("BANZ_DSV41_MERGE_ROUTED_RUNS", "1") &&
                              ((env_is("BANZ_DSV41_PREFILL_DENSE_MOE", "1") && !compact_ && opts_.rows >= dense_min_rows) ||
                               mtp_dense);
    const TilePipeOptions    pipe{opts_.tile_overlap == 1, local_experts(), merge_routed};
    std::vector<std::string> dropped = {kInt4KvRecords};
    // The DSpark commit graph embeds nothing: the embedding records the executor adds to every step go.
    if (opts_.graph == GraphKind::MtpCommit) dropped.push_back("embedding_lookup");
    exec_->set_record_pass(passes::compose({tile_pass(gemms_, pipe), passes::drop_named(dropped), opts_.window}));
    return true;
}

// An auto budget (buffer_bytes 0) takes tile_buffer_bytes of the window; tile_overlap -1 is off unless
// BANZ_TILE_OVERLAP=1 turns the ping-pong tiles on. Off is the default again since the Wave 9 live bisect: serial
// tiles (overlap 0) ran byte for byte identical with chains off and on at B=1, 4 and 8, while overlap on with async
// chains flipped B1_run1 and B8 slot 0 to [51119, ...] between runs of one boot.
bool RankDriver::resolve_tiles(std::string* err) {
    if (opts_.budget.buffer_bytes == 0u &&
        !tile_buffer_bytes(sram_window(opts_).second, opts_.budget.buffer_bytes, err)) {
        return false;
    }
    if (opts_.tile_overlap < 0) opts_.tile_overlap = env_is("BANZ_TILE_OVERLAP", "1") ? 1 : 0;
    return true;
}

bool RankDriver::compile(const DriverOptions& opts, std::string* err) {
    if (exec_ != nullptr) return fail(err, "dsv41 driver: compile runs once per driver");
    // Rows stay as asked: a padded row would need the caller's safe inputs (its KV slot), so the caller pads. The
    // executor keys reused plans, prepared launches and chains by padded_row_bucket of these rows.
    opts_        = opts;
    active_rows_ = opts.rows;
    std::string why;
    if (!compile_graph(err) || !resolve_tiles(err)) return false;
    compact_ = uses_rgemv(graph_);
    if (!tile_gemms(graph_, opts_.budget, gemms_, &why)) return fail(err, "dsv41 driver: tiles: " + why);
    if (opts_.graph != GraphKind::Backbone && !mtp_gemms(err)) return false;
    const bool strip_backbone_dense = opts_.graph == GraphKind::Backbone &&
        (env_is("BANZ_DSV41_CACHE_DENSE_BF16", "1") || env_is("BANZ_DSV41_DENSE_FP8", "1"));
    const bool strip_mtp_dense = opts_.graph != GraphKind::Backbone &&
        env_is("BANZ_DSV41_DENSE_FP8", "1") && !env_is("BANZ_DSV41_DENSE_FP8_MTP", "0");
    if (strip_backbone_dense || strip_mtp_dense) {
        gemms_.erase(std::remove_if(gemms_.begin(), gemms_.end(), [](const TiledGemm& g) {
            if (g.plan.expand != Expand::Fp8Block32 || g.batch != 1u) return false;
            return g.op == "dsv4_shared_up" || g.op == "dsv4_shared_down" || g.op == "mla_qkv_a_proj" ||
                   g.op == "mla_q_b_proj" || g.op == "attn_o_b_proj" || g.op == "engram_wkv" ||
                   g.op == "idx_wq_b" || g.op == kMainProjOp;
        }), gemms_.end());
    }
    for (TiledGemm& g : gemms_) g.rows = std::max(1u, opts_.rows);  // a batched GEMM's tiles run one MME a row
    return make_executor(err);
}

// A DSpark graph's stored pieces under their pack names (mtp_tensor_name), and on the commit graph main_proj's tiles
// first (main_proj_tiles: its node opens the first stage layer).
bool RankDriver::mtp_gemms(std::string* err) {
    const uint32_t base = mtp_backbone_layers(graph_);
    for (TiledGemm& g : gemms_) {
        for (BPiece& p : g.source.pieces) {
            p.weight = mtp_tensor_name(p.weight, base);
            p.scale  = mtp_tensor_name(p.scale, base);
        }
    }
    if (opts_.graph != GraphKind::MtpCommit) return true;
    TiledGemm main;
    if (!main_proj_tiles(graph_, opts_.budget, main, err)) return false;
    gemms_.insert(gemms_.begin(), std::move(main));
    return true;
}

bool RankDriver::share_kernels(const RankDriver& from, std::string* err) {
    if (exec_ == nullptr || from.exec_ == nullptr) return fail(err, "dsv41 driver: kernels shared before compile");
    if (&from != this) reg_ = from.reg_;  // the executor keeps its reference to reg_; only the slots change
    if (opts_.graph == GraphKind::MtpDraft || opts_.graph == GraphKind::MtpCommit) {
        if (const ge::TpcKernelSlot* bf16 = reg_.find(ge::kAttnDecodeSinkBf16MtpKernel);
            bf16 != nullptr && bf16->loaded && bf16->hbm_va != 0ull) {
            ge::TpcKernelImage img = bf16->image;
            img.name               = ge::kAttnDecodeSinkKernel;
            if (!reg_.register_image(img, bf16->hbm_va, err, nullptr)) return false;
        }
    }
    return true;
}

namespace {

// A dense tile expand of the routed down projection ("dsv4_moe_down/x<tile>.<load>").
bool is_dense_down_expand(const OpDispatchRecord& rec) {
    return rec.op_kind == StepOpKind::TPC && rec.op_name.rfind(std::string(kMoeDownOp) + "/x", 0) == 0u;
}

} // namespace

std::string dense_tail_blocker(const ge::LayerGraph& graph) {
    const MoeRankShard shard = moe_rank_shard(graph);
    if (!shard.tp_sharded_moe || !shard.k_tail64()) return {};
    return "dsv41 driver: this pack's routed w2 is " + std::to_string(shard.moe_local_inter) +
           " wide on a rank (a TP-sharded MoE pack) and banz_mxfp4_weight_unpack_sram unpacks whole 256 wide tiles "
           "only, so the dense routed down GEMM would drop its 64 wide tail: these experts run through CompactMoE "
           "FP8 (BANZ_DSV41_COMPACT_MOE_MME=1 with BANZ_DSV41_FP8_MME=1) or Direct Decode, never the dense tiles";
}

StepRequest RankDriver::request() const {
    StepRequest req{};
    req.decode_rows        = opts_.rows;
    req.active_context_len = opts_.context_len;
    apply_dual_step_gate(req, active_rows_);
    return req;
}

uint32_t RankDriver::local_experts() const noexcept {
    if (const MoeRankShard shard = moe_rank_shard(graph_); shard.tp_sharded_moe) {
        return static_cast<uint32_t>(shard.moe_local_experts);
    }
    const uint32_t world = std::max(1u, opts_.world);
    return (graph_.spec().ffn.moe.n_routed_experts + world - 1u) / world;
}

bool RankDriver::enable_fast_path(FastPath fp, std::string* err) {
    if (exec_ == nullptr) return fail(err, "dsv41 driver: fast path before compile");
    // Compact experts skip idle experts on the card; under prefill_dense_moe a prefill chunk plan runs them dense.
    const bool mtp_dense   = opts_.graph != GraphKind::Backbone && !compact_ && opts_.rows >= 20u &&
                             env_is("BANZ_DSV41_MTP_DENSE", "1");
    const bool dense_chunk = prefill_dense(fp, opts_.rows, compact_) || mtp_dense;
    const bool host_sparse = fp.sparse_moe && !compact_ && !dense_chunk;
    if (dense_chunk && fp.sparse_moe && opts_.rank == 0u) {
        std::fprintf(stderr,
                     "[INFO] dsv41 driver: the %u row plan runs every local expert's tiles, no router read back "
                     "(BANZ_DSV41_PREFILL_DENSE_MOE=1)\n",
                     opts_.rows);
    }
    if (host_sparse && !fp.copy) {
        return fail(err, "dsv41 driver: sparse routed experts need a host copy to read the router picks back");
    }
    std::shared_ptr<MoeTileIndex> index;
    if (host_sparse) {
        index = std::make_shared<MoeTileIndex>();
        std::string why;
        if (local_experts() > kMaxLocalExperts) {
            return fail(err, "dsv41 driver: " + std::to_string(local_experts()) + " local experts, the sparse expert mask and "
                             "banz_dsv4_moe_slots_f32 hold " + std::to_string(kMaxLocalExperts));
        }
        if (!moe_tile_index(gemms_, local_experts(), *index, &why)) return fail(err, "dsv41 driver: " + why);
    }
    exec_->set_prepared_launches(fp.prepared);
    exec_->set_reuse_step_plan(fp.prepared);
    exec_->set_chained_launches(fp.prepared && fp.chained);
    moe_index_ = std::move(index);
    skips_     = moe_index_ != nullptr ? std::make_shared<const SkipPlan>(skip_plan(trace_, *moe_index_)) : nullptr;
    batch_diff_ = fp.trace_batch_diff ? arm_batch_diff(opts_, tile_overlap(), fp.copy) : nullptr;
    fast_      = std::move(fp);
    fast_on_   = true;
    kept_.reset();
    return true;
}

bool RankDriver::plan(const WeightAddrs& addrs, binders::TensorProvider external, std::string* err) {
    if (exec_ == nullptr) return fail(err, "dsv41 driver: plan before compile");
    addrs_    = addrs;
    external_ = or_none(std::move(external));
    trace_    = exec_->compile_step_plan(request());
    if (!trace_.ok) return fail(err, "dsv41 driver: step plan: " + first_errors(trace_.errors));
    std::string            why;
    const bool             is_mtp = opts_.graph != GraphKind::Backbone;
    const bool             commit = opts_.graph == GraphKind::MtpCommit;
    const act::RouteTable& base   = commit ? act::dsv41_mtp_commit_routes() : act::dsv41_routes();
    routes_                       = act::RouteTable{};
    if (!tile_routes(base, gemms_, routes_, &why, is_mtp)) return fail(err, "dsv41 driver: routes: " + why);
    for (const std::string& name : opts_.step_inputs) {
        routes_.step_inputs.push_back(act::ParamRoute{"x", name, act::Role::StepIn});
    }
    act::PlanInput in;
    in.graph            = &graph_;
    in.trace            = &trace_;
    in.routes           = &routes_;
    in.external         = binder_views();
    in.seqs             = opts_.rows;
    in.hidden           = graph_.spec().hidden_size;
    in.require_complete = true;
    plan_               = act::ActivationPlan{};
    plan_gen_ += 1u;
    kept_.reset();
    if (!act::build_activation_plan(in, plan_, &why)) return fail(err, "dsv41 driver: activation plan: " + why);
    if (!pin_tap(&why)) return fail(err, "dsv41 driver: DSpark hidden tap: " + why);
    if (moe_index_ != nullptr) skips_ = std::make_shared<const SkipPlan>(skip_plan(trace_, *moe_index_));
    return true;
}

bool RankDriver::pin_tap(std::string* err) {
    tap_.clear();
    if (opts_.hidden_tap.empty()) return true;
    std::vector<std::string> names;
    if (!hidden_tap_buffers(trace_.executed_layer_ids, opts_.hidden_tap, names, err)) return false;
    if (!pin_buffers(plan_, names, err)) return false;
    tap_ = std::move(names);
    return true;
}

bool RankDriver::cache_mme(std::string* err) {
    const bool skip_dense_moe = !dense_tail_blocker(graph_).empty();
    for (const OpDispatchRecord& op : trace_.ops) {
        if (op.op_kind != StepOpKind::MME || mme_.lookup_or_synthesize(op.mme_shape, true).has_value()) continue;
        // TP-sharded MoE packs with a 64-wide tail never execute dense BF16 routed tiles
        // (`dense_tail_blocker`), and 384-expert wide c_row_pitch overflows 32-bit MME C coords at 2048 rows.
        if (skip_dense_moe &&
            (op.op_name.rfind(std::string(kMoeDownOp) + "/", 0) == 0u ||
             op.op_name.rfind(std::string(kMoeUpOp) + "/", 0) == 0u)) {
            continue;
        }
        return fail(err, "dsv41 driver: no MME template for " + record_key(op) + " (" + op.mme_shape_name + ")");
    }
    return true;
}

binders::TensorProvider RankDriver::binder_views() const {
    return tile_views(gemms_, TileVas{addrs_.sources, slots_}, rgemv_views(graph_, addrs_.sources, external_));
}

// Everything of a step's buffers that holds while the plan and the arena do: weights, tile B rows, the binder (its
// launches depend on the plan, weights, views and arena alone, so the bind key names those) and the MME addresses.
LiveStepBuffers RankDriver::base_buffers(uint64_t arena_va) const {
    LiveStepBuffers b{};
    b.op_weight_vas = addrs_.op_weight_vas;
    add_tile_b_vas(gemms_, slots_, b.op_weight_vas);
    b.act_in_va  = arena_va; // A and C come from mme_addrs_cb; the readiness check wants both set
    b.act_out_va = arena_va;
    auto shared_tpc_cb = std::make_shared<const binders::TpcParamsCallback>(binders::make_tpc_params_cb(
        graph_, act::make_plan_provider(plan_, arena_va, weight_va(addrs_), binder_views())));
    const std::string tail = dense_tail_blocker(graph_);
    if (!tail.empty()) {
        b.tpc_plan_bind_cb = [shared_tpc_cb](const OpDispatchRecord& rec, ::ge::TpcLaunchParams& params,
                                             std::string* e) { return (*shared_tpc_cb)(rec, params, e); };
    }
    b.tpc_params_cb = [shared_tpc_cb = std::move(shared_tpc_cb), tail](
                          const OpDispatchRecord& rec, ::ge::TpcLaunchParams& params, std::string* e) {
        if (!tail.empty() && is_dense_down_expand(rec)) return fail(e, tail);
        return (*shared_tpc_cb)(rec, params, e);
    };
    b.tpc_params_exact_grid = true;
    const act::ActivationPlan* plan = &plan_;
    b.mme_addrs_cb = [plan, arena_va](const OpDispatchRecord& rec, uint64_t& a, uint64_t& c, std::string* e) {
        act::MmeAddrs m{};
        if (!act::plan_mme_addrs(*plan, arena_va, rec, m, e)) return false;
        a = m.a;
        c = m.c;
        return true;
    };
    uint64_t key = 14695981039346656037ULL;
    for (const uint64_t v : {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(this)), plan_gen_, arena_va}) {
        key = (key ^ v) * 1099511628211ULL;
    }
    b.tpc_bind_key = key | 1u;
    return b;
}

// A fresh step's sparse expert hooks (none with dense experts, which count a fallback each step).
void RankDriver::add_hooks(LiveStepBuffers& b, uint64_t arena_va) const {
    b.op_hooks = StepOpHooks{};
    if (moe_index_ != nullptr && skips_ != nullptr) {
        // A TP-sharded rank holds every expert under its own id: one owner world, rank 0.
        const bool tp_sharded = moe_rank_shard(graph_).tp_sharded_moe;
        auto s      = std::make_shared<SparseMoeStep>(SparseMoeStep{
            skips_, &plan_, arena_va, fast_.copy, tp_sharded ? 1u : std::max(1u, opts_.world),
            tp_sharded ? 0u : opts_.rank, local_experts(), {}, {}});
        s->active.resize(skips_->layers);
        s->read.assign(skips_->layers, 0u);
        b.op_hooks = sparse_hooks(std::move(s));
    } else if (fast_on_ && !fast_.sparse_moe && !compact_) {
        note_fallback("dense_moe", "BANZ_DSV41_DENSE_MOE=1: every local expert's tiles run each step (parity only)");
    }
    if (batch_diff_ != nullptr && trace_rows_.valid && trace_rows_.lo < trace_rows_.hi &&
        trace_rows_.hi < opts_.rows && !batch_diff_done().load(std::memory_order_relaxed)) {
        add_trace_hooks(b.op_hooks, std::make_shared<BatchDiffStep>(BatchDiffStep{
                                        batch_diff_, &plan_, arena_va, fast_.copy, trace_rows_, trace_.ops.size()}));
    }
}

LiveStepBuffers RankDriver::buffers(uint64_t arena_va) const {
    LiveStepBuffers b = base_buffers(arena_va);
    add_hooks(b, arena_va);
    return b;
}

LiveStepBuffers& RankDriver::step_buffers(uint64_t arena_va) {
    if (kept_ == nullptr || kept_arena_ != arena_va || kept_gen_ != plan_gen_) {
        kept_       = std::make_unique<LiveStepBuffers>(base_buffers(arena_va));
        kept_arena_ = arena_va;
        kept_gen_   = plan_gen_;
    }
    kept_->collective_cb = nullptr;
    add_hooks(*kept_, arena_va);
    return *kept_;
}

namespace {

// `values` in a new device buffer at `va` through staging slot 0 (va stays set once allocated).
bool upload_i32(weights::DmaOps& ops, const std::vector<int32_t>& values, uint64_t& va, std::string* err) {
    const uint64_t bytes  = values.size() * sizeof(int32_t);
    uint64_t       ticket = 0u;
    if (bytes == 0u || bytes > ops.chunk_bytes) return fail(err, "the owner table does not fit a staging chunk");
    if (!ops.alloc(bytes, va, err)) return false;
    std::memcpy(ops.staging(0u), values.data(), bytes);
    return ops.submit_h2d(0u, va, bytes, ticket, err) && ops.wait(ticket, err);
}

} // namespace

bool add_compact_experts(const ge::LayerGraph& graph, weights::DmaOps& ops, const ge::BnzwWeightMap& map,
                         WeightAddrs& out, uint64_t& owner_va, std::string* err) {
    owner_va = 0u;
    if (!uses_rgemv(graph)) return true;
    WeightAddrs window;
    if (!bind_slots(expert_window_slots(graph), map, window, err)) return false;
    out.sources.insert(window.sources.begin(), window.sources.end());
    if (!upload_i32(ops, expert_owner_table(graph), owner_va, err)) return false;
    add_owner_vas(graph, owner_va, out.params);
    return true;
}

namespace {

// Every file of card_requests(up) on the card (its regions held) and their merged name map.
bool upload_files(weights::CardDma& dma, const CardUpload& up, std::vector<ge::HbmAlloc>& held, ge::BnzwWeightMap& map,
                  std::string* err) {
    std::string                        why;
    std::vector<weights::UploadReport> reports;
    for (const weights::PlanRequest& req : card_requests(up)) {
        weights::PlacementPlan plan;
        weights::UploadReport  rep;
        if (!weights::plan_rank_upload(req, plan, &why) || !weights::upload_rank(plan, dma.ops(), false, rep, &why)) {
            return fail(err, "dsv41 upload: rank " + std::to_string(req.sharding.rank) + " file: " + why);
        }
        held.push_back(dma.take(rep.region_va));
        reports.push_back(std::move(rep));
    }
    return merge_card_weights(up, reports, map, &why) || fail(err, "dsv41 upload: merge: " + why);
}

// The slots of `graph` and, when given, of `compact` (one map binds both: the same stored tensors).
std::vector<WeightSlot> slots_of(const ge::LayerGraph& graph, const ge::LayerGraph* compact) {
    std::vector<WeightSlot> slots = weight_slots(graph);
    if (compact != nullptr) {
        const std::vector<WeightSlot> more = weight_slots(*compact);
        slots.insert(slots.end(), more.begin(), more.end());
    }
    return slots;
}

} // namespace

bool upload_card_weights(ge::DirectScalCard& card, const CardUpload& up, const ge::LayerGraph& graph,
                         WeightAddrs& out, std::vector<ge::HbmAlloc>& held, std::string* err,
                         const ge::LayerGraph* compact, const std::vector<WeightSlot>* extra) {
    if (compact != nullptr && !uses_rgemv(*compact)) {
        return fail(err, "dsv41 upload: the compact graph given runs no compact routed experts (compile it under "
                         "KernelMode::Rgemv)");
    }
    weights::CardDma  dma(card, 64ull << 20u, 2u);
    std::string       why;
    ge::BnzwWeightMap map;
    if (!dma.ready(&why)) return fail(err, "dsv41 upload: staging buffers: " + why);
    if (!upload_files(dma, up, held, map, err)) return false;
    if (mtp_upload_enabled() && !validate_mtp_weights(map, up.world, up.rank, &why)) {
        return fail(err, "dsv41 upload: BANZ_DSV41_NEXTN: DSpark weights: " + why);
    }
    weights::DmaOps       ops = dma.ops();
    std::vector<uint64_t> derived;
    const bool            qk  = derive_engram_qk(graph, ops, map, derived, &why);
    for (const uint64_t va : derived) held.push_back(dma.take(va));
    if (!qk) return fail(err, "dsv41 upload: engram qk_w: " + why);
    std::vector<WeightSlot> slots = slots_of(graph, compact);
    if (extra != nullptr) slots.insert(slots.end(), extra->begin(), extra->end());
    if (!bind_slots(slots, map, out, &why)) return fail(err, "dsv41 upload: slots: " + why);
    uint64_t   owner_va = 0u;
    const bool done     = add_compact_experts(compact != nullptr ? *compact : graph, ops, map, out, owner_va, &why);
    if (owner_va != 0u) held.push_back(dma.take(owner_va));  // the caller owns it even when the upload failed
    return done || fail(err, "dsv41 upload: compact experts: " + why);
}

// The FP4 page builds in place of the BF16 kernels they were made from, in `reg` only (upload_tpc_registry_to_hbm places
// them). A build with .rodata is refused: the card would run it without its tables.
static bool load_fp4_kv_kernels(const std::string& elf_dir, ge::TpcKernelRegistry& reg, std::string* err) {
    // Preserve the BF16 sink attention ELF for DSpark MTP stages, whose rings stay BF16 (read_split = false).
    if (const ge::TpcKernelSlot* bf16 = reg.find(ge::kAttnDecodeSinkKernel);
        bf16 != nullptr && bf16->loaded && !bf16->image.text_bytes.empty()) {
        ge::TpcKernelImage mtp_img = bf16->image;
        mtp_img.name               = ge::kAttnDecodeSinkBf16MtpKernel;
        if (!reg.register_image(mtp_img, 0x1000ull, err, nullptr)) return false;
    }
    constexpr std::array<std::pair<const char*, const char*>, 3> kBuilds{{
        {ge::kAttnDecodeSinkKernel, "mla_dsa_attn_decode_sink_fp4"},
        {ge::kDsv41KvWriteKernel, "banz_dsv41_kv_write_fp4"},
        {ge::kDsv41IdxScoreKernel, "banz_dsv41_idx_score_fp4"},
    }};
    for (const auto& [name, build] : kBuilds) {
        const std::string path = elf_dir + "/" + build + ".o";
        const auto        img  = ge::load_tpc_elf_text(path, name, /*reject_rodata=*/true);
        if (!img.has_value()) return fail(err, "dsv41 kernels: " + path + " is missing or holds .rodata");
        if (!reg.register_image(*img, 0x1000ull, err, nullptr)) return false;
    }
    return true;
}

bool load_card_kernels(ge::DirectScalCard& card, const std::string& elf_dir, ge::TpcKernelRegistry& reg,
                       ge::HbmAlloc& arena, std::string* err, bool fp4_kv) {
    size_t      loaded = 0u;
    std::string why;
    if (!reg.reload_from_dir(elf_dir, {}, 0x1000ull, &loaded, &why, nullptr)) {
        return fail(err, "dsv41 kernels: " + elf_dir + ": " + why);
    }
    if (fp4_kv && !load_fp4_kv_kernels(elf_dir, reg, err)) return false;
    if (!ge::upload_tpc_registry_to_hbm(card, reg, arena, &why)) return fail(err, "dsv41 kernels: upload: " + why);
    return true;
}

const act::PlannedBuffer* collective_x(const act::ActivationPlan& plan, const OpDispatchRecord& rec) {
    if (rec.dispatch_idx >= plan.records.size()) return nullptr;
    for (const act::ParamBinding& b : plan.records[rec.dispatch_idx].params) {
        if (b.param == "X" && b.buffer < plan.buffers.size()) return &plan.buffers[b.buffer];
    }
    return nullptr;
}

CollectiveCb rank_order_collective(const act::ActivationPlan& plan, uint64_t arena_va, uint32_t rank,
                                   RankOrderReduce& reduce, HostCopy copy) {
    const act::ActivationPlan* p = &plan;
    // `host` is the staging buffer every collective of the step reuses (sized once, not allocated a record).
    return [p, arena_va, rank, &reduce, copy = std::move(copy), host = std::vector<uint8_t>()](
               const OpDispatchRecord& rec, uint64_t, std::string* err) mutable {
        const act::PlannedBuffer* x  = collective_x(*p, rec);
        const bool                ok = x != nullptr && (x->dtype == ge::kTpcDtBf16 || x->dtype == ge::kTpcDtFp32);
        if (!ok) {
            reduce.abort();
            return fail(err, "collective " + rec.op_name + ": no planned BF16 or FP32 X buffer");
        }
        host.resize(x->bytes);
        const uint64_t va = arena_va + x->offset;
        const ReduceDtype    dt = x->dtype == ge::kTpcDtBf16 ? ReduceDtype::Bf16 : ReduceDtype::Fp32;
        if (!copy(va, host.data(), host.size(), false, err)) {
            reduce.abort();
            return false;
        }
        if (!reduce.all_reduce(rank, host.data(), host.size(), dt, err)) return false;
        return copy(va, host.data(), host.size(), true, err);
    };
}

// ---- The DSpark / MTP hidden state tap and weight checks ----

namespace {

constexpr uint64_t kPinAlign = 256u;  // the activation plan's buffer alignment

uint64_t pin_align(uint64_t v) noexcept {
    return (v + kPinAlign - 1u) / kPinAlign * kPinAlign;
}

float bf16_to_f32(uint16_t h) noexcept {
    return std::bit_cast<float>(uint32_t(h) << 16u);
}

// FP32 to BF16, nearest with ties to even; a NaN stays a quiet NaN.
uint16_t f32_to_bf16(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    if (std::isnan(f)) return uint16_t((bits >> 16u) | 0x40u);
    return uint16_t((bits + 0x7FFFu + ((bits >> 16u) & 1u)) >> 16u);
}

// Every rank's own DSpark tensors of `loader`'s table of contents against `plan` (OwnRankOnly).
bool check_rank_toc(const ge::BnzwLoader& loader, const mtp::MtpGraphPlan& plan, size_t& matched, std::string* err) {
    const mtp::TensorInventory     inv = mtp::inventory_from_manifest(loader.manifest(), "mtp.");
    const mtp::MtpValidationReport rep = plan.validate_inventory(inv, mtp::SharedExpertInventoryMode::OwnRankOnly);
    matched += rep.matched_count;
    return rep.ok || fail(err, loader.path() + ": " + rep.error);
}

} // namespace

bool hidden_tap_buffers(const std::vector<uint32_t>& executed, const std::vector<uint32_t>& targets,
                        std::vector<std::string>& out, std::string* err) {
    out.clear();
    for (const uint32_t layer : targets) {
        const auto it = std::find(executed.begin(), executed.end(), layer);
        if (it == executed.end()) return fail(err, "target layer " + std::to_string(layer) + " is not compiled");
        if (it == executed.begin()) {
            return fail(err, "target layer " + std::to_string(layer) + " is the first compiled layer (its streams are "
                             "the embedding's, no layer output holds them)");
        }
        out.push_back("L" + std::to_string(*(it - 1)) + ".hc");
    }
    return true;
}

bool pin_buffers(act::ActivationPlan& plan, const std::vector<std::string>& names, std::string* err) {
    std::vector<act::PlannedBuffer*> picked;
    for (const std::string& name : names) {
        auto it = std::find_if(plan.buffers.begin(), plan.buffers.end(),
                               [&name](const act::PlannedBuffer& b) { return b.name == name; });
        if (it == plan.buffers.end()) return fail(err, "no planned buffer " + name);
        if (it->kind != act::Role::Out) return fail(err, name + " is not written in the step");
        if (std::find(picked.begin(), picked.end(), &*it) == picked.end()) picked.push_back(&*it);
    }
    uint64_t end = pin_align(plan.arena_bytes);
    for (act::PlannedBuffer* b : picked) {
        b->offset = end;
        end       = pin_align(end + b->bytes);
    }
    plan.arena_bytes = picked.empty() ? plan.arena_bytes : end;
    return true;
}

namespace {

void collapse_hc_rows_range(const uint8_t* raw, size_t r_begin, size_t r_end, uint32_t hc, uint32_t hidden,
                            uint16_t* out_data) noexcept {
    auto load_u16 = [](const uint8_t* p) noexcept -> uint16_t {
        uint16_t v = 0u;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    const size_t h_bytes = size_t(hidden) * 2u;
    if (hc == 4u) {
#if defined(__AVX512F__)
        const __m512  v_quarter = _mm512_set1_ps(0.25f);
        const __m512i v_7fff    = _mm512_set1_epi32(0x7FFF);
        const __m512i v_one     = _mm512_set1_epi32(1);
        const __m512i v_qnan    = _mm512_set1_epi32(0x40);
        auto collapse16 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                              uint16_t* dst) noexcept {
            auto load16_f32 = [](const uint8_t* p) noexcept -> __m512 {
                __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
                return _mm512_castsi512_ps(u32);
            };
            __m512 a    = load16_f32(p0);
            __m512 b    = load16_f32(p1);
            __m512 x    = load16_f32(p2);
            __m512 d    = load16_f32(p3);
            __m512 avg  = _mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(_mm512_add_ps(a, b), x), d), v_quarter);
            __m512i bits  = _mm512_castps_si512(avg);
            __mmask16 nan_m = _mm512_cmp_ps_mask(avg, avg, _CMP_UNORD_Q);
            __m512i lsb   = _mm512_and_si512(_mm512_srli_epi32(bits, 16), v_one);
            __m512i r_res = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, v_7fff), lsb), 16);
            __m512i n_res = _mm512_or_si512(_mm512_srli_epi32(bits, 16), v_qnan);
            __m512i fin   = _mm512_mask_blend_epi32(nan_m, r_res, n_res);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm512_cvtepi32_epi16(fin));
        };
#endif
        for (size_t r = r_begin; r < r_end; ++r) {
            const uint8_t* p0 = raw + (r * 4u) * h_bytes;
            const uint8_t* p1 = p0 + h_bytes;
            const uint8_t* p2 = p1 + h_bytes;
            const uint8_t* p3 = p2 + h_bytes;
            uint16_t* dst = out_data + r * hidden;
            size_t c = 0u;
#if defined(__AVX512F__)
            for (; c + 32u <= hidden; c += 32u) {
                const size_t off = c * 2u;
                __builtin_prefetch(p0 + off + 256u, 0, 0);
                __builtin_prefetch(p1 + off + 256u, 0, 0);
                __builtin_prefetch(p2 + off + 256u, 0, 0);
                __builtin_prefetch(p3 + off + 256u, 0, 0);
                collapse16(p0 + off, p1 + off, p2 + off, p3 + off, dst + c);
                collapse16(p0 + off + 32u, p1 + off + 32u, p2 + off + 32u, p3 + off + 32u, dst + c + 16u);
            }
            for (; c + 16u <= hidden; c += 16u) {
                const size_t off = c * 2u;
                collapse16(p0 + off, p1 + off, p2 + off, p3 + off, dst + c);
            }
#endif
            for (; c < hidden; ++c) {
                const float sum = ((bf16_to_f32(load_u16(p0 + c * 2u)) + bf16_to_f32(load_u16(p1 + c * 2u))) +
                                   bf16_to_f32(load_u16(p2 + c * 2u))) + bf16_to_f32(load_u16(p3 + c * 2u));
                dst[c] = f32_to_bf16(sum * 0.25f);
            }
        }
    } else {
        const float div = float(hc);
        for (size_t r = r_begin; r < r_end; ++r) {
            const uint8_t* rbase = raw + r * hc * h_bytes;
            uint16_t* dst = out_data + r * hidden;
            for (size_t c = 0; c < hidden; ++c) {
                float sum = 0.0f;
                for (size_t k = 0; k < hc; ++k) sum += bf16_to_f32(load_u16(rbase + k * h_bytes + c * 2u));
                dst[c] = f32_to_bf16(sum / div);
            }
        }
    }
}

class CollapsePool {
public:
    static constexpr uint32_t kMaxWorkers = 8u;

    CollapsePool() {
        threads_.reserve(kMaxWorkers - 1u);
        for (uint32_t w = 1u; w < kMaxWorkers; ++w) {
            threads_.emplace_back([this, w] { worker_loop(w); });
        }
    }

    ~CollapsePool() {
        {
            const std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        start_cv_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    CollapsePool(const CollapsePool&)            = delete;
    CollapsePool& operator=(const CollapsePool&) = delete;

    void run(const uint8_t* raw, uint32_t rows, uint32_t hc, uint32_t hidden, uint16_t* out_data) noexcept {
        std::unique_lock<std::mutex> busy_lk(busy_mu_, std::try_to_lock);
        if (!busy_lk.owns_lock()) {
            collapse_hc_rows_range(raw, 0u, rows, hc, hidden, out_data);
            return;
        }
        const uint32_t active = std::min<uint32_t>(kMaxWorkers, std::max<uint32_t>(1u, rows / 8u));
        if (active <= 1u) {
            collapse_hc_rows_range(raw, 0u, rows, hc, hidden, out_data);
            return;
        }
        {
            const std::lock_guard<std::mutex> lk(mu_);
            raw_      = raw;
            rows_     = rows;
            hc_       = hc;
            hidden_   = hidden;
            out_data_ = out_data;
            active_   = active;
            pending_  = active - 1u;
            ++gen_;
        }
        start_cv_.notify_all();
        const size_t b0 = 0u;
        const size_t e0 = size_t(rows) / active;
        collapse_hc_rows_range(raw, b0, e0, hc, hidden, out_data);
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return pending_ == 0u; });
    }

private:
    void worker_loop(uint32_t w) noexcept {
        uint64_t seen = 0u;
        for (;;) {
            const uint8_t* raw = nullptr;
            uint32_t rows = 0u, hc = 0u, hidden = 0u, active = 0u;
            uint16_t* out_data = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                start_cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                if (w >= active_) continue;
                raw      = raw_;
                rows     = rows_;
                hc       = hc_;
                hidden   = hidden_;
                out_data = out_data_;
                active   = active_;
            }
            const size_t rb = size_t(rows) * w / active;
            const size_t re = size_t(rows) * (w + 1u) / active;
            if (rb < re) collapse_hc_rows_range(raw, rb, re, hc, hidden, out_data);
            const std::lock_guard<std::mutex> lk(mu_);
            if (--pending_ == 0u) done_cv_.notify_one();
        }
    }

    std::mutex               busy_mu_;
    std::mutex               mu_;
    std::condition_variable  start_cv_;
    std::condition_variable  done_cv_;
    std::vector<std::thread> threads_;
    const uint8_t*           raw_      = nullptr;
    uint32_t                 rows_     = 0u;
    uint32_t                 hc_       = 0u;
    uint32_t                 hidden_   = 0u;
    uint32_t                 active_   = 0u;
    uint16_t*                out_data_ = nullptr;
    uint64_t                 gen_      = 0u;
    uint32_t                 pending_  = 0u;
    bool                     stop_     = false;
};

} // namespace

bool collapse_hc_rows(const uint8_t* raw, size_t bytes, uint32_t rows, uint32_t hc, uint32_t hidden,
                      std::vector<uint16_t>& out, std::string* err) {
    const size_t values = size_t(rows) * hc * hidden;
    if (raw == nullptr || hc == 0u || hidden == 0u || bytes != values * 2u) {
        return fail(err, std::to_string(bytes) + " B is not " + std::to_string(rows) + " rows of " +
                             std::to_string(hc) + " x " + std::to_string(hidden) + " BF16 streams");
    }
    out.resize(size_t(rows) * hidden);
    if (rows >= 32u) {
        static CollapsePool pool;
        pool.run(raw, rows, hc, hidden, out.data());
    } else {
        collapse_hc_rows_range(raw, 0u, rows, hc, hidden, out.data());
    }
    return true;
}

bool validate_mtp_weights(const ge::BnzwWeightMap& map, uint32_t world, uint32_t rank, std::string* err) {
    mtp::MtpGraphPlan plan;
    std::string       why;
    if (!mtp::MtpGraphPlan::build(mtp::kDefaultMtpMaxSlots, plan, &why, world, rank)) {
        return fail(err, "plan for TP" + std::to_string(world) + " rank " + std::to_string(rank) + ": " + why);
    }
    const mtp::MtpValidationReport rep = plan.validate_weight_map(map, mtp::SharedExpertInventoryMode::MergedCardMap);
    return rep.ok || fail(err, rep.error);
}

bool validate_mtp_pack(const std::string& pack, uint32_t world, size_t& matched, std::string* err) {
    matched = 0u;
    if (world == 0u) return fail(err, "a TP world of 0 ranks");
    for (uint32_t r = 0; r < world; ++r) {
        mtp::MtpGraphPlan plan;
        ge::BnzwLoader    loader;
        std::string       why;
        const std::string path = pack + "/rank" + std::to_string(r) + ".bnzw";
        if (!mtp::MtpGraphPlan::build(mtp::kDefaultMtpMaxSlots, plan, &why, world, r) ||
            !loader.open(path, true, &why) || !check_rank_toc(loader, plan, matched, &why)) {
            return fail(err, "rank " + std::to_string(r) + ": " + why);
        }
    }
    return true;
}

// ---- The DSpark graphs' weights, rings, tap rows and Markov head ----

std::string mtp_tensor_name(const std::string& name, uint32_t backbone_layers) {
    static const std::string kLayers = "layers.";
    constexpr size_t         kMaxDigits = 9u;
    if (name.rfind(kLayers, 0) != 0u) return name;
    const size_t dot = name.find('.', kLayers.size());
    const size_t len = dot == std::string::npos ? 0u : dot - kLayers.size();
    if (len == 0u || len > kMaxDigits) return name;
    const std::string digits = name.substr(kLayers.size(), len);
    if (!std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) return name;
    const unsigned long layer = std::stoul(digits);
    if (layer < backbone_layers) return name;
    return "mtp." + std::to_string(layer - backbone_layers) + name.substr(dot);
}

uint32_t mtp_backbone_layers(const ge::LayerGraph& graph) noexcept {
    const uint32_t layers = graph.spec().num_hidden_layers;
    if (graph.options().dspark_graph == ge::DsparkGraph::Backbone) return layers;
    return layers >= mtp::kDefaultMtpStages ? layers - mtp::kDefaultMtpStages : 0u;
}

std::vector<WeightSlot> mtp_weight_slots(const ge::LayerGraph& graph) {
    const uint32_t          base = mtp_backbone_layers(graph);
    std::vector<WeightSlot> out  = weight_slots(graph);
    for (WeightSlot& s : out) {
        s.tensor = mtp_tensor_name(s.tensor, base);
        if (s.use == SlotUse::Source) s.key = s.tensor;
    }
    add_mtp_head_slots(graph, out);
    return out;
}

bool mtp_kv_layout(const ge::LayerGraph& draft, uint32_t ring, std::vector<DenseKvVa>& layers, KvPoolLayout& pool,
                   std::string* err) {
    const uint32_t base  = mtp_backbone_layers(draft);
    const uint32_t block = ge::kDsv41KvBlockTokens;
    layers               = sink_layers(draft);
    layers.erase(std::remove_if(layers.begin(), layers.end(),
                                [base](const DenseKvVa& kv) { return kv.layer < static_cast<int32_t>(base); }),
                 layers.end());
    if (layers.empty() || ring < mtp::kDefaultMtpSlidingWindow + mtp::kDefaultMtpBlockSize) {
        return fail(err, "DSpark rings: the graph has no stage attention layer, or a ring of " + std::to_string(ring) +
                             " rows holds no window and draft block");
    }
    const uint32_t blocks = (ring + block - 1u) / block;
    pool                  = KvPoolLayout{};
    pool.rows             = blocks * block * static_cast<uint32_t>(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const uint32_t first = static_cast<uint32_t>(i) * blocks * block;
        pool.ring_row.push_back(first);
        pool.read.emplace_back();
        pool.write.emplace_back();
        for (uint32_t b = 0; b < blocks; ++b) pool.read.back().push_back(static_cast<int32_t>(first / block + b));
        DenseKvVa& kv  = layers[i];
        kv.ring        = ring;
        kv.read_split  = false;
        kv.pool_rows   = pool.rows;
        kv.read_blocks = blocks;
    }
    return true;
}

MtpRing::MtpRing(uint32_t ring, uint32_t window) : ring_(std::max(1u, ring)), window_(window), pos_(ring_, -1) {}

void MtpRing::reset() {
    std::fill(pos_.begin(), pos_.end(), -1);
}

void MtpRing::committed(int32_t first, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const int64_t p = int64_t(first) + i;
        if (p >= 0 && p <= std::numeric_limits<int32_t>::max()) pos_[size_t(p % ring_)] = static_cast<int32_t>(p);
    }
}

void MtpRing::truncate_from(int32_t pos) {
    for (int32_t& slot_p : pos_) {
        if (slot_p >= pos) slot_p = -1;
    }
}

void MtpRing::drafted(int32_t first, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const int64_t p = int64_t(first) + i;
        if (p >= 0) pos_[size_t(p % ring_)] = -1;
    }
}

void MtpRing::taken_back(const mtp::KvRollbackPlan& plan) {
    if (!plan.valid || plan.stages.empty()) return;
    for (const uint32_t r : plan.stages.front().truncated_ring_rows) {
        if (r < ring_) pos_[r] = -1;
    }
}

bool MtpRing::holds(int32_t p) const noexcept {
    return p >= 0 && pos_[size_t(p) % ring_] == p;
}

bool MtpRing::draft_lists(int32_t p, uint32_t block, uint32_t width, std::vector<int32_t>& meta,
                          std::vector<int32_t>& list, std::string* err) const {
    if (p < 0) return fail(err, "DSpark draft lists: position " + std::to_string(p));
    const mtp::DraftAttnMask m = mtp::build_draft_attn_mask(uint32_t(p), block, window_, ring_);
    if (!m.valid) return fail(err, "DSpark draft lists: " + m.error);
    std::vector<int32_t> row;
    for (size_t i = 0; i < m.active_ring_rows.size(); ++i) {
        const uint32_t r     = m.active_ring_rows[i];
        const bool     draft = i >= m.window_len;
        if (draft || pos_[r] == p - int32_t(m.window_len) + int32_t(i)) row.push_back(int32_t(r));
    }
    if (row.size() > width) {
        return fail(err, "DSpark draft lists: " + std::to_string(row.size()) + " entries past the list width " +
                             std::to_string(width));
    }
    const int32_t entries = int32_t(row.size());
    row.resize(width, -1);
    meta.clear();
    list.clear();
    for (uint32_t j = 0; j < block; ++j) {
        meta.insert(meta.end(), {int32_t(ring_), p + int32_t(j), 0, entries});
        list.insert(list.end(), row.begin(), row.end());
    }
    return true;
}

MtpTapLog::MtpTapLog(uint32_t width, uint32_t ring)
    : width_(width), ring_(std::max(1u, ring)), pos_(ring_, -1), rows_(size_t(ring_) * width, 0u) {}

void MtpTapLog::reset() {
    std::fill(pos_.begin(), pos_.end(), -1);
}

void MtpTapLog::truncate_from(int32_t pos) {
    for (int32_t& slot_p : pos_) {
        if (slot_p >= pos) slot_p = -1;
    }
}

void MtpTapLog::put(int32_t p, std::span<const uint16_t> row) {
    if (p < 0 || row.size() != width_) return;
    const size_t at = size_t(p) % ring_;
    pos_[at]        = p;
    std::copy(row.begin(), row.end(), rows_.begin() + std::ptrdiff_t(at * width_));
}

const uint16_t* MtpTapLog::row(int32_t p) const noexcept {
    if (p < 0 || pos_[size_t(p) % ring_] != p) return nullptr;
    return rows_.data() + (size_t(p) % ring_) * width_;
}

bool MtpTapLog::gather(int32_t first, uint32_t n, std::vector<uint16_t>& out) const {
    out.clear();
    for (uint32_t i = 0; i < n; ++i) {
        const uint16_t* r = row(first + int32_t(i));
        if (r == nullptr) {
            out.clear();
            return false;
        }
        out.insert(out.end(), r, r + width_);
    }
    return true;
}

std::vector<std::pair<int32_t, uint32_t>> mtp_commit_runs(const MtpRing& ring, const MtpTapLog& log, int32_t end,
                                                          uint32_t max_rows) {
    std::vector<std::pair<int32_t, uint32_t>> runs;
    const uint32_t                            cap = std::max(1u, max_rows);
    for (int32_t q = std::max(0, end - int32_t(ring.window())); q < end; ++q) {
        if (ring.holds(q) || log.row(q) == nullptr) continue;
        const bool joins = !runs.empty() && runs.back().first + int32_t(runs.back().second) == q &&
                           runs.back().second < cap;
        if (joins) {
            ++runs.back().second;
        } else {
            runs.emplace_back(q, 1u);
        }
    }
    return runs;
}

void top_candidates(std::span<const float> row, uint32_t k, std::vector<int32_t>& ids, std::vector<float>& vals) {
    ids.clear();
    vals.clear();
    if (k == 0u || row.empty()) return;
    struct Cand {
        float   val;
        int32_t id;
    };
    // Min-heap comparator: heap.front() is the WORST kept candidate so a tight linear scan
    // rejects >99.9% of vocab elements on one register compare with zero heap ops.
    const auto worse = [](const Cand& a, const Cand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    const auto better = [](const Cand& a, const Cand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    std::vector<Cand> heap;
    heap.reserve(std::min<size_t>(k, row.size()));
    const size_t nrows = row.size();
    for (size_t i = 0u; i < nrows; ++i) {
        const float x = row[i];
        if (!std::isfinite(x)) continue;
        const int32_t id = static_cast<int32_t>(i);
        if (heap.size() < k) {
            heap.push_back(Cand{x, id});
            if (heap.size() == k) std::make_heap(heap.begin(), heap.end(), worse);
        } else {
            const Cand& worst = heap.front();
            if (x > worst.val || (x == worst.val && id < worst.id)) {
                std::pop_heap(heap.begin(), heap.end(), worse);
                heap.back() = Cand{x, id};
                std::push_heap(heap.begin(), heap.end(), worse);
            }
        }
    }
    std::sort(heap.begin(), heap.end(), better);
    ids.resize(heap.size());
    vals.resize(heap.size());
    for (size_t i = 0u; i < heap.size(); ++i) {
        ids[i]  = heap[i].id;
        vals[i] = heap[i].val;
    }
}

namespace {

// One Markov head tensor of `loader` (BF16 [vocab, markov_rank]) as FP32, read from the rank file's payload.
bool read_markov(const ge::BnzwLoader& loader, const std::string& name, std::vector<float>& out, std::string* err) {
    const ge::BnzwTensorEntry* e    = loader.find_entry(name);
    const std::vector<int64_t> want = {int64_t(mtp::kDefaultMtpVocab), int64_t(mtp::kDefaultMtpMarkovRank)};
    const uint64_t             n    = uint64_t(mtp::kDefaultMtpVocab) * mtp::kDefaultMtpMarkovRank;
    if (e == nullptr || e->dtype != ge::BnzwDType::BF16 || e->shape != want || e->nbytes != n * 2u) {
        return fail(err, "DSpark Markov head: " + loader.path() + " has no BF16 [" + std::to_string(want[0]) + ", " +
                             std::to_string(want[1]) + "] " + name);
    }
    std::vector<uint16_t> raw(n);
    std::ifstream         f(loader.path(), std::ios::binary);
    f.seekg(static_cast<std::streamoff>(loader.header().data_offset + e->offset));
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(e->nbytes));
    if (!f || static_cast<uint64_t>(f.gcount()) != e->nbytes) {
        return fail(err, "DSpark Markov head: short read of " + name + " from " + loader.path());
    }
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(raw[i]);
    return true;
}

} // namespace

bool load_markov_tables(const std::string& rank_file, MarkovTables& out, std::string* err) {
    out = MarkovTables{};
    ge::BnzwLoader    loader;
    std::string       why;
    const std::string head = "mtp." + std::to_string(mtp::kDefaultMtpStages - 1u) + ".markov_head.";
    if (!loader.open(rank_file, true, &why)) return fail(err, "DSpark Markov head: " + rank_file + ": " + why);
    if (!read_markov(loader, head + "embed.weight", out.embed, err) ||
        !read_markov(loader, head + "head.weight", out.head, err)) {
        out = MarkovTables{};
        return false;
    }
    out.rank  = mtp::kDefaultMtpMarkovRank;
    out.vocab = mtp::kDefaultMtpVocab;
    return true;
}

} // namespace banz::dsv41
