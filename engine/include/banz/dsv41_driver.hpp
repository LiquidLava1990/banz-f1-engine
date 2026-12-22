// SPDX-License-Identifier: Apache-2.0
#pragma once

// One rank's DeepSeek V4.1 1214 step on the general executor (docs/plans/dsv41-step-driver.md step 3, e2 HANDOFF C1):
// the compiled graph with its expanded GEMMs as tile records, a StepExecutor running plain BF16 GEMMs (no RMW add, no
// split K, no FP8 output: the tile pass refuses an RMW record), the record pass (tiles, the dense test KV in place of
// the INT4 KV round trip, then an optional window such as a one layer probe), the step's complete activation plan and
// the LiveStepBuffers over a placed arena. The same driver runs a recording port on the CPU and a card; the runner and
// the parity probe both use it. Every count comes from the compiled graph, so any TP world and rank work.
#include "banz/activation_plan.hpp"
#include "banz/dsv41_mtp_graph.hpp"
#include "banz/dsv41_tile_records.hpp"
#include "banz/dsv41_upload.hpp"
#include "banz/dsv41_views.hpp"
#include "banz/dsv41_weights.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/mme_cache.hpp"
#include "banz/rank_reduce.hpp"
#include "banz/spec_verify.hpp"
#include "banz/sram_arena.hpp"
#include "banz/step_executor.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ge {
class DirectScalCard;
struct HbmAlloc;
} // namespace ge

namespace banz::act {
// The DSpark commit graph's routes (activation_routes_dsv41.cpp): the hidden tap through main_proj and main_norm,
// then each stage's window KV into its ring. The draft graph runs on dsv41_routes (its head norm mtp_final_norm).
const RouteTable& dsv41_mtp_commit_routes();
} // namespace banz::act

namespace banz::dsv41 {

// The INT4 KV round trip records a dense test KV replaces in both attention chains (B12's paged 4-bit KV wires in
// later).
inline constexpr const char* kInt4KvRecords = "/banz_int4_kv_";
// The router record whose picks the sparse routed experts read back (banz_dsv4_router_f32).
inline constexpr const char* kRouterOp = "moe_route";

// Device bytes to and from the host for a collective: `to_device` false reads `bytes` at `va` into `host`, true
// writes them back (a card's PDMA through its staging buffer, or a fake device in tests).
using HostCopy = std::function<bool(uint64_t va, void* host, uint64_t bytes, bool to_device, std::string* err)>;

// The serving fast path of a planned driver (RankDriver::enable_fast_path).
//   sparse_moe: after each layer's router the host reads its picks back and the step leaves out every routed expert
//               tile that serves no picked local expert (exact: the combine never reads those rows). Off runs every
//               local expert's tiles (BANZ_DSV41_DENSE_MOE=1, parity only; each step counts a fallback). A graph
//               with compact routed experts (BANZ_DSV41_KERNEL_MODE=rgemv, uses_rgemv) is sparse on the card: no
//               read back, no host copy needed, no fallback either way.
//   prepared:   prepared launches kept across steps, chains when the port and levers allow, and the step plan
//               reused instead of compiled every step (BANZ_DSV41_PREPARED=0 turns it off; staged steps count a
//               fallback).
//   chained:    with prepared on, chained launches whenever the port has QMAN chain sync, whatever the
//               chained_step_ecb lever says (BANZ_DSV41_CHAIN=0 turns it off; a port without chain sync runs single
//               prepared launches and counts nothing). The session inits chain sync unless BANZ_DSV41_CHAIN=0.
//   trace_batch_diff: BANZ_DSV41_TRACE_BATCH_DIFF=1, a diagnostic (RankDriver::set_trace_rows). Off, nothing changes.
//   prefill_dense_moe: BANZ_DSV41_PREFILL_DENSE_MOE=1 (opt in): a plan of kPrefillDenseRows launch rows or more with
//               expanded routed experts (unpack_sram, and the 16 row bucket under hybrid) runs every local expert's
//               tiles with no router read back, sparse_moe or not. Exact: the combine reads only the picked rows, each
//               the same tiles over the same inputs. Its step is 89 chains a chunk, none per expert mask, and no host
//               sync after each router; but it runs 83,016 chained ops a 16 row step where sparse picks run about
//               22,456, and its chain images (347.7 MiB packed as before) outgrow the card's 224 MiB chain room unless
//               BANZ_CHAIN_DELTA_COMPACTION=1 packs them (54.7 MiB). Off by default until a live run times it. No
//               fallback is counted when on: it is a chosen path, not a parity mode.
struct FastPath {
    bool     sparse_moe        = true;
    bool     prepared          = true;
    HostCopy copy;  // reads the router picks; required by sparse_moe (and by trace_batch_diff)
    bool     chained           = true;
    bool     trace_batch_diff      = false;
    bool     prefill_dense_moe     = false;
    uint32_t prefill_dense_min_rows = 16u;  // BANZ_DSV41_PREFILL_DENSE_MIN_ROWS (default kPrefillDenseRows)
};
// The fast path the environment asks for, reading picks through `copy`.
FastPath fast_path_from_env(HostCopy copy);

// The launch rows from which prefill_dense_moe runs the expanded routed experts dense: the prefill chunk's bucket.
inline constexpr uint32_t kPrefillDenseRows = 16u;
// True when a plan of `rows` launch rows with expanded routed experts (not `compact`) runs them dense under `fp`.
bool prefill_dense(const FastPath& fp, uint32_t rows, bool compact) noexcept;

// The batch diff trace (BANZ_DSV41_TRACE_BATCH_DIFF=1): on rank 0 of a plan of 4 or more launch rows with ping-pong
// tiles off, a step whose launch holds two real rows `lo` (lower half) and `hi` (upper half) with the same token at the
// same position reads both rows of every buffer a record writes back after each record that is not a tile record
// (and after the plan's last record, step.logits too) and prints the first record whose rows differ to stderr once
// per process: record, layer, kernel, buffer, values that differ and the max_abs_diff, and the last record checked
// equal. The rows the session picks for each launch (session::trace_rows); `valid` false traces nothing that step.
struct TraceRows {
    bool     valid    = false;
    uint32_t lo       = 0u;
    uint32_t hi       = 0u;
    int32_t  token    = 0;
    int32_t  position = 0;
};
// The values of two launch rows' bytes of one buffer that differ: how many, the first one's index and the largest
// absolute difference (BF16 and F32 as floats, an integer type as its integers, a NaN against a number as infinity).
struct RowDiff {
    size_t values  = 0u;
    size_t differ  = 0u;
    size_t first   = 0u;
    double max_abs = 0.0;
};
RowDiff row_diff(const uint8_t* a, const uint8_t* b, size_t bytes, ge::TpcTensorDataType dtype);
// The report line the trace printed, empty before one (process wide, like the print).
std::string batch_diff_report();

// The local experts this rank owns among router picks `ids` (expert e lives on rank e % world as local expert
// e / world, banz_dsv4_moe_slots_f32); ids out of [0, world * n_local) are ignored.
ExpertMask owned_experts(const std::vector<int32_t>& ids, uint32_t world, uint32_t rank, uint32_t n_local);

// Why the dense routed down GEMM of `graph` must never launch, empty when it may: a TP-sharded MoE pack whose rank
// slice ends in a 64 wide tail (576) has no dense tile unpack for it. The step plan still sizes those records (an
// overlay reads their addresses); a live bind of one is refused with this text, so a step that no overlay took fails
// closed instead of running a GEMM over an unwritten tail.
std::string dense_tail_blocker(const ge::LayerGraph& graph);

// The sparse expert skip of a planned trace, by dispatch index: each routed expert tile record's layer and local
// expert span, and the records left in its block (the consecutive records of the same span, which a step skips or
// runs together; StepOpHooks::block). Other records have layer -1 and rest 0. A record is matched by its index, its
// layer and its name's hash, so a plan that is not the driver's never skips a record by position alone.
struct SkipEntry {
    int32_t  layer = -1;
    uint32_t first = 0u;
    uint32_t last  = 0u;
    uint32_t rest  = 0u;
    size_t   name  = 0u;  // std::hash of the record's op name
};
struct SkipPlan {
    std::vector<SkipEntry> at;
    uint32_t               layers = 0u;  // one past the highest expert layer
    uint32_t               blocks = 0u;
};
SkipPlan skip_plan(const StepExecTrace& trace, const MoeTileIndex& index);

// The bytes of each of the two SRAM tile buffers for an SRAM window of `sram_bytes` (its bottom kSramReservedBottom
// stays reserved): BANZ_DSV41_TILE_MIB when set (a whole MiB count, 1 to 64; anything else is refused), else 8 MiB for
// a window under 20 MiB, else the largest whole MiB up to 22 that leaves both buffers 2 MiB of headroom in the window
// (at least 8 MiB). Gaudi 2's whole 50,329,600 B window (ge::kSramTotalBytes) or a larger one takes up to 23 MiB at
// 1 MiB headroom: 23 MiB a buffer (46 MiB of its 48, live in Wave 7).
bool tile_buffer_bytes(uint64_t sram_bytes, uint64_t& out, std::string* err);

// The routed expert kernels one driver's graph compiles with. layer_graph.cpp reads BANZ_DSV41_KERNEL_MODE once a
// compile: Env compiles as the environment says (unset, empty or unpack_sram: the expanded MME experts; rgemv: the
// compact experts); UnpackSram and Rgemv compile that mode whatever the environment says (the hybrid session, whose
// row buckets mix them). Every compile holds one process lock while it reads the variable, so a rank thread's compile
// never sees another thread's mode; the variable must be set before the rank threads start (setenv then replaces its
// value in place).
enum class KernelMode : uint8_t { Env, UnpackSram, Rgemv };

// The graph a driver compiles (ge::DsparkGraph): the backbone (the default, every plan exactly as before), or a
// DSpark graph over the stage layers (BANZ_DSV41_NEXTN above 0): MtpCommit the stages' window KV from the hidden tap
// (routes act::dsv41_mtp_commit_routes), MtpDraft the draft block through the stages and the shared head.
enum class GraphKind : uint8_t { Backbone, MtpCommit, MtpDraft };

struct DriverOptions {
    std::string              spec_path;                                // models/deepseek_v4_1_flash_1214.json
    ge::TurboMode            mode        = ge::TurboMode::Tier1Synthetic2Layer;
    std::vector<uint32_t>    layers;                                   // compiled layers; empty: the mode's (0 and 1)
    uint32_t                 world       = 4u;
    uint32_t                 rank        = 0u;
    uint32_t                 rows        = 1u;                         // decode rows of the step
    uint32_t                 context_len = 4096u;
    uint64_t                 sram_base   = 0u;                         // the card's SRAM window; 0: the CPU dry run's
    uint64_t                 sram_bytes  = 0u;
    TileBudget               budget{8ull << 20u, 32u};                 // buffer_bytes 0: tile_buffer_bytes (serving)
    int8_t                   tile_overlap = -1;                        // TilePipeOptions: -1 BANZ_TILE_OVERLAP=1 on, else off
    StepExecutor::RecordPass window;                                   // after the tiles and the KV drop; unset: none
    std::vector<std::string> step_inputs;                              // extra StepIn buffers ("step.hc" of a probe)
    bool                     prepared_launches = false;                // StepExecConfig::use_prepared_launches
    bool                     indexer_on_card   = false;                // CompileOptions::dsv41_indexer_on_card (P9W)
    KernelMode               kernel_mode       = KernelMode::Env;      // the routed expert kernels of this graph
    std::vector<uint32_t>    hidden_tap;                               // DSpark target layers (hidden_tap_buffers);
                                                                       // empty: the plan exactly as before
    GraphKind                graph       = GraphKind::Backbone;        // a DSpark graph: `layers` empty (every stage)
    bool                     tp_sharded_moe = false;                   // the pack's layer experts are TP-sharded
                                                                       // (MoePackLayout): the backbone compiles
                                                                       // under kTpShardedExperts; DSpark stays EP
};

// ---- The DSpark / MTP hidden state tap (BANZ_DSV41_NEXTN above 0, opt in) ----

// The backbone layers whose entering streams feed DSpark's main_proj (the 1214's dspark_target_layer_ids).
inline constexpr std::array<uint32_t, 3> kMtpTapLayers = {37u, 38u, 39u};

// The buffer holding the streams each target layer of `targets` reads, in target order: the reference forward taps
// h entering target layer L after L's engram gate (its mean over the hc copies, then BF16), which in this graph is
// "L<prev>.hc", prev the executed layer before L in `executed` (its FFN mHC post output; L's engram_gate writes it in
// place before L's collapse reads it). A target not executed, or executed first (its streams are the embedding's,
// "step.hc"), is refused naming it.
bool hidden_tap_buffers(const std::vector<uint32_t>& executed, const std::vector<uint32_t>& targets,
                        std::vector<std::string>& out, std::string* err);

// `names` of `plan` each moved to an arena region of its own past every other buffer (256 B aligned, arena_bytes grown
// by their sizes), so no later buffer of the step reuses their bytes and the host reads them whole after the step.
// Records bind buffers by index, so every launch writes and reads them there; every other buffer keeps its offset.
// No names: the plan untouched. Refuses a name the plan lacks or one the step does not write (Role::Out).
bool pin_buffers(act::ActivationPlan& plan, const std::vector<std::string>& names, std::string* err);

// `rows` rows of a tap buffer ({rows, hc, hidden} BF16, a row's hc copies one after another) collapsed to {rows,
// hidden} BF16: each column's FP32 mean over the copies ((c0 + c1) + c2) + c3 then / hc, rounded to BF16 nearest even
// (the reference's narrow of h.float().mean(1)). Refuses bytes that are not rows * hc * hidden BF16 values.
bool collapse_hc_rows(const uint8_t* raw, size_t bytes, uint32_t rows, uint32_t hc, uint32_t hidden,
                      std::vector<uint16_t>& out, std::string* err);

// DSpark's tensors of `map` (the card's merged weights: own tensors plus every rank's "<name>@r<r>" shared pieces) by
// mtp::MtpGraphPlan for `world` and `rank` (MergedCardMap). False naming the first missing or mismatched tensor.
bool validate_mtp_weights(const ge::BnzwWeightMap& map, uint32_t world, uint32_t rank, std::string* err);

// The same plan against every rank file's table of contents in `pack` (rank<r>.bnzw, its own tensors), with no card
// and no payload read: the startup check before any card opens. `matched` gets the tensors found over every rank.
bool validate_mtp_pack(const std::string& pack, uint32_t world, size_t& matched, std::string* err);

// ---- The DSpark graphs' weights, rings, tap rows and Markov head (GraphKind above Backbone) ----

// The pack name of a stage graph's tensor: "layers.<L>.<rest>" of a stage layer (L at or past `backbone_layers`)
// becomes "mtp.<L - backbone_layers>.<rest>" (a shared expert piece keeps its "@r<rank>"); any other name as given.
std::string mtp_tensor_name(const std::string& name, uint32_t backbone_layers);

// The stage layers' first id of a DSpark graph (its spec's layers less the stages); 0 for a graph of no stages.
uint32_t mtp_backbone_layers(const ge::LayerGraph& graph) noexcept;

// Every slot of a DSpark graph, as the pack names it: weight_slots under mtp_tensor_name, plus the commit graph's
// main_proj pieces (mtp.0.main_proj, an FP8 source) and main_norm (mtp.0.main_norm), or the draft graph's
// mtp_final_norm (the last stage's norm). bind_slots refuses, naming it, any of them the upload lacks.
std::vector<WeightSlot> mtp_weight_slots(const ge::LayerGraph& graph);

// One chat slot's DSpark ring pool (page_slots pages it for every slot) on the stage layers of `draft` (its sink
// layers): stage i's ring of `ring` rows in whole 128 row blocks from pool row i x blocks x 128, read through its
// blocks in order (the combined read: no read split, so list entries are ring rows) with the draft graph's list width
// and window; every VA unset. Refuses a graph with no stage sink layer or a ring short of the window and a block.
bool mtp_kv_layout(const ge::LayerGraph& draft, uint32_t ring, std::vector<DenseKvVa>& layers, KvPoolLayout& pool,
                   std::string* err);

// One chat slot's DSpark rings on the host (every stage holds the same positions): each ring row's committed
// position, -1 for a row holding none (never written, or a draft row's KV). A position p lives at ring row p % ring.
class MtpRing {
public:
    explicit MtpRing(uint32_t ring = mtp::kDefaultMtpRingSize, uint32_t window = mtp::kDefaultMtpSlidingWindow);

    void     reset();
    void     truncate_from(int32_t pos);             // invalidates positions >= pos while keeping valid < pos KV
    void     committed(int32_t first, uint32_t n);  // rows of first .. first + n - 1 hold their committed KV
    void     drafted(int32_t first, uint32_t n);    // rows of first .. first + n - 1 hold draft KV: none committed
    void     taken_back(const mtp::KvRollbackPlan& plan);  // the plan's truncated rows hold nothing committed
    bool     holds(int32_t p) const noexcept;
    uint32_t ring() const noexcept { return ring_; }
    uint32_t window() const noexcept { return window_; }

    // The draft block of `block` rows at positions p .. p + block - 1 (mtp::build_draft_attn_mask at committed length
    // p): each row's seq_meta {kv_len = ring, p + j, 0, entries} and list of `width` entries, the window ring rows of
    // positions p - window .. p - 1 this ring holds (a row it does not hold is left out) then every draft row, -1 to
    // `width`; every row the same list (bidirectional). Refuses a list wider than `width` or a bad mask, naming it.
    bool draft_lists(int32_t p, uint32_t block, uint32_t width, std::vector<int32_t>& meta, std::vector<int32_t>& list,
                     std::string* err) const;

private:
    uint32_t             ring_   = 0u;
    uint32_t             window_ = 0u;
    std::vector<int32_t> pos_;
};

// One chat slot's hidden tap rows ({width} BF16 a row, the collapsed tap of session::read_hidden_tap) by position:
// the newest `ring` positions, a later row of the same ring row replacing the older one.
class MtpTapLog {
public:
    explicit MtpTapLog(uint32_t width = mtp::kDefaultMtpConcatHidden, uint32_t ring = mtp::kDefaultMtpRingSize);

    void            reset();
    void            truncate_from(int32_t pos);                     // invalidates logged positions >= pos
    void            put(int32_t p, std::span<const uint16_t> row);  // a row of another width is ignored
    const uint16_t* row(int32_t p) const noexcept;                  // nullptr unless position p is logged
    uint32_t        width() const noexcept { return width_; }
    // Rows of positions first .. first + n - 1 back to back into `out`; false (out cleared) when one is not logged.
    bool            gather(int32_t first, uint32_t n, std::vector<uint16_t>& out) const;

private:
    uint32_t              width_ = 0u;
    uint32_t              ring_  = 0u;
    std::vector<int32_t>  pos_;
    std::vector<uint16_t> rows_;
};

// What a slot's rings owe before a draft or after a verify up to position `end`: the runs of consecutive positions of
// [end - window, end) whose tap rows `log` holds and `ring` does not (first position, rows), in position order, each
// at most `max_rows` rows (the largest commit plan).
std::vector<std::pair<int32_t, uint32_t>> mtp_commit_runs(const MtpRing& ring, const MtpTapLog& log, int32_t end,
                                                          uint32_t max_rows);

// The `k` largest finite values of `row` (ties to the lower id, as the greedy argmax): their ids and values, best
// first, fewer when fewer are finite.
void top_candidates(std::span<const float> row, uint32_t k, std::vector<int32_t>& ids, std::vector<float>& vals);

// The DSpark Markov head on the host (the last stage's markov_head.embed and .head, FP32 copies of the BF16 weights):
// spec::PairTables over them (pred = embed, succ = head), as mtp::greedy_markov_walk_candidates reads them.
struct MarkovTables {
    std::vector<float> embed;
    std::vector<float> head;
    uint32_t           rank  = 0u;
    uint32_t           vocab = 0u;

    spec::PairTables pairs() const noexcept { return spec::PairTables{embed.data(), head.data(), rank, vocab}; }
};

// The Markov head from a rank file's table of contents and payload (`rank_file`, rank<r>.bnzw; the head is replicated
// on every rank): both tensors BF16 [vocab, markov_rank], read once. Refuses, naming it, a missing, mistyped or
// misshaped tensor or a short read.
bool load_markov_tables(const std::string& rank_file, MarkovTables& out, std::string* err);

// The graph `opts` compiles to (RankDriver::compile's graph step alone, under opts.kernel_mode): a caller that needs
// another mode's graph without its executor (the hybrid upload's compact expert slots). False with the reason.
bool compile_graph(const DriverOptions& opts, ge::LayerGraph& out, std::string* err);

struct BatchDiffTrace;  // the armed batch diff trace of one driver (dsv41_driver.cpp)

class RankDriver {
public:
    RankDriver()                             = default;
    RankDriver(const RankDriver&)            = delete;
    RankDriver& operator=(const RankDriver&) = delete;

    // Compiles the graph and tiles its expanded GEMMs (an auto budget takes tile_buffer_bytes of the window), takes the
    // two SRAM tile buffers from the executor's arena and sets up the executor with the record pass (tiles pipelined
    // when DriverOptions::tile_overlap asks). False with the reason on any refusal.
    bool compile(const DriverOptions& opts, std::string* err);
    // The TPC kernels `from` loaded (every image and its card address) for this driver's launches, so another row
    // bucket's plan of the same rank launches the kernels already on the card instead of uploading them again. Both
    // drivers compiled; call before plan. Refuses a driver not compiled yet.
    bool share_kernels(const RankDriver& from, std::string* err);
    // The step's trace and its complete activation plan; `addrs` gives the stored pieces the expand launches read,
    // `external` the views another module owns (dense KV, RoPE table). Refuses an incomplete plan.
    bool plan(const WeightAddrs& addrs, binders::TensorProvider external, std::string* err);
    // An MME template for every MME record of the planned trace (cached synthesis on a miss).
    bool cache_mme(std::string* err);
    // The serving fast path (FastPath) for every later step; refuses sparse routed experts without a host copy.
    bool enable_fast_path(FastPath fp, std::string* err);
    // The live buffers of the planned step with its arena at `arena_va`; the driver must outlive them. With sparse
    // routed experts on, each call carries a fresh step's read back hooks (LiveStepBuffers::op_hooks). They carry a
    // bind key (LiveStepBuffers::tpc_bind_key) of this plan and arena, so the executor keeps their bound launches.
    LiveStepBuffers buffers(uint64_t arena_va) const;
    // The same buffers kept by the driver: built once an arena (and again after plan), then only a fresh step's hooks
    // each call and no collective; the caller sets its collective. Valid until the next call or plan.
    LiveStepBuffers& step_buffers(uint64_t arena_va);
    // The step's request: the decode rows (the executor's caches key them by padded_row_bucket; a caller that wants
    // a bucket's shape asks for its padded rows) and the dual-step gate (apply_dual_step_gate: never for one row).
    StepRequest     request() const;
    // Routed experts a rank holds (the global count over the world, rounded up).
    uint32_t        local_experts() const noexcept;
    // The launch rows the driver compiled for (DriverOptions::rows).
    uint32_t        rows() const noexcept { return opts_.rows; }
    // True when enable_fast_path armed the batch diff trace (FastPath::trace_batch_diff, TraceRows).
    bool            traces_batch_diff() const noexcept { return batch_diff_ != nullptr; }
    // The rows the next steps compare while the trace is armed (the session sets them before each launch).
    void            set_trace_rows(const TraceRows& rows) noexcept { trace_rows_ = rows; }

    const ge::LayerGraph&          graph() const noexcept { return graph_; }
    const std::vector<TiledGemm>&  gemms() const noexcept { return gemms_; }
    const act::ActivationPlan&     activation_plan() const noexcept { return plan_; }
    const StepExecTrace&           trace() const noexcept { return trace_; }
    const std::array<uint64_t, 2>& slots() const noexcept { return slots_; }
    const TileBudget&              budget() const noexcept { return opts_.budget; }  // as resolved by compile
    bool                           tile_overlap() const noexcept { return opts_.tile_overlap == 1; }
    const SkipPlan*                skips() const noexcept { return skips_.get(); }  // set while sparse experts are on
    // The pinned tap buffers of the plan in DriverOptions::hidden_tap order (pin_buffers); empty when off.
    const std::vector<std::string>& tap_buffers() const noexcept { return tap_; }
    ge::TpcKernelRegistry&         registry() noexcept { return reg_; }
    StepExecutor&                  executor() noexcept { return *exec_; }

private:
    bool compile_graph(std::string* err);
    bool mtp_gemms(std::string* err);      // a DSpark graph's tiles under pack names, the commit's main_proj tiled
    bool resolve_tiles(std::string* err);  // the auto budget and the overlap switch, before the tiles
    bool make_executor(std::string* err);
    bool pin_tap(std::string* err);  // DriverOptions::hidden_tap pinned in plan_ (tap_), nothing when off
    LiveStepBuffers base_buffers(uint64_t arena_va) const;  // everything but the step's hooks and collective
    void            add_hooks(LiveStepBuffers& b, uint64_t arena_va) const;
    binders::TensorProvider binder_views() const;  // tile expands, then compact experts, then the caller's External

    DriverOptions                  opts_;
    ge::LayerGraph                 graph_;
    std::vector<TiledGemm>         gemms_;
    ge::MmeDescriptorCache         mme_;
    ge::TpcKernelRegistry          reg_;
    std::unique_ptr<ge::SramArena> sram_;
    std::unique_ptr<StepExecutor>  exec_;
    std::array<uint64_t, 2>        slots_{0u, 0u};
    WeightAddrs                    addrs_;
    binders::TensorProvider        external_;
    act::RouteTable                routes_;
    act::ActivationPlan            plan_;
    StepExecTrace                  trace_;
    uint32_t                       active_rows_ = 1u;  // the rows asked for: the dual-step gate's active batch
    bool                           fast_on_     = false;
    bool                           compact_     = false;  // uses_rgemv(graph_): K3 and K2b run the routed experts
    FastPath                       fast_;
    std::shared_ptr<const MoeTileIndex> moe_index_;  // set while sparse routed experts are on
    std::shared_ptr<const SkipPlan>     skips_;      // moe_index_ over trace_, by dispatch index
    uint64_t                            plan_gen_ = 0u;  // bumped by every plan: part of the bind key
    std::unique_ptr<LiveStepBuffers>    kept_;           // step_buffers, built for kept_arena_
    uint64_t                            kept_arena_ = 0u;
    uint64_t                            kept_gen_   = 0u;
    std::shared_ptr<BatchDiffTrace>     batch_diff_;     // armed by enable_fast_path (FastPath::trace_batch_diff)
    TraceRows                           trace_rows_;     // set_trace_rows
    std::vector<std::string>            tap_;            // tap_buffers
};

// Uploads one card's window (card_requests: the own rank file, then every other rank's shared expert pieces), merges
// the reports and binds every slot of `graph`; with compact routed experts also every local expert's stored tensors
// (expert_window_slots) and K3's owner table, uploaded once. `compact`, when given (the hybrid session: `graph` the
// expanded experts' one row plan, `compact` a compact experts' graph of the same layers), adds its slots, its expert
// windows and the owner table, so plans of both modes bind from the one upload (the stored pieces are the same bytes).
// The weight regions stay allocated in `held` (free_hbm when done). `extra`, when given (the DSpark graphs'
// mtp_weight_slots), is bound from the same upload into `out` too.
bool upload_card_weights(ge::DirectScalCard& card, const CardUpload& up, const ge::LayerGraph& graph,
                         WeightAddrs& out, std::vector<ge::HbmAlloc>& held, std::string* err,
                         const ge::LayerGraph* compact = nullptr, const std::vector<WeightSlot>* extra = nullptr);

// The compact expert part of the upload (nothing without compact routed experts): every local expert's stored tensors
// of `map` bound into out.sources (expert_window_slots: missing, mistyped or misshaped tensors are refused, naming
// them) and K3's owner table uploaded through `ops` (owner_va: its allocation, set even when a later step fails) and
// bound as every compact layer's moe_dispatch owner weight.
bool add_compact_experts(const ge::LayerGraph& graph, weights::DmaOps& ops, const ge::BnzwWeightMap& map,
                         WeightAddrs& out, uint64_t& owner_va, std::string* err);

// Loads every TPC ELF of `elf_dir` into `reg` and uploads the kernels to `card`; the text arena goes to `arena`.
// `fp4_kv`: the kernels that touch compressed KV load their FP4 page builds (dsv41_kv_quant.hpp) under the same names, so
// no plan or binding changes.
bool load_card_kernels(ge::DirectScalCard& card, const std::string& elf_dir, ge::TpcKernelRegistry& reg,
                       ge::HbmAlloc& arena, std::string* err, bool fp4_kv = false);

using CollectiveCb = std::function<bool(const OpDispatchRecord&, uint64_t, std::string*)>;

// LiveStepBuffers::collective_cb of one rank: the collective record's X buffer in `plan` at `arena_va` (attn_out in
// BF16, moe_y in FP32) copied to the host, summed in rank order with every other rank's copy through `reduce` (P2's
// golden order and dtype) and copied back. Any failure aborts `reduce`, so no rank waits on a rank that left. `plan`
// and `reduce` must outlive the callback.
CollectiveCb rank_order_collective(const act::ActivationPlan& plan, uint64_t arena_va, uint32_t rank,
                                   RankOrderReduce& reduce, HostCopy copy);

// The X buffer a collective record's binding names in `plan` (the buffer every rank's partial sits in), or nullptr.
const act::PlannedBuffer* collective_x(const act::ActivationPlan& plan, const OpDispatchRecord& rec);

} // namespace banz::dsv41
