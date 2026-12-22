#pragma once

// The tile records of a DeepSeek V4.1 1214 step (docs/plans/dsv41-step-driver.md step 5d part 2, B1). Each expanded
// GEMM's MME record (dsv41_tiles.hpp) becomes, per N tile, one expand launch per tile load (P1's K1
// `banz_dsv4_fp8b32_expand_bf16` for FP8 pieces, `banz_mxfp4_weight_unpack_sram` mode 0 for FP4 experts) writing the
// tile's BF16 B rows into its SRAM buffer, then one BF16 MME over that buffer writing C columns [row, row + rows).
// Record names: expand "<op>/x<tile>.<load>", MME "<op>/t<tile>". The expand launches bind from views only (their
// weight pieces at the load's row offset, the slot buffer at the load's K offset with the tile's row pitch k); the MME's
// B is its slot buffer (LiveStepBuffers::op_weight_vas), its A the GEMM's A (a batched GEMM's batch slice) and its C a
// column slice of the GEMM's C. A tile of more rows writes its C slice with the GEMM's n as the MME output row pitch
// (MmeShapeKey::c_row_stride); a batched GEMM's tiles at more rows run one MME a row (TiledGemm::rows), since the
// plan refuses a sliced A of more rows (the MME input pitch is not in the shape key).

#include "banz/activation_plan.hpp"
#include "banz/dsv41_tiles.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/step_executor.hpp"

#include <array>
#include <bitset>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kFp8ExpandKernel = "banz_dsv4_fp8b32_expand_bf16";
inline constexpr const char* kFp4ExpandKernel = "banz_mxfp4_weight_unpack_sram";

// One expanded GEMM of the compiled graph: its tile plan and its pieces, with the GEMM's op and batch (a batched
// GEMM's B rows are `batch` blocks of n / batch rows, side by side in the rows of A and C). `rows` is the step's
// decode rows the caller plans (RankDriver sets it): a batched GEMM's tile reads a column slice of A, which the MME
// takes for one row only, so at more rows each such tile runs one MME a row ("<op>/t<tile>.r<row>", tile_row_name),
// each reading its row's A slice and writing its row's C columns. Unbatched tiles keep one MME (pitched C).
struct TiledGemm {
    GemmSource source;
    TilePlan   plan;
    std::string op;        // "mla_q_b_proj"
    int32_t     layer = 0;
    uint32_t    batch = 1u;
    uint32_t    rows  = 1u;
};

// True when `g`'s tiles run one MME a row (a batched GEMM planned at more than one row).
bool splits_rows(const TiledGemm& g) noexcept;

// Every expanded GEMM of a compiled 1214 graph, tiled within `budget` (plan_all_tiles order: slots alternate).
bool tile_gemms(const ge::LayerGraph& graph, const TileBudget& budget, std::vector<TiledGemm>& out, std::string* err);

// Ping-pong tile pipelining (BANZ_TILE_OVERLAP=1; off until live parity). Off, every tile runs its expands then its
// MME, record for record as before. On, each run of two or more consecutive tiles of one GEMM (for a routed expert
// GEMM, of one expert span, so a skipped block stays whole) is emitted X0, X1, T0, X2, T1, ..., X(n-1), T(n-2), T(n-1)
// (X: a tile's expands, kept together; T: its MME records) and tagged (OpDispatchRecord::tile_pipe, tile_bank) so the
// chain waits exactly on its data: tile i's MME on the expands through tile i, tile i + 2's expands on the MMEs
// through tile i (the last reader of its bank). Tile i's MME then overlaps tile i + 1's expands in the other bank. A
// run whose tiles do not alternate banks stays serial. n_local: the routed expert GEMMs' local experts (0: their
// tiles stay serial).
struct TilePipeOptions {
    bool     on                = false;
    uint32_t n_local           = 0u;
    bool     merge_routed_runs = false;  // dense prefill: keep consecutive local experts in one ping-pong run
};

// The record pass (StepExecutor::set_record_pass): each MME record of a tiled GEMM becomes its tile records, lane and
// layer kept (a layer the step skips keeps none). Refuses, naming the GEMM, an RMW-fused record (the 1214 runs plain
// GEMMs: turn StepExecConfig::enable_mme_rmw_residual and enable_split_k_mme off) and a record whose shape is not its
// tile plan's B.
bool tile_records(StepExecTrace& trace, const std::vector<TiledGemm>& gemms, std::string* err,
                  TilePipeOptions pipe = {});
StepExecutor::RecordPass tile_pass(const std::vector<TiledGemm>& gemms, TilePipeOptions pipe = {});

// `base` plus the routes of every tile record: the expand launches External (tile_views gives their views), the
// MME tiles A as the GEMM's A (its batch slice for a batched GEMM) and C a column slice of the GEMM's C. Refuses a
// GEMM without a route in `base` and two layers whose tiles of one op differ (routes key by op name).
bool tile_routes(const act::RouteTable& base, const std::vector<TiledGemm>& gemms, act::RouteTable& out,
                 std::string* err, bool is_mtp_graph = false);

// Where the tile launches read and write: every stored piece by uploaded tensor name (WeightAddrs::sources) and the
// two SRAM tile buffers.
struct TileVas {
    std::unordered_map<std::string, uint64_t> sources;
    std::array<uint64_t, 2>                   slots{0u, 0u};
};

// The External views of the expand records (then `next` for every other record): w and scale of the load's piece at
// its row offset, out the slot buffer at the load's K offset with row pitch k. Refuses a piece without an address.
binders::TensorProvider tile_views(const std::vector<TiledGemm>& gemms, TileVas vas, binders::TensorProvider next);

// B of every MME tile, "L<n>.<op>/t<tile>" to its slot buffer, into LiveStepBuffers::op_weight_vas.
void add_tile_b_vas(const std::vector<TiledGemm>& gemms, const std::array<uint64_t, 2>& slots,
                    std::unordered_map<std::string, uint64_t>& op_weight_vas);

// "<op>/t<tile>", "<op>/t<tile>.r<row>" and "<op>/x<tile>.<load>".
std::string tile_mme_name(const std::string& op, size_t tile);
std::string tile_row_name(const std::string& op, size_t tile, size_t row);
std::string tile_expand_name(const std::string& op, size_t tile, size_t load);

// Sparse routed experts. The routed expert GEMMs run on dense local expert rows (banz_dsv4_moe_slots_f32): a tile of
// dsv4_moe_up or dsv4_moe_down serves only the local experts whose B rows it covers, and the combine reads only the
// rows of experts a token picked, so a tile with no picked expert can be left out exactly.
inline constexpr const char* kMoeUpOp   = "dsv4_moe_up";
inline constexpr const char* kMoeDownOp = "dsv4_moe_down";
inline constexpr uint32_t    kMaxLocalExperts = 384u;  // banz_dsv4_moe_slots_f32's E_local bound (a TP-sharded rank)
using ExpertMask = std::bitset<kMaxLocalExperts>;

// The local experts [first, last] of `layer` one tile record serves.
struct ExpertSpan {
    int32_t  layer = 0;
    uint32_t first = 0u;
    uint32_t last  = 0u;
};
// "L<n>.<op>/t<tile>" and "L<n>.<op>/x<tile>.<load>" of every routed expert tile to its span.
using MoeTileIndex = std::unordered_map<std::string, ExpertSpan>;

bool is_routed_expert_gemm(const std::string& op) noexcept;
// The spans of every routed expert tile of `gemms` with `n_local` experts a rank. Refuses a GEMM whose B rows do not
// split into n_local experts.
bool moe_tile_index(const std::vector<TiledGemm>& gemms, uint32_t n_local, MoeTileIndex& out, std::string* err);
// True when any local expert of `s` is set in `active`.
bool covers_active(const ExpertSpan& s, const ExpertMask& active) noexcept;

// Compact routed experts (BANZ_DSV41_KERNEL_MODE=rgemv, layer_graph.cpp add_dsv41_moe). K3 (banz_dsv4_moe_dispatch_i32)
// packs this rank's picks into rows grouped by local expert and K2b (banz_dsv4_fp4_rgemv_bf16) runs the up and down
// projections over those rows straight from the stored FP4 expert window: 3 records a layer in place of moe_slots and
// every expand and MME tile of the two expert GEMMs, and no host read back of the picks. The compact rows number
// rows x n_local (the dense rows the SwiGLU and combine bind; K3 pads the rows it does not use), so only K3's row_tok
// and K2b's out take that row count as a view. K2b reads the window as one view U8 {K/2, Nh, P, L}: every local
// expert's tensors one spacing apart (dim 3) and w3 one fixed step past w1 (dim 2), as B4's pack and its upload place
// them (TP4: 18,800,640 B an expert, w3 12,533,760 B past w1). A window off that grid is refused, naming the layer and
// tensor; it is never bound.
inline constexpr const char* kDispatchKernel = "banz_dsv4_moe_dispatch_i32";
inline constexpr const char* kRgemvKernel    = "banz_dsv4_fp4_rgemv_bf16";
inline constexpr const char* kMoeDispatchOp  = "moe_dispatch";

// True when the graph's routed experts run compact (its MoE layers carry K3 records).
bool uses_rgemv(const ge::LayerGraph& graph) noexcept;

// Every local expert's six stored tensors of every compact layer (w1, w3 and w2, weight I8 [n, k / 2] and scale
// F8_E8M0 [n, k / 32], dsv41_weights' names), bound like any GEMM piece (bind_slots) into WeightAddrs::sources.
std::vector<WeightSlot> expert_window_slots(const ge::LayerGraph& graph);

// K3's owner table of the graph's rank: global expert e -> local slot e / world on rank e % world, else -1. Empty
// without compact experts.
std::vector<int32_t> expert_owner_table(const ge::LayerGraph& graph);

// The owner table at `va` as the "owner" weight of every compact layer's moe_dispatch (WeightAddrs::params).
void add_owner_vas(const ge::LayerGraph& graph, uint64_t va, std::unordered_map<std::string, uint64_t>& params);

// The views of the K3 and K2b records (then `next` for every other record): row_tok and out at the compact row
// count, w and scale over the layer's expert window from `sources` (WeightAddrs::sources). Refuses a record whose
// layer window is off the grid, with the reason.
binders::TensorProvider rgemv_views(const ge::LayerGraph& graph, const std::unordered_map<std::string, uint64_t>& sources,
                                    binders::TensorProvider next);

} // namespace banz::dsv41
