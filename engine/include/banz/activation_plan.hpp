// Banz F1 Engine: the activation plan of one compiled step (docs/plans/dsv41-step-driver.md, step 2).
//
// The graph carries no dataflow and kernel parameters carry no direction, so a route table keyed by (op name, kernel)
// names the buffer each tensor parameter reads or writes. Sizes come from the kernel binders themselves: a sizing pass
// binds every routed launch with placeholder addresses and reads each tensor's byte span back from the bound
// descriptor, and MME records size A and C from their shape key, so no shape rule is written twice. A buffer lives
// from its first writer to its last reader by plan position; buffers whose ranges are disjoint share arena bytes
// (first fit, 256 B). The plan's TensorProvider feeds the binders: dense buffers by VA, column slices and the layouts
// a kernel leaves to the executor as views.
#pragma once

#include "banz/kernel_binders.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace banz::act {

enum class Role : uint8_t {
    In = 0u,  // read; an earlier record of the step writes it
    Out,      // written
    InOut,    // read and written in place (a collective, an in-place TPC op)
    Weight,   // a weight: the provider's weight callback gives its VA
    StepIn,   // filled before the step (token ids, positions, constant mixes): lives the whole step
    External, // a layout another module owns (KV cache, block table, RoPE table): the external provider fills it
    Gap,      // an input whose producer the lowering does not emit yet: a plan with gaps never runs live
};

const char* role_name(Role role) noexcept;

struct ParamRoute {
    std::string param;       // kernel tensor parameter; "A" and "C" of an MME record; "X" of a collective
    std::string buffer;      // "x" is the record's layer ("L0.x"), "prev.x" the layer before, "step.x" step wide;
                             // records of micro-batch lane B (a split prefill) use their own buffers ("L0.x@b")
    Role        role  = Role::In;
    uint32_t    col   = 0u;  // first value of a column slice of the buffer's rows
    uint32_t    width = 0u;  // slice width in values; 0 takes the whole row
    uint32_t    row   = 0u;  // values per row of the buffer a first-writing slice creates; 0 takes the slice width
};

// A scalar the record's binder rule reads from its tensor table: a kernel SRF of that name, or a rule fact.
struct RouteFact {
    std::string name;
    double      value = 0.0;
    bool        f32   = false;  // an FP32 scalar; else u32
};

struct OpRoute {
    std::string             op;      // OpDispatchRecord::op_name
    std::string             kernel;  // OpDispatchRecord::tpc_kernel_name; "" for MME and collective records
    std::vector<ParamRoute> params;
    std::vector<RouteFact>  facts{}; // applied when sizing and when binding the record
};

struct RouteTable {
    std::vector<OpRoute>    ops;
    std::vector<ParamRoute> step_inputs;  // step-scope buffers read before any record writes them: StepIn or Gap
};

// DeepSeek V4.1 Flash 1214 (activation_routes_dsv41.cpp): model.py Block.forward dataflow over today's lowering.
const RouteTable& dsv41_routes();

struct PlannedBuffer {
    std::string           name;                  // "L0.qkv_a", "step.token_ids"
    Role                  kind      = Role::Out; // Out (written in the step), StepIn or Gap
    ge::TpcTensorDataType dtype     = ge::kTpcDtBf16;
    uint32_t              row_elems = 0u;        // values per row (dim 0 of the first descriptor that sized it)
    uint64_t              bytes     = 0u;
    uint64_t              offset    = 0u;        // arena offset, 256 B aligned
    uint32_t              first     = 0u;        // plan position of the first writer (0 for StepIn and Gap)
    uint32_t              last      = 0u;        // plan position of the last reader or writer
};

struct ParamBinding {
    std::string                      param;
    Role                             role   = Role::In;
    uint32_t                         buffer = 0u;  // index into ActivationPlan::buffers (Weight, External: unused)
    std::optional<binders::TensorArg> view;        // a view whose va is the byte offset inside the buffer
    uint64_t                         span   = 0u;  // bytes the launch addresses from the buffer start
};

struct RecordBinding {
    bool                      routed = false;
    std::vector<ParamBinding> params;
    std::vector<RouteFact>    facts{};
};

struct ActivationPlan {
    std::vector<PlannedBuffer> buffers;
    std::vector<RecordBinding> records;    // by plan position (the dispatch index)
    std::vector<std::string>   unrouted;   // "L<layer> <op>|<kernel>" of records without a route
    std::vector<std::string>   gaps;       // buffers a lowering gap leaves without a producer
    uint64_t                   arena_bytes = 0u;
    uint32_t                   seqs        = 1u;
    uint32_t                   hidden      = 0u;

    const PlannedBuffer* find(std::string_view name) const noexcept;
    bool                 complete() const noexcept { return unrouted.empty() && gaps.empty(); }
};

struct PlanInput {
    const ge::LayerGraph*   graph    = nullptr;
    const StepExecTrace*    trace    = nullptr;
    const RouteTable*       routes   = nullptr;
    binders::TensorProvider external;           // views of External params, for sizing and for live launches
    uint32_t                seqs     = 1u;      // OpBindInput::seqs
    uint32_t                hidden   = 0u;      // OpBindInput::hidden (mHC, engram, combine widths)
    bool                    require_complete = false;  // refuse unrouted records and gaps (a live step's plan)
};

// Builds the plan; false with the op, kernel and parameter named on: a route to a missing parameter, an input with no
// earlier writer that is not StepIn, External or Gap, a read past its buffer, a binder refusal, or (require_complete)
// an unrouted record or a gap.
bool build_activation_plan(const PlanInput& in, ActivationPlan& out, std::string* err);

// The binders' TensorProvider over a placed plan at `arena_va`: buffers by VA or view, weights from `weight_va`,
// External params from `external`. Refuses unrouted records. The plan and callbacks must outlive the provider.
using WeightVa = std::function<uint64_t(const OpDispatchRecord& rec, const std::string& param)>;
binders::TensorProvider make_plan_provider(const ActivationPlan& plan, uint64_t arena_va, WeightVa weight_va,
                                           binders::TensorProvider external);

// A and C of a routed MME record at `arena_va` (B is the record's weight, StepExecutor::resolve_weight_va).
struct MmeAddrs {
    uint64_t a = 0u;
    uint64_t c = 0u;
};
bool plan_mme_addrs(const ActivationPlan& plan, uint64_t arena_va, const OpDispatchRecord& rec, MmeAddrs& out,
                    std::string* err);

} // namespace banz::act
