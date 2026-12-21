// Banz F1 Engine: the activation plan (activation_plan.hpp). Pure: no card, no allocation outside the plan.
#include "banz/activation_plan.hpp"

#include "banz/dsv41_moe_layout.hpp"
#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <unordered_map>
#include <utility>

namespace banz::act {
namespace {

constexpr uint64_t kArenaAlign       = 256u;
constexpr uint64_t kPlaceholderVa    = 0x0000100000000000ull; // sizing bind bases, never dereferenced
constexpr uint32_t kPlaceholderShift = 36u;                   // 64 GiB between the buffers of one sizing bind

bool fail(std::string* err, const std::string& msg) {
    if (err != nullptr) {
        *err = msg;
    }
    return false;
}

uint64_t align_up(uint64_t v) noexcept {
    return (v + kArenaAlign - 1u) / kArenaAlign * kArenaAlign;
}

uint32_t elem_bytes(ge::TpcTensorDataType dt) noexcept {
    switch (dt) {
        case ge::kTpcDtInt8:
        case ge::kTpcDtUint8:
        case ge::kTpcDtFp8_152:
        case ge::kTpcDtFp8_143: return 1u;
        case ge::kTpcDtInt16:
        case ge::kTpcDtUint16:
        case ge::kTpcDtBf16:
        case ge::kTpcDtFp16: return 2u;
        default: return 4u;
    }
}

ge::TpcTensorDataType tpc_dtype(ge::MmeDType dt) noexcept {
    switch (dt) {
        case ge::MmeDType::FP8_143: return ge::kTpcDtFp8_143;
        case ge::MmeDType::FP8_152: return ge::kTpcDtFp8_152;
        case ge::MmeDType::FP16: return ge::kTpcDtFp16;
        case ge::MmeDType::FP32: return ge::kTpcDtFp32;
        default: return ge::kTpcDtBf16;
    }
}

// Bytes from a descriptor's base to one past the last element it addresses; UINT64_MAX on overflow.
uint64_t span_bytes(const binders::TensorArg& t) noexcept {
    uint64_t last = 0u;
    for (size_t d = 0; d < t.size.size(); ++d) {
        uint64_t step = 0u;
        if (t.size[d] == 0u) {
            return 0u;
        }
        if (__builtin_mul_overflow(uint64_t(t.size[d] - 1u), uint64_t(t.stride[d]), &step) ||
            __builtin_add_overflow(last, step, &last)) {
            return UINT64_MAX;
        }
    }
    uint64_t bytes = 0u;
    return __builtin_mul_overflow(last + 1u, uint64_t(elem_bytes(t.dtype)), &bytes) ? UINT64_MAX : bytes;
}

binders::TensorArg from_block(const ge::BlockTpcTensor& b) noexcept {
    binders::TensorArg t{};
    t.va       = (static_cast<uint64_t>(b.base_addr_high) << 32u) | b.base_addr_low;
    t.dtype    = static_cast<ge::TpcTensorDataType>(b.tensor_config & 0xFu);
    t.last_dim = (b.tensor_config >> 16u) & 0x7u;
    t.size     = {b.dim_0_size, b.dim_1_size, b.dim_2_size, b.dim_3_size, b.dim_4_size};
    t.stride   = {b.dim_0_stride, b.dim_1_stride, b.dim_2_stride, b.dim_3_stride, b.dim_4_stride};
    return t;
}

std::string record_tag(const OpDispatchRecord& rec) {
    return "L" + std::to_string(rec.layer_idx) + " " + rec.op_name + "|" + rec.tpc_kernel_name;
}

std::string where(const OpDispatchRecord& rec, const std::string& param) {
    return "activation plan: op '" + rec.op_name + "' (layer " + std::to_string(rec.layer_idx) + ") kernel '" +
           rec.tpc_kernel_name + "' parameter '" + param + "'";
}

bool writes(Role r) noexcept {
    return r == Role::Out || r == Role::InOut;
}

// The view dims a kernel leaves to the executor, before the token dim: rope_tail {head_dim, heads, 1} of its node,
// an OpActQuant node's own fake quant (FP8 or FP4) {width, rows_per_token}. Empty for every other parameter.
std::vector<uint32_t> kernel_view_dims(const std::string& kernel, const std::string& param,
                                       const ge::LayerOpNode& node) {
    if (param != "input" && param != "output") return {};
    if (kernel == "rope_tail_bf16") {
        if (const auto* rp = std::get_if<ge::OpRopePayload>(&node.payload)) return {rp->head_dim, rp->heads_local, 1u};
        if (const auto* ap = std::get_if<ge::OpAttentionPayload>(&node.payload)) {
            return {ap->head_dim, ap->num_q_heads_local, 1u};
        }
    }
    if (const auto* qp = std::get_if<ge::OpActQuantPayload>(&node.payload); qp != nullptr && kernel == qp->kernel_name) {
        return {qp->width, qp->rows_per_token};
    }
    return {};
}

// A view over `row_elems`-wide rows from value `col`: `dims` then the token dim, packed inside the row. Its va is the
// byte offset inside the buffer.
binders::TensorArg row_view(ge::TpcTensorDataType dt, const std::vector<uint32_t>& dims, uint32_t rows,
                            uint32_t row_elems, uint32_t col) {
    std::array<uint32_t, 5> size{1u, 1u, 1u, 1u, 1u};
    std::array<uint32_t, 5> stride{1u, 0u, 0u, 0u, 0u};
    uint32_t                inner = 1u;
    for (size_t d = 0; d < dims.size(); ++d) {
        size[d]   = dims[d];
        stride[d] = inner;
        inner *= dims[d];
    }
    size[dims.size()]    = rows;
    stride[dims.size()]  = row_elems;
    binders::TensorArg t = binders::tensor_nd(0u, dt, static_cast<uint32_t>(dims.size()), size, stride);
    t.va                 = static_cast<uint64_t>(col) * elem_bytes(dt);
    return t;
}

void apply_facts(const std::vector<RouteFact>& facts, binders::TensorTable& table) {
    for (const RouteFact& f : facts) {
        if (f.f32) {
            table.f32(f.name, static_cast<float>(f.value));
        } else {
            table.u32(f.name, static_cast<uint32_t>(f.value));
        }
    }
}

int tensor_index(const binders::KernelArgLayout& layout, const std::string& param) {
    int idx = 0;
    for (const auto& a : layout.args) {
        if (a.type != binders::ArgType::Tensor) continue;
        if (a.name == param) return idx;
        ++idx;
    }
    return -1;
}

// The lowest 256 B offset clear of every placed buffer whose live range meets `b`'s.
uint64_t first_fit(const std::vector<PlannedBuffer>& all, const std::vector<uint32_t>& placed,
                   const PlannedBuffer& b) {
    std::vector<std::pair<uint64_t, uint64_t>> busy;
    for (const uint32_t j : placed) {
        const PlannedBuffer& o = all[j];
        if (o.first <= b.last && b.first <= o.last) busy.emplace_back(o.offset, o.offset + o.bytes);
    }
    std::sort(busy.begin(), busy.end());
    uint64_t off = 0u;
    for (const auto& [lo, hi] : busy) {
        if (off + b.bytes <= lo) break;
        off = std::max(off, align_up(hi));
    }
    return off;
}

// One pass over the plan positions sizes every buffer and its live range; then first-fit placement.
class Builder {
public:
    Builder(const PlanInput& i, ActivationPlan& p, std::string* e) : in_(i), plan_(p), err_(e) {}
    bool run();

private:
    bool record(uint32_t pos);
    bool tpc_record(uint32_t pos, const OpDispatchRecord& rec, const OpRoute& route);
    std::vector<uint64_t> sizing_bases(const OpDispatchRecord& rec, const OpRoute& route) const;
    bool tpc_table(const OpDispatchRecord& rec, const ge::LayerOpNode& node, const OpRoute& route,
                   const std::vector<uint64_t>& base, binders::OpBindInput& bind, binders::TensorTable& table);
    std::optional<binders::TensorArg> param_view(const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                                                 const ParamRoute& pr) const;
    bool tpc_spans(uint32_t pos, const OpDispatchRecord& rec, const OpRoute& route, const std::vector<uint64_t>& base,
                   const ge::TpcLaunchParams& params, const binders::TensorTable& table);
    bool mme_record(uint32_t pos, const OpDispatchRecord& rec, const OpRoute& route);
    bool mme_slice(uint32_t pos, const OpDispatchRecord& rec, const ParamRoute& pr, ge::TpcTensorDataType dt,
                   uint32_t width);
    bool flat_record(uint32_t pos, const OpDispatchRecord& rec, const OpRoute& route);
    bool use(uint32_t pos, const OpDispatchRecord& rec, const ParamRoute& pr, const binders::TensorArg& seen,
             std::optional<binders::TensorArg> view, uint64_t row_elems);
    bool create(const OpDispatchRecord& rec, const ParamRoute& pr, const binders::TensorArg& seen, uint32_t pos,
                uint64_t row_elems);
    std::string scoped(const std::string& name, const OpDispatchRecord& rec) const;
    std::string layer_scoped(const std::string& name, int32_t layer) const;
    const PlannedBuffer* existing(const OpDispatchRecord& rec, const ParamRoute& pr) const;
    Role declared(const std::string& name) const;
    void place();

    const PlanInput&                                in_;
    ActivationPlan&                                 plan_;
    std::string*                                    err_;
    std::unordered_map<std::string, uint32_t>       by_name_;
    std::unordered_map<std::string, const OpRoute*> routes_;
    std::vector<uint64_t>                           written_; // bytes written so far, per buffer
};

bool Builder::run() {
    if (in_.graph == nullptr || in_.trace == nullptr || in_.routes == nullptr) {
        return fail(err_, "activation plan: a compiled graph, a step plan and a route table are required");
    }
    for (const auto& r : in_.routes->ops) {
        routes_[r.op + "|" + r.kernel] = &r;
    }
    plan_.seqs   = in_.seqs;
    plan_.hidden = in_.hidden;
    plan_.records.assign(in_.trace->ops.size(), RecordBinding{});
    for (uint32_t pos = 0u; pos < in_.trace->ops.size(); ++pos) {
        if (!record(pos)) return false;
    }
    place();
    if (in_.require_complete && !plan_.unrouted.empty()) {
        return fail(err_, "activation plan: no route for " + plan_.unrouted.front());
    }
    if (in_.require_complete && !plan_.gaps.empty()) {
        return fail(err_, "activation plan: buffer " + plan_.gaps.front() + " has no producer in this lowering");
    }
    return true;
}

bool Builder::record(uint32_t pos) {
    const OpDispatchRecord& rec = in_.trace->ops[pos];
    if (rec.dispatch_idx != pos) {
        return fail(err_, "activation plan: op " + rec.op_name + " has dispatch index " +
                              std::to_string(rec.dispatch_idx) + " at position " + std::to_string(pos));
    }
    const auto it = routes_.find(rec.op_name + "|" + rec.tpc_kernel_name);
    if (it == routes_.end()) {
        plan_.unrouted.push_back(record_tag(rec));
        return true;
    }
    plan_.records[pos].routed = true;
    if (!rec.tpc_kernel_name.empty()) return tpc_record(pos, rec, *it->second);
    if (rec.op_kind == StepOpKind::MME) return mme_record(pos, rec, *it->second);
    return flat_record(pos, rec, *it->second);
}

// "x" is the record's layer, "prev.x" the executed layer before it (the step for the first), "last.x" the last
// executed layer, "step.x" step wide. Prologue and epilogue records scope to the step. Micro-batch lane B (a split prefill) keeps its own rows: "@b".
std::string Builder::scoped(const std::string& name, const OpDispatchRecord& rec) const {
    return layer_scoped(name, rec.layer_idx) + (rec.microbatch_lane == 1u ? "@b" : "");
}

std::string Builder::layer_scoped(const std::string& name, int32_t layer) const {
    if (name.rfind("step.", 0) == 0u) return name;
    const auto& ids = in_.trace->executed_layer_ids;
    if (name.rfind("last.", 0) == 0u && !ids.empty()) return "L" + std::to_string(ids.back()) + "." + name.substr(5);
    const bool        prev = name.rfind("prev.", 0) == 0u;
    const std::string base = prev ? name.substr(5) : name;
    if (layer < 0) return "step." + base;
    if (!prev) return "L" + std::to_string(layer) + "." + base;
    const auto  it  = std::find(ids.begin(), ids.end(), static_cast<uint32_t>(layer));
    if (it == ids.end() || it == ids.begin()) return "step." + base;
    return "L" + std::to_string(*(it - 1)) + "." + base;
}

const PlannedBuffer* Builder::existing(const OpDispatchRecord& rec, const ParamRoute& pr) const {
    const auto it = by_name_.find(scoped(pr.buffer, rec));
    return it == by_name_.end() ? nullptr : &plan_.buffers[it->second];
}

// The role a step-scope buffer read before any writer was declared with (StepIn or Gap), for either lane; In when
// undeclared.
Role Builder::declared(const std::string& name) const {
    const std::string base = name.substr(0, name.find('@'));
    for (const auto& s : in_.routes->step_inputs) {
        if (s.buffer == base) return s.role;
    }
    return Role::In;
}

// A TPC record: bind it once with placeholder addresses, then read each routed tensor's span off the bound launch.
bool Builder::tpc_record(uint32_t pos, const OpDispatchRecord& rec, const OpRoute& route) {
    const ge::LayerOpNode* node =
        binders::find_record_node(*in_.graph, rec.layer_idx, rec.op_name, rec.tpc_kernel_name);
    if (node == nullptr) return fail(err_, where(rec, "") + ": no graph node references the kernel");
    const std::vector<uint64_t> base = sizing_bases(rec, route);
    binders::TensorTable        table;
    binders::OpBindInput        bind;
    if (!tpc_table(rec, *node, route, base, bind, table)) return false;
    ge::TpcLaunchParams params;
    std::string         why;
    if (!binders::bind_op(bind, binders::KernelImage{1u, 0u, false}, params, &why)) {
        return fail(err_, "activation plan: sizing bind of " + record_tag(rec) + ": " + why);
    }
    plan_.records[pos].facts = route.facts;
    return tpc_spans(pos, rec, route, base, params, table);
}

// One placeholder base per buffer of a record: params on one buffer share it (in place stays in place), params on
// different buffers never overlap.
std::vector<uint64_t> Builder::sizing_bases(const OpDispatchRecord& rec, const OpRoute& route) const {
    std::vector<uint64_t>    base(route.params.size(), 0u);
    std::vector<std::string> keys;
    for (size_t i = 0; i < route.params.size(); ++i) {
        const ParamRoute& pr  = route.params[i];
        const std::string key = pr.buffer.empty() ? "param:" + pr.param : scoped(pr.buffer, rec);
        const auto        it  = std::find(keys.begin(), keys.end(), key);
        const auto        k   = static_cast<uint64_t>(it - keys.begin());
        if (it == keys.end()) keys.push_back(key);
        base[i] = kPlaceholderVa + (k << kPlaceholderShift);
    }
    return base;
}

// The sizing table: weights, step inputs and dense buffers by VA, slices and kernel-owned layouts as views, then the
// external provider's entries (KV cache, block table, RoPE table).
bool Builder::tpc_table(const OpDispatchRecord& rec, const ge::LayerOpNode& node, const OpRoute& route,
                        const std::vector<uint64_t>& base, binders::OpBindInput& bind, binders::TensorTable& table) {
    bind.node    = &node;
    bind.kernel  = rec.tpc_kernel_name;
    bind.rows    = std::max(1u, rec.rows);
    bind.seqs    = in_.seqs;
    bind.hidden  = in_.hidden;
    bind.tensors = &table;
    for (size_t i = 0; i < route.params.size(); ++i) {
        const ParamRoute& pr = route.params[i];
        if (pr.role == Role::External) continue;
        std::optional<binders::TensorArg> v = (pr.role == Role::Weight) ? std::nullopt : param_view(rec, node, pr);
        if (!v) {
            table.va(pr.param, base[i]);
            continue;
        }
        v->va += base[i];
        table.view(pr.param, *v);
    }
    apply_facts(route.facts, table);
    return !in_.external || in_.external(rec, node, bind, table, err_);
}

// The view one param binds with: a kernel-owned layout (rope, FP8 fake quant) or a column slice of its buffer's rows;
// nullopt binds the binder's dense descriptor. Views carry the kernel's dtype, BF16 for every kernel that takes one
// today (rope_tail and both fake quants refuse others), so use() refuses a buffer written in another dtype. A new
// buffer takes the route's declared row, else the view's own width.
std::optional<binders::TensorArg> Builder::param_view(const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                                                      const ParamRoute& pr) const {
    std::vector<uint32_t> dims = kernel_view_dims(rec.tpc_kernel_name, pr.param, node);
    if (dims.empty() && pr.width == 0u && pr.col == 0u) return std::nullopt;
    if (dims.empty()) dims = {pr.width};
    const uint32_t       inner = std::accumulate(dims.begin(), dims.end(), 1u, std::multiplies<uint32_t>());
    const PlannedBuffer* buf   = existing(rec, pr);
    const uint32_t       row   = buf != nullptr ? buf->row_elems : (pr.row != 0u ? pr.row : inner);
    return row_view(ge::kTpcDtBf16, dims, std::max(1u, rec.rows), row, pr.col);
}

bool Builder::tpc_spans(uint32_t pos, const OpDispatchRecord& rec, const OpRoute& route,
                        const std::vector<uint64_t>& base, const ge::TpcLaunchParams& params,
                        const binders::TensorTable& table) {
    const binders::KernelArgLayout* layout = binders::LayoutRegistry::builtin().find(rec.tpc_kernel_name);
    for (size_t i = 0; i < route.params.size(); ++i) {
        const ParamRoute& pr = route.params[i];
        if (pr.role == Role::Weight) {
            plan_.records[pos].params.push_back(ParamBinding{pr.param, Role::Weight, 0u, std::nullopt, 0u});
        }
        if (pr.role == Role::Weight || pr.role == Role::External) continue;
        const int idx = layout != nullptr ? tensor_index(*layout, pr.param) : -1;
        if (idx < 0 || static_cast<size_t>(idx) >= params.tensors.size()) {
            return fail(err_, where(rec, pr.param) + ": the kernel binds no tensor of that name");
        }
        binders::TensorArg seen = from_block(params.tensors[static_cast<size_t>(idx)]);
        if (seen.va < base[i]) return fail(err_, where(rec, pr.param) + ": the binder moved the tensor's base");
        seen.va -= base[i];
        std::optional<binders::TensorArg> view;
        if (const binders::TensorArg* v = table.find_view(pr.param)) {
            view = *v;
            view->va -= base[i];
        }
        const uint64_t row = pr.row != 0u ? pr.row : span_bytes(seen) / elem_bytes(seen.dtype) / std::max(1u, rec.rows);
        if (!use(pos, rec, pr, seen, view, row)) return false;
    }
    return true;
}

// MME A and C from the shape key (a BGEMM's batches side by side in a row, padded rows included); B is its weight.
// A tile of an expanded GEMM (dsv41_tile_records.hpp) routes column slices of A and C instead.
bool Builder::mme_record(uint32_t pos, const OpDispatchRecord& rec, const OpRoute& route) {
    const ge::MmeShapeKey& s     = rec.mme_shape;
    const uint32_t         batch = std::max(1u, s.batch);
    for (const ParamRoute& pr : route.params) {
        const bool a = pr.param == "A";
        if (!a && pr.param != "C") {
            return fail(err_, where(rec, pr.param) + ": an MME record routes A and C (B is its weight)");
        }
        const ge::TpcTensorDataType dt =
            a ? tpc_dtype(s.dtype) : (rec.mme_fp8_out ? ge::kTpcDtFp8_143 : tpc_dtype(s.out_dtype));
        const uint32_t row = (a ? s.k : s.n) * batch;
        const bool     ok  = (pr.width != 0u || pr.col != 0u)
                                 ? mme_slice(pos, rec, pr, dt, row)
                                 : use(pos, rec, pr, binders::tensor_2d(0u, dt, row, std::max(1u, s.m)), std::nullopt, row);
        if (!ok) return false;
    }
    return true;
}

// Columns [col, col + width) of buffer rows of `row` values, as one MME operand. One row is contiguous; more rows are
// a C slice whose shape key walks the buffer's row as its output pitch (MmeShapeKey::c_row_stride == row), or a
// non-transposed A slice whose shape key walks the buffer's row as its input pitch (MmeShapeKey::a_row_stride == row).
// The slice keeps its offset as the view.
bool Builder::mme_slice(uint32_t pos, const OpDispatchRecord& rec, const ParamRoute& pr, ge::TpcTensorDataType dt,
                        uint32_t width) {
    const ge::MmeShapeKey& s       = rec.mme_shape;
    const bool             rows    = s.m > 1u;
    const bool             pitched = rows && s.batch <= 1u &&
                         ((pr.param == "C" && s.c_pitch() == pr.row) ||
                          (pr.param == "A" && s.trans_a == 0u && s.a_pitch() == pr.row));
    if ((rows && !pitched) || pr.width != width || pr.row < pr.col + pr.width) {
        return fail(err_, where(rec, pr.param) + ": an MME column slice needs one row (or a shape whose " +
                              "A/C row pitch is the buffer row), the shape's width and a buffer row that holds it (rows " +
                              std::to_string(s.m) + ", columns " + std::to_string(pr.col) + " + " +
                              std::to_string(pr.width) + " of " + std::to_string(pr.row) + ", A pitch " +
                              std::to_string(s.a_pitch()) + ", C pitch " + std::to_string(s.c_pitch()) + ")");
    }
    const uint64_t           va   = uint64_t(pr.col) * elem_bytes(dt);
    const binders::TensorArg seen = rows ? binders::tensor_2d_strided(va, dt, width, s.m, pr.row)
                                         : binders::tensor_1d(va, dt, width);
    return use(pos, rec, pr, seen, seen, pr.row);
}

// A collective or copy record: its buffers as written, or a [rows, hidden] BF16 gap when no record writes them yet.
bool Builder::flat_record(uint32_t pos, const OpDispatchRecord& rec, const OpRoute& route) {
    for (const ParamRoute& pr : route.params) {
        const PlannedBuffer*     b    = existing(rec, pr);
        const uint32_t           rows = std::max(1u, rec.rows);
        const binders::TensorArg seen =
            b != nullptr ? binders::tensor_1d(0u, b->dtype, static_cast<uint32_t>(b->bytes / elem_bytes(b->dtype)))
                         : binders::tensor_2d(0u, ge::kTpcDtBf16, std::max(1u, in_.hidden), rows);
        if (!use(pos, rec, pr, seen, std::nullopt, b != nullptr ? b->row_elems : in_.hidden)) return false;
    }
    return true;
}

// One param's use of its buffer at `pos`. The first writer (or a step input or gap) creates the buffer; a later use
// must match its dtype; a TPC read must lie inside what earlier records wrote (an MME reads its padded rows, which
// grows the buffer); the live range extends to `pos`.
bool Builder::use(uint32_t pos, const OpDispatchRecord& rec, const ParamRoute& pr, const binders::TensorArg& seen,
                  std::optional<binders::TensorArg> view, uint64_t row_elems) {
    const std::string name = scoped(pr.buffer, rec);
    const uint64_t    span = span_bytes(seen);
    if (span == UINT64_MAX) return fail(err_, where(rec, pr.param) + ": the descriptor's span overflows");
    if (by_name_.find(name) == by_name_.end() && !create(rec, pr, seen, pos, row_elems)) return false;
    const uint32_t idx  = by_name_.at(name);
    PlannedBuffer& b    = plan_.buffers[idx];
    const uint64_t need = span + seen.va;
    if (seen.dtype != b.dtype) {
        return fail(err_, where(rec, pr.param) + ": dtype " + std::to_string(seen.dtype) + " on buffer " + name +
                              " of dtype " + std::to_string(b.dtype));
    }
    const bool padded = rec.op_kind == StepOpKind::MME && rec.tpc_kernel_name.empty();
    if (b.kind == Role::Out && pr.role != Role::Out && !padded && need > written_[idx]) {
        return fail(err_, where(rec, pr.param) + ": reads " + std::to_string(need) + " bytes of buffer " + name +
                              ", of which earlier records write " + std::to_string(written_[idx]));
    }
    if (writes(pr.role)) written_[idx] = std::max(written_[idx], need);
    b.bytes = std::max(b.bytes, need);
    b.last  = std::max(b.last, pos);
    plan_.records[pos].params.push_back(ParamBinding{pr.param, pr.role, idx, view, need});
    return true;
}

// A buffer on its first use: written here (Out), or a declared step input or gap read before any writer.
bool Builder::create(const OpDispatchRecord& rec, const ParamRoute& pr, const binders::TensorArg& seen, uint32_t pos,
                     uint64_t row_elems) {
    const std::string name = scoped(pr.buffer, rec);
    Role              kind = pr.role == Role::InOut ? Role::In : pr.role;
    if (kind == Role::In) kind = declared(name);
    if (kind != Role::Out && kind != Role::StepIn && kind != Role::Gap) {
        return fail(err_, where(rec, pr.param) + ": reads buffer " + name +
                              ", which no earlier record writes (route its producer, or declare a step input or gap)");
    }
    PlannedBuffer b;
    b.name      = name;
    b.kind      = kind;
    b.dtype     = seen.dtype;
    b.row_elems = static_cast<uint32_t>(std::max<uint64_t>(1u, row_elems));
    b.first     = kind == Role::Out ? pos : 0u;
    b.last      = pos;
    if (kind == Role::Gap) plan_.gaps.push_back(name);
    by_name_[name] = static_cast<uint32_t>(plan_.buffers.size());
    plan_.buffers.push_back(std::move(b));
    written_.push_back(kind == Role::Out ? 0u : UINT64_MAX);
    return true;
}

// Step inputs and gaps live the whole step. Buffers are placed by first use, larger first on a tie.
void Builder::place() {
    // Opt-in shrink of unused dense MoE buffers when CompactMoeCache replaces them at runtime.
    // Extends moe_gu.last to cover moe_rout.last so first_fit keeps moe_rout disjoint from moe_gu's scratch tail.
    if (in_.graph != nullptr && in_.seqs >= 256u) {
        const char* cm = std::getenv("BANZ_DSV41_COMPACT_MOE_MME");
        const char* ca = std::getenv("BANZ_DSV41_COMPACT_MOE_ARENA");
        const auto& spec = in_.graph->spec();
        if (cm != nullptr && std::strcmp(cm, "1") == 0 &&
            ca != nullptr && std::strcmp(ca, "1") == 0 &&
            spec.hf_model_type == "deepseek_v41_text" && spec.ffn.moe.enabled &&
            spec.ffn.moe.n_routed_experts > 0u && spec.ffn.moe.moe_intermediate_size > 0u) {
            uint32_t m_exp = (in_.seqs >= 512u) ? 128u : 64u;
            if (const char* mv = std::getenv("BANZ_DSV41_COMPACT_MOE_M"); mv != nullptr && mv[0] != '\0') {
                const unsigned long parsed = std::strtoul(mv, nullptr, 10);
                if (parsed == 16ul || parsed == 32ul || parsed == 64ul ||
                    parsed == 128ul || parsed == 192ul || parsed == 256ul || parsed == 512ul) {
                    m_exp = static_cast<uint32_t>(parsed);
                }
            }
            const uint32_t rows = in_.seqs;
            if (m_exp < rows) {
                const uint32_t ws = std::max(1u, in_.graph->world_size());
                // The experts and the width this rank holds: experts / ws whole ones, or all of them at a slice.
                const auto shard = dsv41::MoeRankShard::make(
                    ws > 1u && spec.sharding.ep_mode == dsv41::kTpShardedExperts, ws, 0, spec.ffn.moe.n_routed_experts,
                    spec.ffn.moe.moe_intermediate_size);
                const uint32_t n_local = static_cast<uint32_t>(shard.moe_local_experts);
                const uint32_t hidden = in_.hidden;
                const uint32_t inter = static_cast<uint32_t>(shard.moe_local_inter);
                const uint32_t top_k = std::max(1u, spec.ffn.moe.num_experts_per_tok);
                const uint32_t cap = n_local * m_exp;
                auto au256 = [](uint64_t v) noexcept { return (v + 255ULL) & ~255ULL; };
                const uint64_t up_rb = uint64_t(2u * inter) * 2ULL;
                const uint64_t act_rb = uint64_t(inter) * 2ULL;
                const uint64_t h_rb = uint64_t(hidden) * 2ULL;
                const uint64_t need_gu = uint64_t(cap) * up_rb;
                const uint64_t need_act = uint64_t(cap) * act_rb;
                const uint64_t max_ovf_rows = (uint64_t(rows) * top_k / (m_exp + 1u) + 1u) * m_exp;
                const uint64_t need_rt = (uint64_t(cap) + max_ovf_rows) * h_rb;
                const uint64_t scratch = au256(uint64_t(cap) * h_rb) +
                                         au256(uint64_t(m_exp) * h_rb) +
                                         au256(uint64_t(m_exp) * up_rb) +
                                         au256(uint64_t(m_exp) * act_rb) +
                                         au256(uint64_t(cap) * sizeof(int32_t)) +
                                         au256(uint64_t(cap) * sizeof(int32_t)) +
                                         au256(uint64_t(cap) * sizeof(float)) + 4096ULL;
                const uint64_t gu_total = au256(need_gu + 4096ULL) + scratch + 4096ULL;
                std::unordered_map<std::string, uint32_t> gu_idx, rt_idx;
                auto ends_with = [](const std::string& s, const char* suf) {
                    const size_t sl = std::strlen(suf);
                    return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
                };
                for (uint32_t i = 0u; i < plan_.buffers.size(); ++i) {
                    PlannedBuffer& b = plan_.buffers[i];
                    if (b.kind != Role::Out) continue;
                    std::string base = b.name;
                    if (const size_t at = base.find('@'); at != std::string::npos) base.resize(at);
                    if (ends_with(base, ".moe_gu")) {
                        if (gu_total < b.bytes) b.bytes = gu_total;
                        gu_idx[base.substr(0, base.size() - 7u)] = i;
                    } else if (ends_with(base, ".moe_act")) {
                        if (need_act < b.bytes) b.bytes = need_act;
                    } else if (ends_with(base, ".moe_rout")) {
                        if (need_rt < b.bytes) b.bytes = need_rt;
                        rt_idx[base.substr(0, base.size() - 9u)] = i;
                    }
                }
                for (const auto& [pfx, gi] : gu_idx) {
                    if (const auto it = rt_idx.find(pfx); it != rt_idx.end()) {
                        plan_.buffers[gi].last = std::max(plan_.buffers[gi].last, plan_.buffers[it->second].last);
                    }
                }
            }
        }
    }
    // Keep next-sublayer `hc_norm` outputs (`out`, `out_q`) disjoint from the immediate preceding
    // `mhc_post_*_scatter/mhc_ms_post_bf16` inputs so post-to-next-pre super-kernel fusion (`mode=4`/`0x34`)
    // fires cleanly on all `mhc_post_mixer_scatter` stages as well as `mhc_post_ffn_scatter`.
    if (in_.graph != nullptr && in_.trace != nullptr &&
        in_.graph->spec().hf_model_type == "deepseek_v41_text") {
        const char* sp = std::getenv("BANZ_DSV41_HC_MIXES_SUPER_POST_NORM");
        const bool super_on = (sp != nullptr && std::strcmp(sp, "1") == 0);
        if (super_on) {
            const auto& ops = in_.trace->ops;
            for (size_t p = 0u; p + 3u < ops.size() && p + 3u < plan_.records.size(); ++p) {
                const auto& op_p = ops[p];
                if (op_p.op_kind != StepOpKind::TPC ||
                    (op_p.op_name != "mhc_post_mixer_scatter" &&
                     op_p.op_name != "mhc_post_attn_scatter" &&
                     op_p.op_name != "mhc_post_mixer_scatter/mhc_ms_post_bf16" &&
                     op_p.op_name != "mhc_post_attn_scatter/mhc_ms_post_bf16")) {
                    continue;
                }
                if (op_p.tpc_kernel_name != "mhc_ms_post_bf16") continue;
                const auto& op_n = ops[p + 3u];
                if (op_n.op_kind != StepOpKind::TPC || op_n.tpc_kernel_name != "banz_dsv4_hc_norm_q32_bf16") {
                    continue;
                }
                for (const ParamBinding& pb : plan_.records[p + 3u].params) {
                    if (pb.role == Role::Out && pb.buffer < plan_.buffers.size() &&
                        (pb.param == "out" || pb.param == "out_q")) {
                        PlannedBuffer& buf = plan_.buffers[pb.buffer];
                        if (buf.kind == Role::Out && buf.first > static_cast<uint32_t>(p)) {
                            buf.first = static_cast<uint32_t>(p);
                        }
                    }
                }
            }
        }
    }
    const auto end = static_cast<uint32_t>(plan_.records.empty() ? 0u : plan_.records.size() - 1u);
    for (auto& b : plan_.buffers) {
        if (b.kind != Role::Out) b.last = end;
    }
    std::vector<uint32_t> order(plan_.buffers.size());
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [this](uint32_t a, uint32_t b) {
        const PlannedBuffer& x = plan_.buffers[a];
        const PlannedBuffer& y = plan_.buffers[b];
        return x.first != y.first ? x.first < y.first : x.bytes > y.bytes;
    });
    std::vector<uint32_t> placed;
    for (const uint32_t i : order) {
        PlannedBuffer& b  = plan_.buffers[i];
        b.offset          = first_fit(plan_.buffers, placed, b);
        plan_.arena_bytes = std::max(plan_.arena_bytes, align_up(b.offset + b.bytes));
        placed.push_back(i);
    }
}

// One planned param into the binders' table: a weight's VA, a buffer's VA, or its view rebased on the arena.
bool provide_param(const ActivationPlan& plan, uint64_t arena_va, const WeightVa& weight_va,
                   const OpDispatchRecord& rec, const ParamBinding& pb, binders::TensorTable& table,
                   std::string* err) {
    if (pb.role == Role::Weight) {
        const uint64_t va = weight_va ? weight_va(rec, pb.param) : 0u;
        if (va == 0u) return fail(err, where(rec, pb.param) + ": no weight VA");
        table.va(pb.param, va);
        return true;
    }
    const PlannedBuffer& b = plan.buffers[pb.buffer];
    if (b.kind == Role::Gap) return fail(err, where(rec, pb.param) + ": reads " + b.name + ", a lowering gap");
    if (!pb.view) {
        table.va(pb.param, arena_va + b.offset);
        return true;
    }
    binders::TensorArg v = *pb.view;
    v.va += arena_va + b.offset;
    table.view(pb.param, v);
    return true;
}

bool routed(const ActivationPlan& plan, const OpDispatchRecord& rec, std::string* err) {
    if (rec.dispatch_idx < plan.records.size() && plan.records[rec.dispatch_idx].routed) return true;
    return fail(err, "activation plan: no route for " + record_tag(rec));
}

} // namespace

const char* role_name(Role role) noexcept {
    switch (role) {
        case Role::In: return "In";
        case Role::Out: return "Out";
        case Role::InOut: return "InOut";
        case Role::Weight: return "Weight";
        case Role::StepIn: return "StepIn";
        case Role::External: return "External";
        case Role::Gap: return "Gap";
    }
    return "?";
}

const PlannedBuffer* ActivationPlan::find(std::string_view name) const noexcept {
    for (const auto& b : buffers) {
        if (b.name == name) return &b;
    }
    return nullptr;
}

bool build_activation_plan(const PlanInput& in, ActivationPlan& out, std::string* err) {
    out = ActivationPlan{};
    Builder b(in, out, err);
    return b.run();
}

binders::TensorProvider make_plan_provider(const ActivationPlan& plan, uint64_t arena_va, WeightVa weight_va,
                                           binders::TensorProvider external) {
    return [&plan, arena_va, weight_va = std::move(weight_va), external = std::move(external)](
               const OpDispatchRecord& rec, const ge::LayerOpNode& node, binders::OpBindInput& in,
               binders::TensorTable& table, std::string* err) {
        if (!routed(plan, rec, err)) return false;
        in.seqs   = plan.seqs;
        in.hidden = plan.hidden;
        for (const ParamBinding& pb : plan.records[rec.dispatch_idx].params) {
            if (!provide_param(plan, arena_va, weight_va, rec, pb, table, err)) return false;
        }
        apply_facts(plan.records[rec.dispatch_idx].facts, table);
        return !external || external(rec, node, in, table, err);
    };
}

bool plan_mme_addrs(const ActivationPlan& plan, uint64_t arena_va, const OpDispatchRecord& rec, MmeAddrs& out,
                    std::string* err) {
    if (!routed(plan, rec, err)) return false;
    out = MmeAddrs{};
    for (const ParamBinding& pb : plan.records[rec.dispatch_idx].params) {
        const PlannedBuffer& b = plan.buffers[pb.buffer];
        if (b.kind == Role::Gap) return fail(err, where(rec, pb.param) + ": reads " + b.name + ", a lowering gap");
        (pb.param == "A" ? out.a : out.c) = arena_va + b.offset + (pb.view ? pb.view->va : 0u);
    }
    if (out.a == 0u || out.c == 0u) return fail(err, where(rec, "A/C") + ": the route needs both A and C");
    return true;
}

} // namespace banz::act

