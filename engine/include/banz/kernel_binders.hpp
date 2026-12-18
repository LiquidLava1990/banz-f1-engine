// Per-kernel TPC argument binders for the spec-driven executor.
//
// Three layers:
//   1. KernelArgLayout: the argument list of a TPC kernel taken from its own `void main(...)` signature
//      (tensors, scalar SRFs, `#ifdef` guards, variant defines). Generated from kernels/src and tpc_kernels
//      into kernel_arg_layouts.inc by tools/banz_gen_kernel_layouts.cpp; any kernel with a source has one.
//   2. ArgTable + pack_launch: named arguments (by the kernel's own parameter names) packed in signature
//      order into the ge::TpcLaunchParams the launch path consumes. Missing, unknown or mistyped arguments
//      are refused with the kernel and argument named. bind_named() works for every kernel with a layout.
//   3. Typed binders (kernel_binders_typed.cpp) and op rules (kernel_binders_ops.cpp): a LayerOpNode plus a
//      tensor table to the exact blob the hand-written GLM and Qwen runners build for the same shapes.
#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ge {
struct LayerOpNode;
class LayerGraph;
struct ModelGraphSpec;
} // namespace ge

namespace banz {
struct OpDispatchRecord;
} // namespace banz

namespace banz::binders {

// ============================================================================
// 1. Layouts from kernel sources
// ============================================================================

enum class ArgType : uint8_t { Tensor = 0u, Int = 1u, Uint = 2u, Float = 3u };

const char* arg_type_name(ArgType t) noexcept;

struct KernelArg {
    std::string name;
    ArgType     type = ArgType::Tensor;
};

struct KernelArgLayout {
    std::string              kernel;  // ELF stem, e.g. "rms_norm_bf16"
    std::string              source;  // "kernels/src/rms_norm_bf16.c:15"
    std::vector<std::string> defines; // build defines of this ELF (CMake variant -D), sorted
    std::vector<KernelArg>   args;    // signature order, preprocessor guards already applied

    uint32_t tensor_count() const noexcept;
    uint32_t scalar_count() const noexcept;
};

// Parses the `void main(...)` signature of one TPC-C source after a small preprocessor pass
// (#ifdef, #ifndef, #if [!]defined(X), #elif, #else, #endif, #define, #undef, #include "x.c") run with
// `defines`. `include_loader` resolves `#include "x.c"` (may be empty: includes are then skipped).
using IncludeLoader = std::function<bool(const std::string& name, std::string& text)>;
bool parse_kernel_source(const std::string& kernel,
                         const std::string& source_tag,
                         std::string_view text,
                         const std::vector<std::string>& defines,
                         const IncludeLoader& include_loader,
                         KernelArgLayout& out,
                         std::string* err);

// Scans <root>/kernels/src/*.c, <root>/tpc_kernels/*.c and the CMake `banz_decode_variant(...)` lines of
// <root>/CMakeLists.txt. Sources that fail to parse are listed in `problems` (never silently dropped).
bool scan_kernel_tree(const std::string& root,
                      std::vector<KernelArgLayout>& out,
                      std::vector<std::string>* problems);

// C++ text of the generated table (kernel_arg_layouts.inc), stable order by kernel name.
std::string render_layout_table(const std::vector<KernelArgLayout>& layouts);

class LayoutRegistry {
public:
    static const LayoutRegistry& builtin(); // the generated table compiled into the engine

    const KernelArgLayout*   find(std::string_view kernel) const noexcept; // accepts "name.o" too
    void                     add(KernelArgLayout layout);                  // replaces by kernel name
    std::vector<std::string> kernels() const;
    size_t                   size() const noexcept { return by_name_.size(); }

private:
    std::map<std::string, KernelArgLayout, std::less<>> by_name_;
};

// ============================================================================
// 2. Named arguments and the packer
// ============================================================================

struct TensorArg {
    uint64_t                va       = 0ull;
    ge::TpcTensorDataType   dtype    = ge::kTpcDtBf16;
    uint32_t                last_dim = 0u;
    std::array<uint32_t, 5> size{1u, 1u, 1u, 1u, 1u};
    std::array<uint32_t, 5> stride{1u, 0u, 0u, 0u, 0u};
    bool                    bypass_l0 = false;
};

// Same encodings as the runners' make_tpc_tensor_nd and make_tpc_{1d,2d,3d,4d}[_strided] helpers.
TensorArg tensor_nd(uint64_t va, ge::TpcTensorDataType dt, uint32_t last_dim, std::array<uint32_t, 5> size,
                    std::array<uint32_t, 5> stride) noexcept;
TensorArg tensor_1d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, bool bypass_l0 = false) noexcept;
TensorArg tensor_2d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1) noexcept;
TensorArg tensor_2d_strided(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1,
                            uint32_t s1) noexcept;
TensorArg tensor_3d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2) noexcept;
TensorArg tensor_3d_strided(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2,
                            uint32_t s1, uint32_t s2) noexcept;
TensorArg tensor_4d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2,
                    uint32_t d3) noexcept;
TensorArg tensor_4d_strided(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2,
                            uint32_t d3, uint32_t s1, uint32_t s2, uint32_t s3) noexcept;
ge::BlockTpcTensor to_block(const TensorArg& t) noexcept;

struct IndexSpace {
    std::array<uint32_t, 5> grid{1u, 1u, 1u, 1u, 1u};
    std::array<uint32_t, 5> box{1u, 1u, 1u, 1u, 1u};
};
IndexSpace space3(std::array<uint32_t, 3> grid, std::array<uint32_t, 3> box = {1u, 1u, 1u}) noexcept;

struct ScalarArg {
    ArgType  type = ArgType::Int;
    uint32_t bits = 0u;
};

class ArgTable {
public:
    ArgTable& tensor(const std::string& name, const TensorArg& t);
    ArgTable& i32(const std::string& name, int32_t v);
    ArgTable& u32(const std::string& name, uint32_t v); // also accepted for `int` (runner style)
    ArgTable& f32(const std::string& name, float v);
    ArgTable& scalar(const std::string& name, const ScalarArg& s);
    ArgTable& space(const IndexSpace& s);
    // Trailing arguments of the signature the caller leaves unset on purpose (the hardware then loads
    // fewer tensors or SRFs); only a tail may be dropped, never a hole.
    ArgTable& max_tensors(uint32_t n);
    ArgTable& max_scalars(uint32_t n);

    const std::map<std::string, TensorArg>& tensors() const noexcept { return tensors_; }
    const std::map<std::string, ScalarArg>& scalars() const noexcept { return scalars_; }
    const IndexSpace&                       index_space() const noexcept { return space_; }
    uint32_t                                tensor_limit() const noexcept { return tensor_limit_; }
    uint32_t                                scalar_limit() const noexcept { return scalar_limit_; }

private:
    std::map<std::string, TensorArg> tensors_;
    std::map<std::string, ScalarArg> scalars_;
    IndexSpace                       space_{};
    uint32_t                         tensor_limit_ = UINT32_MAX;
    uint32_t                         scalar_limit_ = UINT32_MAX;
};

struct KernelImage {
    uint64_t text_va   = 0ull; // TpcKernelSlot::hbm_va / LoadedKernel::dev_va
    uint64_t code_hash = 0ull;
    bool     small_vlm = false;
};

inline constexpr uint32_t kMaxTpcTensors = 16u;
inline constexpr uint32_t kMaxTpcSrfs    = 32u;

bool pack_launch(const KernelArgLayout& layout, const ArgTable& args, const KernelImage& image,
                 ge::TpcLaunchParams& out, std::string* err);
bool bind_named(std::string_view kernel, const ArgTable& args, const KernelImage& image,
                ge::TpcLaunchParams& out, std::string* err, const LayoutRegistry* registry = nullptr);

// The bytes the launch path writes for one launch: every BlockTpcTensor (80 B each, in order), the
// BlockTpcNonTensorDesc from make_tpc_non_tensor_desc (kernel VA, SRF count, SRFs, VLM, rate limits),
// then base_cord, grid and box (clamped to >= 1 as the launch path does).
std::vector<uint8_t> packed_blob(const ge::TpcLaunchParams& p);

// ============================================================================
// Shared index-space helpers (the runners' box choosers, ported unchanged)
// ============================================================================

enum class BoxPolicy : uint8_t {
    GlmDoubling = 0u, // banz_glm53_runner.cpp choose_boxes_2d
    QwenFast    = 1u, // banz_qwen4_p3::choose_boxes_2d_fast (+ banz_wy::balance_grid_2d fallback)
};

uint32_t f2u(float f) noexcept;
uint32_t ceil_div(uint32_t a, uint32_t b) noexcept;
void     choose_boxes(BoxPolicy policy, uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1,
                      uint32_t target_boxes = 24u) noexcept;

// ============================================================================
// 3. Op binders: a LayerOpNode plus a tensor table -> the launch the runners build by hand
// ============================================================================

// Which runner's launch geometry to reproduce where the two hand-written runners differ (index-space
// boxes, embedding split, INT4 KV boxes). Both are valid for the kernels; they differ in TPC balance.
enum class LaunchFamily : uint8_t { Glm = 0u, Qwen = 1u };

// Device tensors and scalar facts of one launch, keyed by the kernel's own parameter names.
//   va():   the op binder builds the dense descriptor from the node's shapes.
//   view(): a full descriptor used as given (strided, paged or SRAM-tiled buffers the executor owns).
//   i32()/u32()/f32(): spec facts the graph does not carry (for example "limit", "routed_scale",
//           "scale"); each replaces the binder's default for the SRF of that name.
class TensorTable {
public:
    TensorTable& va(const std::string& name, uint64_t va);
    TensorTable& view(const std::string& name, const TensorArg& t);
    TensorTable& i32(const std::string& name, int32_t v);
    TensorTable& u32(const std::string& name, uint32_t v);
    TensorTable& f32(const std::string& name, float v);

    const uint64_t*  find_va(std::string_view name) const;
    const TensorArg* find_view(std::string_view name) const;
    const ScalarArg* find_scalar(std::string_view name) const;
    const std::map<std::string, ScalarArg, std::less<>>& scalars() const noexcept { return scalars_; }

private:
    std::map<std::string, uint64_t, std::less<>>  vas_;
    std::map<std::string, TensorArg, std::less<>> views_;
    std::map<std::string, ScalarArg, std::less<>> scalars_;
};

struct OpBindInput {
    const ge::LayerOpNode* node     = nullptr;
    std::string            kernel;              // OpDispatchRecord::tpc_kernel_name
    uint32_t               rows     = 1u;       // T: token rows of this launch (OpDispatchRecord::rows)
    uint32_t               seqs     = 1u;       // B: sequences in the step
    uint32_t               hidden   = 0u;       // model hidden size (for ops whose payload has none)
    uint32_t               kv_width = 0u;       // INT4 KV row width (MLA latent); 0 = payload head_dim
    uint32_t               vocab    = 0u;       // logits row width (sampler, bitmask, diffusion)
    bool                   int4_kv_swizzled = true; // INT4 KV split-halves layout (SRF num_tokens < 0)
    LaunchFamily           family   = LaunchFamily::Glm;
    const TensorTable*     tensors  = nullptr;
};

// Builds the launch for one TPC kernel of one op. The kernel's generated layout checks every name and
// type the rule sets, so a rule cannot drift from the kernel signature. Refuses with the op, kernel and
// missing tensor named.
bool bind_op(const OpBindInput& in, const KernelImage& image, ge::TpcLaunchParams& out, std::string* err,
             const LayoutRegistry* registry = nullptr);

// Kernels bind_op has a rule for (every kernel LayerGraph::compile references today), sorted.
std::vector<std::string> op_rule_kernels();

// The graph node a dispatch record came from: same layer, op name before '/', else the layer's node
// whose referenced kernels include `kernel` (MoE records use fixed names such as "moe_router_topk").
const ge::LayerOpNode* find_record_node(const ge::LayerGraph& graph, int32_t layer_idx, std::string_view op_name,
                                        std::string_view kernel);

// LiveStepBuffers::tpc_params_cb glue. The provider fills seqs/hidden/kv_width and the device tensors
// of each launch; the executor's pre-filled image fields (text VA, code hash, small VLM) are kept.
// `graph` must outlive the callback.
using TensorProvider = std::function<bool(const banz::OpDispatchRecord& rec, const ge::LayerOpNode& node,
                                          OpBindInput& in, TensorTable& table, std::string* err)>;
using TpcParamsCallback =
    std::function<bool(const banz::OpDispatchRecord& rec, ge::TpcLaunchParams& params, std::string* err)>;
TpcParamsCallback make_tpc_params_cb(const ge::LayerGraph& graph, TensorProvider provider,
                                     LaunchFamily family = LaunchFamily::Glm);

} // namespace banz::binders
