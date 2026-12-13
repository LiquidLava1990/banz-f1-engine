// SPDX-License-Identifier: Apache-2.0
// Clean-room C++20 model-agnostic runtime vector steering & post-load weight patch engine
// for Banz F1 Engine (Intel Gaudi 2).
//
// Supports BOTH `"format": "banz-patch-1"` AND `"format": "gaudium-patch-1"` JSON specs:
//   - Zero external dependencies (built-in strict JSON parser + `.safetensors` & raw `.bin` loader).
//   - Zero disk mutation (static weight projections run in host RAM right before PDMA H2D).
//   - Zero overhead when off (0 bytes HBM, 0 kernel dispatches, 0.00 ms when no patch loaded).
//   - Supports BF16, FP16, FP32, and FP8 E4M3 (143 / FNUZ) weights with per-tensor, per-N (row),
//     or 128x128 block `scale_inv` tables + exact norm preservation (`preserve_norm: true`).
//   - Compiles dynamic per-layer activation steering rules (`when: { probe, gt|lt, hysteresis }`,
//     `strength`, `default_strength`, `scope: "always" | "after_think" | "in_think"`) into
//     per-layer kernel dispatch descriptors + per-slot `d_slot_gate[B]` float arrays & bitmasks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace banz::patch {

inline constexpr uint32_t kMaxSupportedPatchVersion = 1u;
inline constexpr size_t   kMaxJsonDepth             = 32u;
inline constexpr uint64_t kMaxSafetensorsHeaderBytes = 64ull << 20;

// Kernel SRF flag bits matching `tpc_kernels/banz_steer_project_bf16.c`.
inline constexpr uint32_t kSteerFlagOpAdd        = 1u << 0;
inline constexpr uint32_t kSteerFlagPreserveNorm = 1u << 1;
inline constexpr uint32_t kSteerFlagUseProbe     = 1u << 2;
inline constexpr uint32_t kSteerFlagRampGate     = 1u << 3;
inline constexpr uint32_t kSteerFlagCmpLessThan  = 1u << 4;
inline constexpr uint32_t kSteerFlagHcAllStreams = 1u << 5;

enum class PatchFormat : uint8_t {
    Unknown = 0,
    BanzPatch1,
    GaudiumPatch1,
};

enum class PatchOp : uint8_t {
    ProjectOut = 0,
    Add        = 1,
};

enum class WeightAxis : uint8_t {
    Out = 0,  // Row-wise: W' = (I - s * v * v^T) * W  for [out_dim, in_dim]
    In  = 1,  // Col-wise: W' = W * (I - s * v * v^T)  for [out_dim, in_dim]
};

enum class NormMode : uint8_t {
    Row       = 0,  // Preserve per-row L2 norm (for Out) / per-col L2 norm (for In)
    Frobenius = 1,  // Preserve whole-matrix Frobenius norm
};

enum class HookPoint : uint8_t {
    PostFfn  = 0,
    PostAttn = 1,
    PreNorm  = 2,
    Residual = 3,
};

enum class RuleScope : uint8_t {
    Always     = 0,
    AfterThink = 1,
    InThink    = 2,
};

enum class ProbeCompare : uint8_t {
    GreaterThan        = 0,  // `when.gt`: turns on when score > thr_on, turns off when score < thr_off
    LessThan           = 1,  // `when.lt`: turns on when score < thr_on, turns off when score > thr_off
    GreaterThanOrEqual = 2,  // `probe.threshold_on`: turns on when score >= thr_on, turns off when score < thr_off
};

enum class GateMode : uint8_t {
    HysteresisBinary = 0,
    Ramp             = 1,
};

enum class WeightDType : uint8_t {
    BF16 = 0,
    FP16,
    FP32,
    FP8_E4M3,      // Gaudi2 IEEE FP8_143 (bias 7, max finite 240.0 / 0x77, exp==15 reserved)
    FP8_E4M3FNUZ,  // Gaudi2 FNUZ FP8_143 (bias 8, max finite 240.0 / 0x7F, 0x80 NaN)
};

enum class ScaleMode : uint8_t {
    None = 0,
    PerTensor,     // scale_inv[1]
    PerRowN,       // scale_inv[rows]
    Block128x128,  // scale_inv[ceil(rows/128) * ceil(cols/128)]
};

struct ModelMatchSpec {
    bool        has_hidden_size = false;
    uint32_t    hidden_size     = 0u;
    bool        has_num_layers  = false;
    uint32_t    num_layers      = 0u;
    std::string model_id;
};

struct NamedVector {
    std::string        name;
    std::vector<float> values;
    bool               normalized = false;
};

struct StaticWeightRule {
    std::string              id;
    PatchOp                  op            = PatchOp::ProjectOut;
    WeightAxis               axis          = WeightAxis::Out;
    NormMode                 norm_mode     = NormMode::Row;
    std::vector<std::string> raw_targets;
    std::vector<std::string> exact_targets;     // Expanded `{start..end}` exact names (no `*`)
    std::vector<std::string> wildcard_targets;  // Expanded patterns containing `*`
    std::vector<uint32_t>    layers;            // Optional layer filter for wildcard targets
    std::string              vector_name;
    float                    strength      = 1.0f;
    bool                     preserve_norm = false;
};

struct DynamicProbeConfig {
    bool         enabled     = false;
    std::string  vector_name;
    ProbeCompare compare     = ProbeCompare::GreaterThan;
    GateMode     gate_mode   = GateMode::HysteresisBinary;
    float        bias        = 0.0f;
    float        thr_on      = 0.0f;
    float        thr_off     = 0.0f;
    float        hysteresis  = 0.0f;
};

struct DynamicSteeringRule {
    std::string        id;
    PatchOp            op               = PatchOp::ProjectOut;
    HookPoint          hook             = HookPoint::PostFfn;
    RuleScope          scope            = RuleScope::Always;
    std::vector<uint32_t> layers;
    bool               all_layers       = false;
    std::string        vector_name;
    float              strength         = 1.0f;
    float              default_strength = 0.0f;
    bool               preserve_norm    = false;
    bool               hc_all_streams   = true;
    DynamicProbeConfig probe;
};

struct RuntimePatchSpec {
    PatchFormat                         format  = PatchFormat::Unknown;
    uint32_t                            version = 1u;
    std::string                         name;
    ModelMatchSpec                      model_match;
    std::unordered_map<std::string, NamedVector> vectors;
    std::vector<StaticWeightRule>       static_weights;
    std::vector<DynamicSteeringRule>    dynamic_rules;

    bool empty() const noexcept {
        return static_weights.empty() && dynamic_rules.empty();
    }
};

// In-memory weight view passed from `BnzwLoader` (before PDMA H2D) or offline tests.
struct StaticWeightView {
    std::string_view name;
    WeightDType      dtype       = WeightDType::BF16;
    void*            data        = nullptr;
    size_t           rows        = 0u;  // out_dim (local shard rows)
    size_t           cols        = 0u;  // in_dim  (local shard cols)
    size_t           row_offset  = 0u;  // TP shard offset along rows
    size_t           global_rows = 0u;  // 0 => rows (replicated)
    size_t           col_offset  = 0u;  // TP shard offset along cols
    size_t           global_cols = 0u;  // 0 => cols (replicated)
    ScaleMode        scale_mode  = ScaleMode::None;
    float*           scale_inv   = nullptr;  // Required for FP8 when scale_mode != None
    size_t           scale_count = 0u;
    uint32_t         block_size  = 128u;
};

struct StaticPatchStats {
    size_t rules_applied             = 0u;
    double max_pre_quant_norm_rel_err  = 0.0;
    double max_post_quant_norm_rel_err = 0.0;
};

// Per-layer compiled kernel dispatch descriptor (ready for Direct-SCAL TPC binding).
struct CompiledLayerDispatch {
    uint32_t  layer_idx        = 0u;
    uint32_t  rule_slot_idx    = 0u;  // Index into per-slot hysteresis state array
    HookPoint hook             = HookPoint::PostFfn;
    PatchOp   op               = PatchOp::ProjectOut;
    RuleScope scope            = RuleScope::Always;
    ProbeCompare probe_compare = ProbeCompare::GreaterThan;
    GateMode  gate_mode        = GateMode::HysteresisBinary;
    uint32_t  steer_vec_idx    = 0u;  // Row index into `packed_steer_bf16` / `packed_steer_f32`
    int32_t   probe_vec_idx    = -1;  // Row index into `packed_probe_bf16` / `packed_probe_f32`, or -1
    uint32_t  kernel_flags     = 0u;  // `kSteerFlag*` bitmask for `banz_steer_project_bf16.c`
    float     strength         = 0.0f;
    float     default_strength = 0.0f;
    float     probe_bias       = 0.0f;
    float     thr_on           = 0.0f;
    float     thr_off          = 0.0f;
    float     inv_span         = 0.0f;
};

struct SlotSteeringInput {
    bool  steer_enabled  = true;   // `false` when request passes `"steer": false`
    float strength_scale = 1.0f;   // Per-request multiplier (default 1.0)
    bool  in_think       = false;  // True while slot is inside `<think>...</think>`
    bool  think_finished = false;  // True once `</think>` has closed (or thinking disabled)
};

struct SlotGateUpload {
    std::vector<float> d_slot_gate;   // [B] float multipliers uploaded to device `T3` (0.0f disables)
    uint64_t           active_mask = 0ull;  // Bit `b` set iff `d_slot_gate[b] != 0.0f` (for b < 64)
};

// Compiled model-bound steering plan (0 bytes HBM / 0 dispatches when no patch loaded).
struct CompiledPatchPlan {
    bool     active       = false;
    uint32_t hidden_size  = 0u;
    uint32_t num_layers   = 0u;
    uint32_t total_rules  = 0u;

    std::vector<std::vector<CompiledLayerDispatch>> by_layer;  // [num_layers]
    std::vector<float>    packed_steer_f32;                    // [num_steer_vecs * hidden_size]
    std::vector<uint16_t> packed_steer_bf16;                   // [num_steer_vecs * hidden_size]
    std::vector<float>    packed_probe_f32;                    // [num_probe_vecs * hidden_size]
    std::vector<uint16_t> packed_probe_bf16;                   // [num_probe_vecs * hidden_size]

    size_t hbm_bytes_required(size_t max_batch) const noexcept;
};

// Pure FP32 / BF16 / FP16 / FP8 E4M3 (143 & FNUZ) numeric conversion helpers.
uint16_t f32_to_bf16_rtne(float x) noexcept;
float    bf16_to_f32(uint16_t b) noexcept;
uint16_t f32_to_fp16_rtne(float x) noexcept;
float    fp16_to_f32(uint16_t h) noexcept;
uint8_t  f32_to_fp8_e4m3(float x, bool fnuz = false) noexcept;
float    fp8_e4m3_to_f32(uint8_t v, bool fnuz = false) noexcept;

// Expands brace layer ranges such as `"model.layers.{16..24}.mlp.down_proj.weight"`.
bool expand_layer_pattern(std::string_view pattern,
                          std::vector<std::string>& out,
                          std::string* err = nullptr);

// Parses layer range strings such as `"14..28"` or `"10..12,16,20..22"`.
bool parse_layer_range_string(std::string_view spec,
                              std::vector<uint32_t>& out_layers,
                              std::string* err = nullptr);

// Zero-dep `.safetensors` single-tensor loader (BF16 / F16 / F32 / F64 -> FP32 vector).
// If `row_index >= 0` and tensor is 2D `[rows, H]`, extracts that exact row.
bool load_vector_from_safetensors(const std::string& file_path,
                                  std::string_view tensor_name,
                                  std::vector<float>& out_values,
                                  int64_t row_index = -1,
                                  std::string* err = nullptr);

// Raw binary vector loader (`dtype`: `"f32"`, `"bf16"`, `"f16"`).
bool load_vector_from_raw_bin(const std::string& file_path,
                              std::string_view dtype_str,
                              size_t dim,
                              uint64_t offset_bytes,
                              std::vector<float>& out_values,
                              std::string* err = nullptr);

// High-level runtime patch engine owning parsed spec, compiled per-layer plan, and CPU hooks.
class RuntimePatchEngine {
public:
    RuntimePatchEngine() = default;

    // Resets to inactive / empty state (0 overhead).
    void clear() noexcept;

    // Load & validate a `"banz-patch-1"` or `"gaudium-patch-1"` JSON file from disk.
    bool load_from_file(const std::string& json_path, std::string* err = nullptr);

    // Load & validate from an in-memory JSON string (relative vector files resolved via `base_dir`).
    bool load_from_json_string(std::string_view json_text,
                               const std::string& base_dir = {},
                               std::string* err = nullptr);

    bool is_loaded() const noexcept { return loaded_; }
    bool has_static_weights() const noexcept { return loaded_ && !spec_.static_weights.empty(); }
    bool has_dynamic_rules() const noexcept { return loaded_ && !spec_.dynamic_rules.empty(); }
    bool is_compiled() const noexcept { return plan_.active; }

    const RuntimePatchSpec&  spec() const noexcept { return spec_; }
    const CompiledPatchPlan& plan() const noexcept { return plan_; }

    // Validate model dimensions fail-closed against `model_match` and all referenced vectors.
    bool validate_for_model(uint32_t hidden_size,
                            uint32_t num_layers,
                            std::string* err = nullptr) const;

    // Compile per-layer dynamic dispatch descriptors + packed BF16/FP32 device tables.
    // If no dynamic rules exist, succeeds with `plan_.active == false` (0.00 ms overhead!).
    bool compile_for_model(uint32_t hidden_size,
                           uint32_t num_layers,
                           std::string* err = nullptr);

    // O(1)-fast static weight match check for `BnzwLoader` streaming hook.
    bool matches_static_weight(std::string_view tensor_name) const noexcept;

    // In-memory static weight projection / addition (ZERO disk mutation; call before PDMA H2D!).
    bool apply_static_weight(const StaticWeightView& view,
                             StaticPatchStats* out_stats = nullptr,
                             std::string* err = nullptr) const;

    bool apply_static_weight_bf16(std::string_view tensor_name,
                                  uint16_t* data,
                                  size_t rows,
                                  size_t cols,
                                  size_t row_offset = 0u,
                                  size_t global_rows = 0u,
                                  StaticPatchStats* out_stats = nullptr,
                                  std::string* err = nullptr) const;

    bool apply_static_weight_fp8(std::string_view tensor_name,
                                 uint8_t* data,
                                 size_t rows,
                                 size_t cols,
                                 ScaleMode scale_mode,
                                 float* scale_inv,
                                 size_t scale_count,
                                 bool fnuz = false,
                                 size_t row_offset = 0u,
                                 size_t global_rows = 0u,
                                 StaticPatchStats* out_stats = nullptr,
                                 std::string* err = nullptr) const;

    // Returns per-layer dynamic dispatch list (always empty when unloaded -> 0.00 ms).
    const std::vector<CompiledLayerDispatch>& layer_dispatches(uint32_t layer_idx) const noexcept;

    // Builds per-slot `d_slot_gate[B]` float array + 64-bit active bitmask for a compiled rule.
    static SlotGateUpload build_slot_gates(const CompiledLayerDispatch& dispatch,
                                           const std::vector<SlotSteeringInput>& slots);

    // Evaluates one hysteresis probe step (`gt`, `lt`, `gte`) updating `hyst_state` in-place
    // and returning the effective steering strength (`strength` vs `default_strength` or ramp).
    static float evaluate_probe_gate(const CompiledLayerDispatch& dispatch,
                                     float probe_dot,
                                     int32_t& hyst_state) noexcept;

    // Exact CPU reference execution of one compiled dynamic dispatch on `[B, H]` FP32 hidden rows
    // (updating per-slot `hyst_states[slot * total_rules + rule_slot_idx]` in place).
    bool apply_dynamic_dispatch_cpu_f32(const CompiledLayerDispatch& dispatch,
                                        float* hidden_bh,
                                        size_t batch_size,
                                        const std::vector<SlotSteeringInput>& slots,
                                        std::vector<int32_t>& hyst_states,
                                        std::string* err = nullptr) const;

private:
    bool                             loaded_ = false;
    RuntimePatchSpec                 spec_{};
    CompiledPatchPlan                plan_{};
    std::unordered_set<std::string>  exact_static_names_;
    std::vector<size_t>              wildcard_static_rule_indices_;
};

}  // namespace banz::patch
