// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Live StepExecutor & Zero-Bubble ARC Chain Planner.

#include "banz/step_executor.hpp"
#include "banz/speed_levers.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <optional>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace banz {

namespace {

inline uint32_t div_ceil_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (a == 0ull) ? v : ((v + a - 1ull) / a) * a;
}

inline bool starts_with(const std::string& s, const char* prefix) noexcept {
    size_t i = 0u;
    while (prefix[i] != '\0') {
        if (i >= s.size() || s[i] != prefix[i]) {
            return false;
        }
        ++i;
    }
    return true;
}

const char* mme_dtype_tag(::ge::MmeDType dt) noexcept {
    switch (dt) {
        case ::ge::MmeDType::BF16:    return "bf16";
        case ::ge::MmeDType::FP8_143: return "fp8_143";
        case ::ge::MmeDType::FP8_152: return "fp8_152";
        case ::ge::MmeDType::FP16:    return "fp16";
        case ::ge::MmeDType::FP32:    return "fp32";
    }
    return "unknown";
}

double mme_weight_bpp(::ge::MmeDType dt) noexcept {
    switch (dt) {
        case ::ge::MmeDType::FP8_143:
        case ::ge::MmeDType::FP8_152:
            return 1.0;
        case ::ge::MmeDType::BF16:
        case ::ge::MmeDType::FP16:
            return 2.0;
        case ::ge::MmeDType::FP32:
            return 4.0;
    }
    return 2.0;
}

double expert_dtype_bpp(const std::string& dt) noexcept {
    if (dt == "FP4_E2M1" || dt == "MXFP4" || dt == "NVFP4" || starts_with(dt, "INT4")) {
        return 0.5625;
    }
    if (starts_with(dt, "F8_") || starts_with(dt, "FP8")) {
        return 1.015625;
    }
    if (dt == "FP32") {
        return 4.0;
    }
    return 2.0;
}

double kv_dtype_bpp(const std::string& kv_dtype) noexcept {
    if (starts_with(kv_dtype, "int4_symmetric_group32")) {
        return 0.625;
    }
    if (starts_with(kv_dtype, "int4_symmetric_group256")) {
        return 0.515625;
    }
    if (starts_with(kv_dtype, "fp8")) {
        return 1.0;
    }
    return 2.0;
}

bool is_residual_out_role(const std::string& role) noexcept {
    return role == "attn_o_proj" || role == "attn_o_b_proj" || role == "recurrent_out_proj" ||
           role == "ffn_dense_down" || role == "moe_shared_down";
}

// Token mixer output GEMMs, in plan order: one o_proj, or the grouped wo_a then wo_b.
bool is_mixer_out_role(const std::string& role) noexcept {
    return role == "attn_o_proj" || role == "attn_o_a_proj" || role == "attn_o_b_proj" ||
           role == "recurrent_out_proj";
}

// MLA latent norms between the latent projection and wq_b: one joint norm, or (latent_kv) q_norm and kv_norm.
bool is_mixer_mid_norm(const std::string& name) noexcept {
    return name == "mla_latent_norm" || name == "mla_q_norm" || name == "mla_kv_norm";
}

struct ExecHwConstants {
    double mme_fp8_eff_tflops    = 680.0;  // Effective FP8 throughput below 865 TFLOPS peak
    double mme_bf16_eff_tflops   = 340.0;  // Effective BF16 throughput below 432 TFLOPS peak
    double hbm_eff_gbps          = 2150.0; // Effective HBM2E BW below 2.45 TB/s peak
    double sram_eff_gbps         = 6000.0; // Effective on-die SRAM BW
    double tpc_eff_gbps          = 1850.0; // 24-TPC HBM2E streaming BW
    double pcie_h2d_gbps         = 22.0;   // PCIe Gen4 x16 unidirectional H2D
    double tpc_launch_us         = 1.45;
    double tpc_b2b_launch_us     = 0.70;
    double mme_launch_us         = 1.15;
    double mme_b2b_launch_us     = 0.60;
    double pdma_doorbell_us      = 0.60;
    double edma_doorbell_us      = 0.40;
};

double estimate_mme_us(uint32_t m,
                       uint32_t k,
                       uint32_t n,
                       ::ge::MmeDType dt,
                       bool in_sram,
                       bool b2b_no_fence,
                       uint32_t split_k,
                       bool fp8_out,
                       double& out_flops,
                       uint64_t& out_hbm_bytes) noexcept {
    const ExecHwConstants hw{};
    out_flops = 2.0 * static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(n);
    const double w_bytes = static_cast<double>(k) * static_cast<double>(n) * mme_weight_bpp(dt);
    const double in_act_bpp = (dt == ::ge::MmeDType::FP8_143 || dt == ::ge::MmeDType::FP8_152) ? 1.0 : 2.0;
    const double out_act_bpp = fp8_out ? 1.0 : 2.0;
    const double act_bytes =
        static_cast<double>(m) * (static_cast<double>(k) * in_act_bpp +
                                  static_cast<double>(n) * out_act_bpp * static_cast<double>(std::max(1u, split_k)));
    out_hbm_bytes = static_cast<uint64_t>(w_bytes + act_bytes);

    const bool is_fp8 = (dt == ::ge::MmeDType::FP8_143 || dt == ::ge::MmeDType::FP8_152);
    const double peak_tflops = is_fp8 ? hw.mme_fp8_eff_tflops : hw.mme_bf16_eff_tflops;
    const double eff_bw = in_sram ? hw.sram_eff_gbps : hw.hbm_eff_gbps;
    const double comp_us = (out_flops / (peak_tflops * 1e12)) * 1e6;
    const double bw_us   = (static_cast<double>(out_hbm_bytes) / (eff_bw * 1e9)) * 1e6;
    const double launch_us = b2b_no_fence ? hw.mme_b2b_launch_us : hw.mme_launch_us;
    // Split-K improves MME utilization on skinny decode shapes (K >= 4096, M <= 16).
    const double split_k_gain = (split_k == 4u) ? 0.72 : ((split_k == 2u) ? 0.84 : 1.0);
    return std::max(comp_us, bw_us) * split_k_gain + launch_us;
}

double estimate_tpc_op_us(uint64_t hbm_bytes, double min_compute_us, bool b2b_no_fence) noexcept {
    const ExecHwConstants hw{};
    const double bw_us = (static_cast<double>(hbm_bytes) / (hw.tpc_eff_gbps * 1e9)) * 1e6;
    return std::max(bw_us, min_compute_us) + (b2b_no_fence ? hw.tpc_b2b_launch_us : hw.tpc_launch_us);
}

// Disjoint per-lane ARC SOB sync tags:
//   Lane 0 (A) => strictly odd non-zero tags
//   Lane 1 (B) => strictly even non-zero tags
inline uint16_t make_arc_sync_tag(size_t layer_slot, uint8_t lane, uint8_t phase) noexcept {
    const uint32_t base = static_cast<uint32_t>((layer_slot % 4096u) * 4u) +
                          static_cast<uint32_t>((phase & 1u) * 2u);
    const uint32_t tag = base + ((lane & 1u) == 0u ? 1u : 2u);
    return static_cast<uint16_t>(tag);
}

// Computes exact microbatch A/B token split with zero padding (`a + b == total_rows`).
void split_microbatch_ab(uint32_t total_rows, uint32_t& out_a, uint32_t& out_b) noexcept {
    if (total_rows < 2u) {
        out_a = total_rows;
        out_b = 0u;
        return;
    }
    uint32_t half_a = (total_rows + 1u) / 2u;
    if (total_rows >= 64u) {
        half_a = (half_a / 16u) * 16u;
        if (half_a < 16u) {
            half_a = 16u;
        }
        if (half_a >= total_rows) {
            half_a = total_rows / 2u;
        }
    }
    out_a = half_a;
    out_b = total_rows - half_a;
}

struct LaneLayerBuckets {
    std::vector<OpDispatchRecord> pre_mixer_tpc;
    std::vector<OpDispatchRecord> mixer_in_mme;
    std::vector<OpDispatchRecord> mixer_mid_tpc;
    std::vector<OpDispatchRecord> mixer_mid_mme;
    std::vector<OpDispatchRecord> mixer_core_tpc;
    std::vector<OpDispatchRecord> mixer_out_mme;
    std::vector<OpDispatchRecord> post_mixer_ar_tpc;
    std::vector<OpDispatchRecord> ffn_router_tpc;
    std::vector<OpDispatchRecord> ffn_up_mme;
    std::vector<OpDispatchRecord> ffn_act_tpc;
    std::vector<OpDispatchRecord> ffn_down_mme;
    std::vector<OpDispatchRecord> post_ffn_ar_tpc;
};

void append_bucket(std::vector<OpDispatchRecord>& dst, std::vector<OpDispatchRecord>& src) {
    for (auto& rec : src) {
        dst.push_back(std::move(rec));
    }
    src.clear();
}

// Every bucket in the layer order above, emptied into `dst`: a node-order lowering drains them after each node.
void drain_buckets(LaneLayerBuckets& b, std::vector<OpDispatchRecord>& dst) {
    for (auto* v : {&b.pre_mixer_tpc, &b.mixer_in_mme, &b.mixer_mid_tpc, &b.mixer_mid_mme, &b.mixer_core_tpc,
                    &b.mixer_out_mme, &b.post_mixer_ar_tpc, &b.ffn_router_tpc, &b.ffn_up_mme, &b.ffn_act_tpc,
                    &b.ffn_down_mme, &b.post_ffn_ar_tpc}) {
        append_bucket(dst, *v);
    }
}

// One TPC launch of an OpRope, OpActQuant, OpCompressor, OpKvWrite or OpIndexer node: its kernel, work units, HBM bytes (each
// BF16 value read and written once; the pool reads kv and score, writes both tails and reads a group's rows; the KV
// write copies each row once, no arithmetic) and FLOPs.
struct TpcPassCost {
    std::string kernel;
    uint32_t    work_units = 1u;
    uint64_t    hbm_bytes  = 0u;
    double      flops      = 0.0;
};

TpcPassCost tpc_pass_cost(const ::ge::LayerOpNode& node, uint32_t rows) {
    if (const auto* rp = std::get_if<::ge::OpRopePayload>(&node.payload)) {
        const uint64_t values = static_cast<uint64_t>(rows) * rp->heads_local * rp->head_dim;
        return {rp->kernel_name, rows * std::max(1u, rp->heads_local), values * 4ull,
                static_cast<double>(rows) * rp->heads_local * rp->rope_dim * 3.0};
    }
    if (const auto* cp = std::get_if<::ge::OpCompressorPayload>(&node.payload)) { // a member per 128 values of a row
        const uint64_t values = static_cast<uint64_t>(rows) * cp->width;
        return {cp->kernel_name, rows * std::max(1u, cp->width / 128u), values * 4ull * (4ull + 2ull * cp->ratio),
                static_cast<double>(values) * cp->ratio * 6.0};
    }
    if (const auto* kp = std::get_if<::ge::OpKvWritePayload>(&node.payload)) { // a member per 128 values of a row
        const uint64_t values = static_cast<uint64_t>(rows) * kp->width;
        return {kp->kernel_name, rows * std::max(1u, kp->width / 128u), values * 4ull, 0.0};
    }
    if (const auto* ip = std::get_if<::ge::OpIndexerPayload>(&node.payload)) { // the lowering's cost; K1: a member a tile
        const bool score = ip->kernel_name == ::ge::kDsv41IdxScoreKernel;
        return {ip->kernel_name, rows * (score ? std::max(1u, ip->slots / 128u) : 1u), node.hbm_bytes, node.flops};
    }
    const auto&    qp     = std::get<::ge::OpActQuantPayload>(node.payload);
    const uint64_t values = static_cast<uint64_t>(rows) * qp.width * qp.rows_per_token;
    return {qp.kernel_name, rows * std::max(1u, qp.rows_per_token), values * 4ull, static_cast<double>(values) * 4.0};
}

// Where a TPC pass of the attention mixer runs: before its input projection; between that and the attention (the
// latent KV row's RoPE and fake quant, ahead of wq_b); between the attention and the output projection (o's inverse
// RoPE and fake quant); or after the output projection.
std::vector<OpDispatchRecord>& mixer_pass_bucket(LaneLayerBuckets& b, bool seen_mixer_in, bool seen_attention,
                                                 bool past_mixer_out) {
    if (past_mixer_out) return b.post_mixer_ar_tpc;
    if (seen_attention) return b.mixer_core_tpc;
    return seen_mixer_in ? b.mixer_mid_tpc : b.pre_mixer_tpc;
}

inline void fnv1a_mix_bytes(uint64_t& h, const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
}

template <typename T>
inline void fnv1a_mix_pod(uint64_t& h, const T& v) noexcept {
    fnv1a_mix_bytes(h, &v, sizeof(T));
}

uint64_t hash_tpc_launch_sig(const ::ge::TpcLaunchParams& p) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t tag = 1u;
    fnv1a_mix_pod(h, tag);
    fnv1a_mix_pod(h, p.kernel_text_hbm_va);
    fnv1a_mix_pod(h, p.small_vlm);
    fnv1a_mix_pod(h, p.wr_rate_limit_rst_token);
    fnv1a_mix_pod(h, p.rd_rate_limit_rst_token);
    fnv1a_mix_pod(h, p.code_hash);
    fnv1a_mix_bytes(h, p.base_cord, sizeof(p.base_cord));
    fnv1a_mix_bytes(h, p.grid_size, sizeof(p.grid_size));
    fnv1a_mix_bytes(h, p.box_size, sizeof(p.box_size));
    const size_t n_srfs = p.srfs.size();
    fnv1a_mix_pod(h, n_srfs);
    if (!p.srfs.empty()) {
        fnv1a_mix_bytes(h, p.srfs.data(), p.srfs.size() * sizeof(uint32_t));
    }
    const size_t n_tensors = p.tensors.size();
    fnv1a_mix_pod(h, n_tensors);
    if (!p.tensors.empty()) {
        fnv1a_mix_bytes(h, p.tensors.data(), p.tensors.size() * sizeof(::ge::BlockTpcTensor));
    }
    return h;
}

uint64_t hash_mme_launch_sig(const ::ge::MmeDescriptorTemplate& tmpl,
                             bool rmw_fused,
                             uint64_t addr_a,
                             uint64_t addr_b,
                             uint64_t addr_c) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t tag = 2u;
    fnv1a_mix_pod(h, tag);
    fnv1a_mix_pod(h, tmpl.key.m);
    fnv1a_mix_pod(h, tmpl.key.k);
    fnv1a_mix_pod(h, tmpl.key.n);
    fnv1a_mix_pod(h, tmpl.key.dtype);
    fnv1a_mix_pod(h, tmpl.key.trans_a);
    fnv1a_mix_pod(h, tmpl.key.trans_b);
    fnv1a_mix_pod(h, rmw_fused);
    fnv1a_mix_pod(h, addr_a);
    fnv1a_mix_pod(h, addr_b);
    fnv1a_mix_pod(h, addr_c);
    fnv1a_mix_bytes(h, tmpl.dwords.data(), tmpl.dwords.size() * sizeof(uint32_t));
    const size_t n_descs = tmpl.descs.size();
    fnv1a_mix_pod(h, n_descs);
    return h;
}

// ============================================================================
// 64-Lever Awareness, Adaptive CurveK, Prefix Skip & PreparedChain Registry
// (kept strictly internal to step_executor.cpp to preserve step_executor.hpp ABI)
// ============================================================================

inline constexpr uint32_t kKvBlockGrainTokens = 128u;
inline constexpr uint32_t kRecurrentStateCheckpointGrainTokens = 4096u;

inline uint32_t classify_context_regime_idx(uint32_t ctx_len) noexcept {
    if (ctx_len <= 4096u) {
        return 0u; // Short
    }
    if (ctx_len <= 32768u) {
        return 1u; // Medium
    }
    return 2u; // Long
}

inline uint32_t quantize_batch_bucket(uint32_t active_seqs) noexcept {
    if (active_seqs <= 2u) return 2u;
    if (active_seqs <= 4u) return 4u;
    if (active_seqs <= 8u) return 8u;
    if (active_seqs <= 16u) return 16u;
    if (active_seqs <= 32u) return 32u;
    return 64u;
}

inline uint32_t tp_tier_burst_max_c(uint32_t world_size) noexcept {
    switch (world_size) {
        case 1u: return 8u;
        case 2u: return 12u;
        case 4u: return 16u;
        case 8u: return 32u;
        default: return 16u;
    }
}

struct OnlineCurveKBucket {
    double   ema_accept  = 0.0;
    double   ema_step_ms = 0.0;
    uint64_t samples     = 0ull;
};

struct PreparedChainCacheEntry {
    ::ge::PreparedChain chain{};
    uint64_t            signature = 0ull;
    uint32_t            seg_len   = 0u;
    LaunchPort*         owner = nullptr;
    // What the last full check of the segment saw (LiveDispatch::chain_fits): a later step under the same nonzero
    // bind key, plan, record pass, registry reload and icache mode launches the chain without building it again.
    uint64_t            bind_key       = 0ull;
    uint64_t            plan_key       = 0ull;
    uint64_t            plan_epoch     = 0ull;
    uint64_t            registry_epoch = 0ull;
    bool                cold_icache    = false;
    bool                spilled_from_slab = false;
    // Least recently used first out (step_executor.hpp chain_evictions): the chain tick of its last launch, and the
    // card it was prepared on (the port's own address for a port without one), shared by every executor of that card.
    std::atomic<uint64_t> last_use{0ull};
    const void*         device         = nullptr;

    ~PreparedChainCacheEntry() {
        if (owner != nullptr) {
            owner->free_prepared_chain(chain);
        }
    }
};

struct StepExecAuxState {
    bool        has_explicit_levers  = false;
    SpeedLevers explicit_levers{};
    uint32_t    cached_prefix_tokens = 0u;
    double      curve_k_alpha        = 0.35;
    std::unordered_map<uint64_t, OnlineCurveKBucket> curve_k_stats;
    std::unordered_map<uint64_t, std::shared_ptr<PreparedChainCacheEntry>> chain_cache;
    uint64_t    chain_kernel_epoch   = 0ull;
    uint64_t    last_chain_launches  = 0ull;
    uint32_t    last_prefix_skipped  = 0u;
    uint32_t    last_selected_k      = 0u;
};

inline uint64_t make_curve_k_key(uint32_t active_seqs, uint32_t ctx_len, uint32_t k) noexcept {
    const uint64_t bb = static_cast<uint64_t>(quantize_batch_bucket(active_seqs));
    const uint64_t rg = static_cast<uint64_t>(classify_context_regime_idx(ctx_len));
    return (bb << 40u) | (rg << 32u) | static_cast<uint64_t>(k);
}

std::shared_mutex& aux_state_mutex() noexcept {
    static std::shared_mutex m;
    return m;
}

std::unordered_map<const StepExecutor*, StepExecAuxState>& aux_state_map() {
    static std::unordered_map<const StepExecutor*, StepExecAuxState> map;
    return map;
}

bool graph_has_recurrent_layers(const CompiledModelGraph& graph) noexcept {
    for (const auto& lp : graph.layers()) {
        for (const auto& node : lp.ops) {
            if (node.kind == ::ge::LayerOpKind::OpRecurrent) {
                return true;
            }
        }
    }
    return false;
}

uint32_t align_prefix_skip_tokens(uint32_t raw_cached, bool has_recurrent) noexcept {
    const uint32_t grain = has_recurrent ? kRecurrentStateCheckpointGrainTokens : kKvBlockGrainTokens;
    return (raw_cached / grain) * grain;
}

bool read_env_prefix_cached_tokens(uint32_t& out_tokens) noexcept {
    const char* raw = std::getenv("BANZ_PREFIX_CACHED_TOKENS");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(raw, &end, 10);
    if (end == raw || (end != nullptr && *end != '\0')) {
        return false;
    }
    out_tokens = static_cast<uint32_t>(std::min<unsigned long>(
        parsed, static_cast<unsigned long>(std::numeric_limits<uint32_t>::max())));
    return true;
}

bool resolve_effective_levers(const StepExecutor* self,
                              const ::ge::ModelGraphSpec& spec,
                              const StepExecConfig& cfg,
                              SpeedLevers& out,
                              std::string& err_out) {
    bool used_explicit = false;
    {
        std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
        auto& map = aux_state_map();
        if (auto it = map.find(self); it != map.end() && it->second.has_explicit_levers) {
            out = it->second.explicit_levers;
            used_explicit = true;
        }
    }
    if (!used_explicit) {
        out = SpeedLevers{};
        out.model_id = spec.model_id;
        // Reflect caller StepExecConfig booleans while preserving Default provenance.
        out.b2b_no_fence          = cfg.enable_b2b_no_fence;
        out.mme_rmw_bf16_add      = cfg.enable_mme_rmw_residual;
        out.dense_fp8_143         = cfg.enable_mme_fp8_out;
        out.ple_host_pdma_overlap = cfg.enable_engram_async_prefetch;
        out.pdma_tx_bf16_add      = cfg.enable_pdma_h2d_residual_fusion;
        const LeverResult env_res = out.apply_process_env(LeverApplyOptions::permissive());
        if (!env_res.ok()) {
            err_out = "SpeedLevers env override rejected: " + env_res.error;
            return false;
        }
    } else if (out.model_id.empty()) {
        out.model_id = spec.model_id;
    }

    const LeverResult val = out.validate(LeverApplyOptions::permissive());
    if (!val.ok()) {
        err_out = "SpeedLevers validation failed: " + val.error;
        return false;
    }
    if (out.dynamic_edma_wd_ctxt) {
        err_out = "SpeedLevers: dynamic_edma_wd_ctxt is HwFaultGated on Gaudi 2";
        return false;
    }
    if (out.enforce_4bit_kv_policy && !spec.kv_cache.dtype.empty()) {
        const LeverResult kv_res = check_kv_dtype_policy(spec.kv_cache.dtype, true);
        if (!kv_res.ok()) {
            err_out = "SpeedLevers 4-bit KV policy violation for spec '" + spec.model_id +
                      "': " + kv_res.error;
            return false;
        }
    }
    if (out.splitkv_int4_inline &&
        out.sources[static_cast<size_t>(LeverId::SplitkvInt4Inline)] != LeverSource::Default &&
        out.kv_mode == KvMode::Pure3Bit) {
        err_out = "SpeedLevers: splitkv_int4_inline requires kv_mode=int4 or fwht_int4 (got pure3bit)";
        return false;
    }
    return true;
}

uint32_t recommend_online_curve_k(const StepExecAuxState& st,
                                  uint32_t world_size,
                                  uint32_t active_seqs,
                                  uint32_t ctx_len,
                                  uint32_t max_k,
                                  uint32_t prior_k,
                                  bool& had_observation) noexcept {
    had_observation = false;
    if (active_seqs == 0u || max_k == 0u || active_seqs > tp_tier_burst_max_c(world_size)) {
        return 0u;
    }
    static constexpr uint32_t kCandidates[] = {0u, 1u, 2u, 3u, 4u, 7u, 8u, 15u, 16u};
    double best_tps = -1.0;
    uint32_t best_k = std::min(prior_k, max_k);
    for (uint32_t k : kCandidates) {
        if (k > max_k) {
            continue;
        }
        const auto it = st.curve_k_stats.find(make_curve_k_key(active_seqs, ctx_len, k));
        if (it == st.curve_k_stats.end() || it->second.samples == 0ull || it->second.ema_step_ms <= 0.0) {
            continue;
        }
        had_observation = true;
        const double tps = static_cast<double>(active_seqs) * (1.0 + it->second.ema_accept) * 1000.0 /
                           it->second.ema_step_ms;
        if (std::isfinite(tps) && tps > best_tps) {
            best_tps = tps;
            best_k = k;
        }
    }
    return best_k;
}

inline bool is_chainable_op_kind(StepOpKind kind) noexcept {
    return kind == StepOpKind::TPC || kind == StepOpKind::MTP_VERIFY || kind == StepOpKind::MME;
}

::ge::TpcRowBalance resolve_binned_row_balance(const LaunchPort& port,
                                               const ::ge::TpcLaunchParams& p) noexcept {
    ::ge::TpcRowBalance balance{};
    const ::ge::TpcBinningInfo binning = port.tpc_binning();
    if (!::ge::binning_aware_tpc_env_enabled() || port.chain_num_tpc() != 24u ||
        !binning.has_dcore_asymmetry()) {
        return balance;
    }

    if (p.box_size[0] != 0u && p.box_size[1] != 0u &&
        p.grid_size[2] == 1u && p.grid_size[3] == 1u && p.grid_size[4] == 1u) {
        const uint32_t columns = div_ceil_u32(p.grid_size[0], p.box_size[0]);
        if (columns > 0u && columns < 24u && (24u % columns) == 0u) {
            const uint32_t rows_per_column = 24u / columns;
            if (rows_per_column >= 2u &&
                div_ceil_u32(p.grid_size[1], p.box_size[1]) == rows_per_column &&
                p.grid_size[1] >= 2u * rows_per_column) {
                return ::ge::TpcRowBalance::dcore_balanced(
                    static_cast<uint8_t>(binning.binned_primary_tpc));
            }
        }
    }

    if (p.box_size[0] != 0u && p.grid_size[1] == 1u && p.grid_size[2] == 1u &&
        p.grid_size[3] == 1u && p.grid_size[4] == 1u) {
        const uint32_t boxes = div_ceil_u32(p.grid_size[0], p.box_size[0]);
        if (boxes == 24u && p.grid_size[0] >= 2u * boxes) {
            return ::ge::TpcRowBalance::dcore_balanced_dim0(
                static_cast<uint8_t>(binning.binned_primary_tpc));
        }
    }
    return balance;
}

// Each entry frees its chain through the port that prepared it (PreparedChainCacheEntry::owner).
void free_aux_chains_locked(StepExecAuxState& st) noexcept {
    st.chain_cache.clear();
    st.chain_kernel_epoch = 0ull;
}

// ---- The kept chains, least recently used first out ----

// One tick for every executor's chains (under aux_state_mutex), so the oldest chain on a card is found across them.
std::atomic<uint64_t>& chain_tick_counter() noexcept {
    static std::atomic<uint64_t> tick{0ull};
    return tick;
}

void touch_chain_locked(PreparedChainCacheEntry& entry) noexcept {
    entry.last_use.store(chain_tick_counter().fetch_add(1ull, std::memory_order_relaxed) + 1ull,
                         std::memory_order_relaxed);
}

std::atomic<uint64_t>& chain_eviction_counter() noexcept {
    static std::atomic<uint64_t> count{0ull};
    return count;
}

// Adds `n` evictions; the running count goes to stderr each time it reaches a power of two.
void note_chain_evictions(uint64_t n) noexcept {
    if (n == 0ull) {
        return;
    }
    const uint64_t before = chain_eviction_counter().fetch_add(n, std::memory_order_relaxed);
    const uint64_t after  = before + n;
    uint64_t       mark   = 1ull;
    while (mark <= after / 2ull) {
        mark *= 2ull;
    }
    if (mark > before) {
        std::fprintf(stderr, "[STATS] chain cache: scal_evictions=%llu\n", static_cast<unsigned long long>(after));
    }
}

// The card a port launches on, else the port itself: chains of one device share its chain image room.
const void* port_device(LaunchPort& port) noexcept {
    if (const auto* card_port = dynamic_cast<const DirectScalLaunchPort*>(&port);
        card_port != nullptr && card_port->card() != nullptr) {
        return card_port->card();
    }
    return &port;
}

// Executor `st`'s least recently launched chains while it keeps more than `cap` (0: no cap); `keep` (the chain just
// kept) stays. A chain in flight is only let go here: its async entry frees it after the wait that drains it.
uint64_t trim_to_cap_locked(StepExecAuxState& st, size_t cap, const PreparedChainCacheEntry* keep) {
    uint64_t dropped = 0ull;
    while (cap > 0u && st.chain_cache.size() > cap) {
        auto oldest = st.chain_cache.end();
        for (auto it = st.chain_cache.begin(); it != st.chain_cache.end(); ++it) {
            const bool older = oldest == st.chain_cache.end() || it->second->last_use.load(std::memory_order_relaxed) < oldest->second->last_use.load(std::memory_order_relaxed);
            if (it->second.get() != keep && older) {
                oldest = it;
            }
        }
        if (oldest == st.chain_cache.end()) {
            break;
        }
        st.chain_cache.erase(oldest);
        ++dropped;
    }
    return dropped;
}

struct ChainVictim {
    uint64_t          last_use = 0ull;
    StepExecAuxState* st       = nullptr;
    uint64_t          key      = 0ull;
    uint32_t          tier     = 0u;  // chain_evict_tier of the key's row bucket: the lower goes first
};

// The padded row bucket a chain cache key carries in its top byte (LiveDispatch::segment_key).
uint32_t key_row_bucket(uint64_t key) noexcept {
    return static_cast<uint32_t>(key >> 48u);
}

// Every kept chain on `device` that nothing but its cache holds (no step has it in flight or in hand).
std::vector<ChainVictim> free_chains_on_locked(const void* device) {
    std::vector<ChainVictim> out;
    for (auto& [exec, st] : aux_state_map()) {
        for (const auto& [key, entry] : st.chain_cache) {
            if (entry->device == device && entry.use_count() == 1) {
                out.push_back(ChainVictim{entry->last_use.load(std::memory_order_relaxed), &st, key, chain_evict_tier(key_row_bucket(key))});
            }
        }
    }
    return out;
}

// Only the victims of the lowest tier among `v`: prefill chunk chains go before any decode chain.
void keep_first_tier(std::vector<ChainVictim>& v) {
    if (v.empty()) {
        return;
    }
    const uint32_t first =
        std::min_element(v.begin(), v.end(), [](const ChainVictim& a, const ChainVictim& b) { return a.tier < b.tier; })
            ->tier;
    std::erase_if(v, [first](const ChainVictim& c) { return c.tier != first; });
}

// Every chain kept by every executor, for the [STATS] line.
size_t kept_chains_locked() {
    size_t n = 0u;
    for (const auto& [exec, st] : aux_state_map()) {
        n += st.chain_cache.size();
    }
    return n;
}

std::atomic<uint64_t>& chain_prepare_counter() noexcept {
    static std::atomic<uint64_t> count{0ull};
    return count;
}

std::atomic<uint64_t>& chain_host_spill_counter() noexcept {
    static std::atomic<uint64_t> count{0ull};
    return count;
}

void note_chain_host_spills(uint64_t n) noexcept {
    if (n == 0ull) {
        return;
    }
    const uint64_t before = chain_host_spill_counter().fetch_add(n, std::memory_order_relaxed);
    const uint64_t after  = before + n;
    uint64_t       mark   = 1ull;
    while (mark <= after / 2ull) {
        mark *= 2ull;
    }
    if (mark > before) {
        std::fprintf(stderr, "[STATS] chain cache: host_spills=%llu\n", static_cast<unsigned long long>(after));
    }
}

// Counts images of a newly prepared chain that spilled outside an active HBM chain slab (e.g. to host_shared
// when BANZ_CHAIN_HOST_SPILL=1). Returns 0 when no chain slab is reserved or every image stayed in the slab.
uint64_t count_chain_slab_spills(const LaunchPort& port, const ::ge::PreparedChain& ch) noexcept {
    const auto* card_port = dynamic_cast<const DirectScalLaunchPort*>(&port);
    if (card_port == nullptr || card_port->card() == nullptr) {
        return 0ull;
    }
    if (card_port->card()->chain_slab_stats().slab_bytes == 0ULL) {
        return 0ull;
    }
    uint64_t spills = 0ull;
    if (ch.has_tpc() && !ch.tpc_slab_block.valid() && ch.tpc_scal_buf != nullptr) {
        spills += 1ull;
    }
    if (ch.has_mme() && !ch.mme_slab_block.valid() && ch.mme_scal_buf != nullptr) {
        spills += 1ull;
    }
    return spills;
}

// One more chain prepared; at 1, 2, 4, 8 ... prepares stderr gets the count and the chains every executor keeps.
void note_chain_prepared() {
    const uint64_t n = chain_prepare_counter().fetch_add(1ull, std::memory_order_relaxed) + 1ull;
    if (!std::has_single_bit(n)) {
        return;
    }
    size_t kept = 0u;
    {
        std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
        kept = kept_chains_locked();
    }
    std::fprintf(stderr, "[STATS] chain cache: prepared=%llu kept=%zu scal_evictions=%llu host_spills=%llu\n",
                 static_cast<unsigned long long>(n), kept,
                 static_cast<unsigned long long>(chain_eviction_counter().load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(chain_host_spill_counter().load(std::memory_order_relaxed)));
}

// The least recently launched chains on `device` nothing holds, of the lowest eviction tier present
// (chain_evict_tier), a sixteenth of them and at least one, freed now through `port` (a port of the same card: another
// executor's own port may be detached between its steps); how many.
uint64_t free_oldest_chains_locked(const void* device, LaunchPort& port) {
    std::vector<ChainVictim> victims = free_chains_on_locked(device);
    keep_first_tier(victims);
    if (victims.empty()) {
        return 0ull;
    }
    const size_t n = std::max<size_t>(1u, victims.size() / 16u);
    std::nth_element(victims.begin(), victims.begin() + static_cast<std::ptrdiff_t>(n - 1u), victims.end(),
                     [](const ChainVictim& a, const ChainVictim& b) { return a.last_use < b.last_use; });
    for (size_t i = 0; i < n; ++i) {
        const auto it = victims[i].st->chain_cache.find(victims[i].key);
        it->second->owner = &port;
        victims[i].st->chain_cache.erase(it);
    }
    return n;
}

} // namespace

// Clean internal extension hooks exported in `namespace banz` for generic 1-file JSON model
// plugins and integration tests (preserves `step_executor.hpp` ABI unchanged).
bool step_executor_resolve_levers(const StepExecutor& exec,
                                  SpeedLevers& out_levers,
                                  std::string* err_out) {
    if (!exec.graph().compiled()) {
        if (err_out) *err_out = "StepExecutor: LayerGraph is not compiled";
        return false;
    }
    std::string err;
    if (!resolve_effective_levers(&exec, exec.graph().spec(), exec.config(), out_levers, err)) {
        if (err_out) *err_out = std::move(err);
        return false;
    }
    return true;
}

bool step_executor_set_levers(const StepExecutor& exec,
                              const SpeedLevers& levers,
                              std::string* err_out) {
    const LeverResult val = levers.validate(LeverApplyOptions::permissive());
    if (!val.ok()) {
        if (err_out) *err_out = val.error;
        return false;
    }
    if (levers.dynamic_edma_wd_ctxt) {
        if (err_out) *err_out = "dynamic_edma_wd_ctxt is HwFaultGated on Gaudi 2";
        return false;
    }
    if (exec.graph().compiled() && levers.enforce_4bit_kv_policy &&
        !exec.graph().spec().kv_cache.dtype.empty()) {
        const LeverResult kv = check_kv_dtype_policy(exec.graph().spec().kv_cache.dtype, true);
        if (!kv.ok()) {
            if (err_out) *err_out = kv.error;
            return false;
        }
    }
    if (levers.splitkv_int4_inline &&
        levers.sources[static_cast<size_t>(LeverId::SplitkvInt4Inline)] != LeverSource::Default &&
        levers.kv_mode == KvMode::Pure3Bit) {
        if (err_out) *err_out = "splitkv_int4_inline requires kv_mode=int4 or fwht_int4";
        return false;
    }
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    auto& st = aux_state_map()[&exec];
    st.explicit_levers = levers;
    st.has_explicit_levers = true;
    return true;
}

void step_executor_clear_levers(const StepExecutor& exec) {
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    if (auto it = aux_state_map().find(&exec); it != aux_state_map().end()) {
        it->second.has_explicit_levers = false;
        it->second.explicit_levers = SpeedLevers{};
    }
}

uint32_t step_executor_set_prefix_skip_tokens(const StepExecutor& exec, uint32_t raw_cached_tokens) {
    const bool has_rec = exec.graph().compiled() && graph_has_recurrent_layers(exec.graph());
    const uint32_t aligned = align_prefix_skip_tokens(raw_cached_tokens, has_rec);
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    aux_state_map()[&exec].cached_prefix_tokens = aligned;
    return aligned;
}

void step_executor_observe_curve_k(const StepExecutor& exec,
                                   uint32_t active_seqs,
                                   uint32_t context_len,
                                   uint32_t k,
                                   double mean_accepted_drafts,
                                   double step_ms) {
    if (active_seqs == 0u || !std::isfinite(step_ms) || step_ms <= 0.0 ||
        !std::isfinite(mean_accepted_drafts)) {
        return;
    }
    const double clamped_acc = std::clamp(mean_accepted_drafts, 0.0, static_cast<double>(k));
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    auto& st = aux_state_map()[&exec];
    auto& bucket = st.curve_k_stats[make_curve_k_key(active_seqs, context_len, k)];
    if (bucket.samples == 0ull) {
        bucket.ema_accept = clamped_acc;
        bucket.ema_step_ms = step_ms;
    } else {
        const double a = st.curve_k_alpha;
        bucket.ema_accept = a * clamped_acc + (1.0 - a) * bucket.ema_accept;
        bucket.ema_step_ms = a * step_ms + (1.0 - a) * bucket.ema_step_ms;
    }
    bucket.samples += 1ull;
}

uint32_t step_executor_recommend_curve_k(const StepExecutor& exec,
                                         uint32_t active_seqs,
                                         uint32_t context_len,
                                         uint32_t max_k,
                                         uint32_t prior_k) {
    const uint32_t ws = (exec.config().world_size > 0u)
                            ? exec.config().world_size
                            : (exec.graph().compiled() ? exec.graph().world_size() : 1u);
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    auto& map = aux_state_map();
    const auto it = map.find(&exec);
    if (it == map.end()) {
        return (active_seqs > tp_tier_burst_max_c(ws)) ? 0u : std::min(prior_k, max_k);
    }
    bool had_obs = false;
    return recommend_online_curve_k(it->second, ws, active_seqs, context_len, max_k, prior_k, had_obs);
}

uint32_t step_executor_last_prefix_skipped(const StepExecutor& exec) {
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    const auto& map = aux_state_map();
    const auto it = map.find(&exec);
    return (it == map.end()) ? 0u : it->second.last_prefix_skipped;
}

uint64_t step_executor_last_chain_launches(const StepExecutor& exec) {
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    const auto& map = aux_state_map();
    const auto it = map.find(&exec);
    return (it == map.end()) ? 0ull : it->second.last_chain_launches;
}

size_t step_executor_lever_count() noexcept {
    return kSpeedLeverCount;
}

// ============================================================================
// String Formatters & Trace Query Helpers
// ============================================================================

const char* step_op_kind_name(StepOpKind kind) noexcept {
    switch (kind) {
        case StepOpKind::TPC:           return "TPC";
        case StepOpKind::MME:           return "MME";
        case StepOpKind::EDMA_SRAM:     return "EDMA_SRAM";
        case StepOpKind::PDMA_ENGRAM:   return "PDMA_ENGRAM";
        case StepOpKind::ALLREDUCE_SHM: return "ALLREDUCE_SHM";
        case StepOpKind::ALLREDUCE_NIC: return "ALLREDUCE_NIC";
        case StepOpKind::MTP_VERIFY:    return "MTP_VERIFY";
    }
    return "UNKNOWN";
}

const char* step_batch_mode_name(StepBatchMode mode) noexcept {
    switch (mode) {
        case StepBatchMode::PureDecode:     return "PureDecode";
        case StepBatchMode::PurePrefill:    return "PurePrefill";
        case StepBatchMode::MixedPiggyback: return "MixedPiggyback";
    }
    return "UnknownBatchMode";
}

uint32_t StepExecTrace::count_ops(StepOpKind kind) const noexcept {
    uint32_t n = 0u;
    for (const auto& op : ops) {
        if (op.op_kind == kind) {
            ++n;
        }
    }
    return n;
}

uint32_t StepExecTrace::count_lane_ops(uint8_t lane) const noexcept {
    uint32_t n = 0u;
    for (const auto& op : ops) {
        if (op.microbatch_lane == lane) {
            ++n;
        }
    }
    return n;
}

uint32_t StepExecTrace::count_rmw_fused() const noexcept {
    uint32_t n = 0u;
    for (const auto& op : ops) {
        if (op.rmw_fused) {
            ++n;
        }
    }
    return n;
}

uint32_t StepExecTrace::count_split_k_ops() const noexcept {
    uint32_t n = 0u;
    for (const auto& op : ops) {
        if (op.op_kind == StepOpKind::MME && op.split_k > 1u) {
            ++n;
        }
    }
    return n;
}

bool StepExecTrace::all_tpc_grids_aligned_24() const noexcept {
    for (const auto& op : ops) {
        if (op.op_kind == StepOpKind::TPC || op.op_kind == StepOpKind::MTP_VERIFY) {
            if (op.tpc_grid_x == 0u) {
                return false;
            }
            if (op.tpc_grid_x > kGaudi2TpcCount && (op.tpc_grid_x % kGaudi2TpcCount) != 0u) {
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// StepExecutor Implementation
// ============================================================================

StepExecutor::StepExecutor(const CompiledModelGraph& graph,
                           const MmeCache& mme_cache,
                           const TpcKernelRegistry& tpc_registry,
                           SramArena& sram_arena,
                           const StepExecConfig& config,
                           DirectScalCard* card,
                           AbortCoordinator* abort_coord)
    : graph_(graph),
      mme_cache_(mme_cache),
      tpc_registry_(tpc_registry),
      sram_arena_(sram_arena),
      config_(config),
      card_(card),
      card_port_(card),
      abort_coord_(abort_coord) {
    HybridAllReducePolicy ar_pol{};
    ar_pol.shm_max_bytes_per_rank        = config_.shm_max_bytes_per_rank;
    ar_pol.enable_split_half             = true;
    ar_pol.enable_pdma_h2d_residual_fusion = config_.enable_pdma_h2d_residual_fusion;
    ar_pol.enable_parallel_rank_slicing  = true;
    ar_pol.enable_nic_wide_accumulation  = true;
    hybrid_ar_.set_policy(ar_pol);
    sync_abort_binding();
}

StepExecutor::~StepExecutor() {
    if (live_port() != nullptr) {
        clear_prepared_cache();
    } else {
        forget_prepared_cache();  // the card that prepared them is detached and may be gone
    }
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    aux_state_map().erase(this);
}

void StepExecutor::clear_prepared_cache() const noexcept {
    if (LaunchPort* port = live_port(); port != nullptr) {
        for (auto& kv : prepared_cache_) {
            port->free_prepared_launch(kv.second.launch);
        }
    }
    prepared_cache_.clear();
    cached_kernel_epoch_ = 0ull;
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    auto& map = aux_state_map();
    if (auto it = map.find(this); it != map.end()) {
        free_aux_chains_locked(it->second);
    }
}

size_t StepExecutor::kept_chain_count() const noexcept {
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    const auto&                 map = aux_state_map();
    const auto                  it  = map.find(this);
    return it == map.end() ? 0u : it->second.chain_cache.size();
}

LaunchPort* StepExecutor::live_port() const noexcept {
    if (injected_port_ != nullptr) {
        return injected_port_;
    }
    return card_ != nullptr ? &card_port_ : nullptr;
}

void StepExecutor::sync_abort_binding() const noexcept {
    if (LaunchPort* port = live_port(); port != nullptr) {
        if (abort_coord_ != nullptr) {
            port->set_abort(abort_coord_, abort_coord_->current_epoch());
        } else {
            port->set_abort(nullptr, 0ull);
        }
    }
}

// What was prepared outlives a detach (nullptr) and comes back with the card that prepared it: the 1214 session sets
// its card around every step, and freeing there threw every prepared launch and chain away each step. A different
// card drops them: freed through the attached card, else forgotten (the card that prepared them may be gone).
void StepExecutor::set_card(DirectScalCard* card) noexcept {
    if (card != card_) {
        if (card != nullptr && prepared_card_ != nullptr && card != prepared_card_) {
            if (card_ != nullptr) {
                clear_prepared_cache();
            } else {
                forget_prepared_cache();
            }
            kept_binds_.clear();  // another card's kernel text addresses
        }
        if (card != nullptr) {
            prepared_card_ = card;
        }
        card_ = card;
        card_port_.reset(card);
    }
    sync_abort_binding();
}

void StepExecutor::forget_prepared_cache() const noexcept {
    prepared_cache_.clear();
    cached_kernel_epoch_ = 0ull;
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    auto& map = aux_state_map();
    if (auto it = map.find(this); it != map.end()) {
        for (auto& entry : it->second.chain_cache) {
            entry.second->owner = nullptr;  // never freed through a port whose card is gone
        }
        free_aux_chains_locked(it->second);
    }
}

void StepExecutor::set_prepared_launches(bool on) noexcept {
    if (config_.use_prepared_launches == on) {
        return;
    }
    clear_prepared_cache();
    config_.use_prepared_launches = on;
}

void StepExecutor::set_reuse_step_plan(bool on) noexcept {
    config_.reuse_step_plan = on;
    if (!on) {
        plan_cache_.clear();
    }
}

namespace {

// Every StepRequest field a compiled plan depends on; the step id and the abort epoch are not among them.
uint64_t step_request_key(const StepRequest& r) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (const uint32_t v : {r.decode_rows, r.prefill_chunk_tokens, r.remaining_prefill_tokens, r.max_ridge_tokens,
                             r.active_context_len, r.max_concurrent_seqs, r.num_draft_k, r.max_layers_override}) {
        fnv1a_mix_pod(h, v);
    }
    for (const bool b : {r.enable_mtp_verify, r.allow_dual_step_ab, r.force_dual_step_ab}) {
        fnv1a_mix_pod(h, b);
    }
    return h;
}

// Plans kept for reuse: a few buckets times a prefill and a decode shape, then the oldest are dropped together.
constexpr size_t kMaxReusedPlans = kPaddedRowBuckets.size() * 2u;

std::atomic<uint64_t>& fallback_counter() noexcept {
    static std::atomic<uint64_t> count{0ull};
    return count;
}

} // namespace

size_t StepExecutor::kept_tpc_binding_count() const noexcept {
    size_t n = 0u;
    for (const auto& kv : kept_binds_) {
        n += kv.second.count;
    }
    return n;
}

const StepExecTrace* StepExecutor::plan_ref(const StepRequest& req, StepExecTrace& scratch, ReadyStamp** stamp) const {
    *stamp = nullptr;
    if (!config_.reuse_step_plan) {
        scratch = compile_step_plan(req);
        return &scratch;
    }
    const uint64_t key = step_request_key(req);
    auto           it  = plan_cache_.find(key);
    if (it == plan_cache_.end()) {
        StepExecTrace fresh = compile_step_plan(req);
        if (!fresh.ok) {
            scratch = std::move(fresh);
            return &scratch;
        }
        if (plan_cache_.size() >= kMaxReusedPlans) {
            plan_cache_.clear();
        }
        it = plan_cache_.emplace(key, KeptPlan{std::move(fresh), ReadyStamp{}}).first;
    }
    *stamp = &it->second.ready;
    return &it->second.trace;
}

uint32_t padded_row_bucket(uint32_t rows) noexcept {
    for (const uint32_t b : kPaddedRowBuckets) {
        if (rows <= b) {
            return rows == 0u ? 0u : b;
        }
    }
    return rows;
}

uint64_t fallback_count() noexcept {
    return fallback_counter().load(std::memory_order_relaxed);
}

void note_fallback(const char* site, const std::string& why) noexcept {
    const uint64_t n = fallback_counter().fetch_add(1ull, std::memory_order_relaxed) + 1ull;
    static std::mutex                      mu;
    static std::unordered_set<std::string> warned;
    const std::lock_guard<std::mutex>      lock(mu);
    try {
        if (site != nullptr && warned.insert(site).second) {
            std::fprintf(stderr, "[WARN] fallback %s: %s (fallback_count %llu)\n", site, why.c_str(),
                         static_cast<unsigned long long>(n));
        }
    } catch (const std::exception&) {
        // The count above is what a harness asserts; a lost warning line is all an allocation failure costs.
    }
}

uint64_t chain_evictions() noexcept {
    return chain_eviction_counter().load(std::memory_order_relaxed);
}

uint64_t chain_prepares() noexcept {
    return chain_prepare_counter().load(std::memory_order_relaxed);
}

uint64_t chain_host_spill_count() noexcept {
    return chain_host_spill_counter().load(std::memory_order_relaxed);
}

uint32_t chain_evict_tier(uint32_t row_bucket) noexcept {
    return row_bucket >= kChainEvictFirstRows ? 0u : 1u;
}

uint32_t chain_cache_cap() noexcept {
    const char* raw = std::getenv("BANZ_CHAIN_CACHE_CAP");
    if (raw == nullptr || raw[0] == '\0') {
        return 0u;
    }
    const size_t len = std::strlen(raw);
    if (std::strspn(raw, "0123456789") != len || len > 9u) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            std::fprintf(stderr, "[WARN] BANZ_CHAIN_CACHE_CAP=%s is not a whole chain count; the chain cache has no cap\n",
                         raw);
        }
        return 0u;
    }
    return static_cast<uint32_t>(std::strtoul(raw, nullptr, 10));
}

bool chain_out_of_room(const std::string& err) noexcept {
    return err.find("scal_allocate_buffer(PreparedChain)") != std::string::npos;
}

bool chain_delta_compaction() noexcept {
    const char* raw = std::getenv("BANZ_CHAIN_DELTA_COMPACTION");
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

bool step_zero_drain_replace() noexcept {
    const char* raw = std::getenv("BANZ_STEP_ZERO_DRAIN_REPLACE");
    return raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") != 0;
}

bool dual_step_active(uint32_t active_batch, bool env_on) noexcept {
    return env_on && active_batch >= 2u;
}

void apply_dual_step_gate(StepRequest& req, uint32_t active_batch) noexcept {
    const char* env    = std::getenv("BANZ_DSV41_DUAL_STEP");
    const bool  on     = dual_step_active(active_batch, env != nullptr && std::strcmp(env, "1") == 0);
    req.allow_dual_step_ab = on;
    req.force_dual_step_ab = on;
}

void StepExecutor::set_launch_port(LaunchPort* port) noexcept {
    if (port != injected_port_) {
        clear_prepared_cache();
        kept_binds_.clear();
        injected_port_ = port;
    }
    sync_abort_binding();
}

void StepExecutor::set_abort_coordinator(AbortCoordinator* coord) noexcept {
    abort_coord_ = coord;
    sync_abort_binding();
}

uint32_t StepExecutor::compute_aligned_tpc_grid(uint32_t raw_work_units) noexcept {
    if (raw_work_units == 0u) {
        return 0u;
    }
    return DualStepPlanner::align_tpc_grid_24(raw_work_units);
}

bool StepExecutor::bind_tpc_launch(const OpDispatchRecord& op, const LiveStepBuffers& bufs,
                                   ::ge::TpcLaunchParams& params, std::string* err) {
    if (!bufs.tpc_params_cb) {
        if (err != nullptr) {
            *err = "no kernel binder: set LiveStepBuffers::tpc_params_cb";
        }
        return false;
    }
    if (!bufs.tpc_params_cb(op, params, err)) {
        return false;
    }
    if (!bufs.tpc_params_exact_grid) {
        params.grid_size[0] = compute_aligned_tpc_grid(std::max(1u, params.grid_size[0]));
    }
    return true;
}

std::string StepExecutor::format_mme_shape_name(const ::ge::MmeShapeKey& key) {
    std::ostringstream oss;
    oss << "m" << key.m << "_k" << key.k << "_n" << key.n << "_" << mme_dtype_tag(key.dtype);
    if (key.a_strided()) {
        oss << "_ap" << key.a_pitch();
    }
    if (key.c_strided()) {
        oss << "_cp" << key.c_pitch();
    }
    return oss.str();
}

namespace {

// Sequential dispatch indices and the estimated totals of a step's records.
void number_records(StepExecTrace& trace) noexcept {
    trace.total_est_hbm_bytes = 0ull;
    trace.total_est_flops     = 0.0;
    trace.total_est_us        = 0.0;
    for (size_t idx = 0u; idx < trace.ops.size(); ++idx) {
        auto& op        = trace.ops[idx];
        op.dispatch_idx = static_cast<uint32_t>(idx);
        trace.total_est_hbm_bytes += op.est_hbm_bytes;
        trace.total_est_flops += op.est_flops;
        trace.total_est_us += op.est_us;
    }
}

} // namespace

// The compiled records, then the record pass when one is set; dispatch indices and totals follow the final records.
StepExecTrace StepExecutor::compile_step_plan(const StepRequest& req) const {
    StepExecTrace trace = compile_records(req);
    if (!trace.ok || !record_pass_) {
        return trace;
    }
    std::string why;
    if (!record_pass_(trace, &why)) {
        trace.ok = false;
        trace.errors.push_back("StepExecutor record pass: " + why);
        return trace;
    }
    number_records(trace);
    return trace;
}

StepExecTrace StepExecutor::compile_records(const StepRequest& req) const {
    StepExecTrace trace{};
    trace.step_id = req.step_id;
    trace.dry_run = (card_ == nullptr);

    if (!graph_.compiled()) {
        trace.errors.push_back("StepExecutor: compiled LayerGraph is empty/uncompiled");
        return trace;
    }

    const ::ge::ModelGraphSpec& spec = graph_.spec();
    trace.model_id           = spec.model_id;
    trace.total_model_layers = spec.num_hidden_layers;

    SpeedLevers eff_levers{};
    std::string lever_err;
    if (!resolve_effective_levers(this, spec, config_, eff_levers, lever_err)) {
        trace.errors.push_back("StepExecutor: " + lever_err);
        return trace;
    }

    const uint32_t world_size = (config_.world_size > 0u) ? config_.world_size : graph_.world_size();
    trace.world_size = world_size;
    trace.rank       = config_.rank;

    if (!::ge::is_valid_world_size(world_size)) {
        trace.errors.push_back("StepExecutor: invalid world_size=" + std::to_string(world_size));
        return trace;
    }
    if (config_.world_size > 0u && config_.world_size != graph_.world_size()) {
        trace.errors.push_back("StepExecutor: config world_size (" + std::to_string(config_.world_size) +
                               ") does not match compiled graph world_size (" +
                               std::to_string(graph_.world_size()) + ")");
        return trace;
    }
    if (config_.rank >= world_size) {
        trace.errors.push_back("StepExecutor: rank (" + std::to_string(config_.rank) +
                               ") >= world_size (" + std::to_string(world_size) + ")");
        return trace;
    }

    const uint32_t H = spec.hidden_size;
    const bool is_mhc = (spec.residual.kind == "mHC");
    const uint32_t hc_mult = is_mhc ? std::max(1u, spec.residual.hc_mult) : 1u;

    // Resolve exact (decode_rows, prefill_chunk_tokens) with zero 9->16 padding.
    // When `prefix_prefill_skip=on` and cached prefix tokens are registered (via hook or
    // `BANZ_PREFIX_CACHED_TOKENS`), skip already-cached 128-tok KV (or 4096-tok recurrent) blocks
    // while retaining at least 1 tail token whenever prefill work was requested.
    const uint32_t decode_rows = req.decode_rows;
    uint32_t raw_cached_skip = 0u;
    if (eff_levers.prefix_prefill_skip) {
        {
            std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
            const auto& map = aux_state_map();
            if (auto it = map.find(this); it != map.end()) {
                raw_cached_skip = it->second.cached_prefix_tokens;
            }
        }
        uint32_t env_skip = 0u;
        if (raw_cached_skip == 0u && read_env_prefix_cached_tokens(env_skip)) {
            raw_cached_skip = env_skip;
        }
    }
    const bool has_rec_layers = graph_has_recurrent_layers(graph_);
    const uint32_t aligned_skip = eff_levers.prefix_prefill_skip
                                      ? align_prefix_skip_tokens(raw_cached_skip, has_rec_layers)
                                      : 0u;

    uint32_t applied_skip = 0u;
    uint32_t prefill_chunk = req.prefill_chunk_tokens;
    if (prefill_chunk > 1u && aligned_skip > 0u) {
        applied_skip = std::min(aligned_skip, prefill_chunk - 1u);
        applied_skip = align_prefix_skip_tokens(applied_skip, has_rec_layers);
        prefill_chunk -= applied_skip;
    } else if (prefill_chunk == 0u && req.remaining_prefill_tokens > 0u) {
        uint32_t eff_remaining = req.remaining_prefill_tokens;
        if (eff_remaining > 1u && aligned_skip > 0u) {
            applied_skip = align_prefix_skip_tokens(std::min(aligned_skip, eff_remaining - 1u), has_rec_layers);
            eff_remaining -= applied_skip;
        }
        const DualStepPlan dp = DualStepPlanner::plan_single_step(
            static_cast<uint32_t>(req.step_id),
            decode_rows,
            eff_remaining,
            req.max_ridge_tokens,
            H,
            H);
        prefill_chunk = dp.prefill_chunk;
    }
    if (eff_levers.prefix_prefill_skip || applied_skip > 0u) {
        std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
        aux_state_map()[this].last_prefix_skipped = applied_skip;
    }

    if (decode_rows > std::numeric_limits<uint32_t>::max() - prefill_chunk) {
        trace.errors.push_back("StepExecutor: decode_rows + prefill_chunk_tokens overflow");
        return trace;
    }
    const uint32_t total_rows = decode_rows + prefill_chunk;
    if (total_rows == 0u) {
        trace.errors.push_back("StepExecutor: total active rows must be > 0");
        return trace;
    }

    trace.decode_rows          = decode_rows;
    trace.prefill_chunk_tokens = prefill_chunk;
    trace.total_rows           = total_rows;

    if (decode_rows > 0u && prefill_chunk == 0u) {
        trace.batch_mode             = StepBatchMode::PureDecode;
        trace.unified_piggyback_gemm = false;
    } else if (decode_rows == 0u && prefill_chunk > 0u) {
        trace.batch_mode             = StepBatchMode::PurePrefill;
        trace.unified_piggyback_gemm = false;
    } else {
        trace.batch_mode             = StepBatchMode::MixedPiggyback;
        trace.unified_piggyback_gemm = true;
    }

    // Dual-Step MicroBatch A/B overlap activation (exact sum lane_a + lane_b == total_rows).
    const uint32_t min_ab_rows = std::max(2u, config_.dual_step_min_rows);
    const bool dual_ab =
        config_.enable_dual_step_ab && req.allow_dual_step_ab &&
        (req.force_dual_step_ab ? (total_rows >= 2u) : (total_rows >= min_ab_rows));
    trace.dual_step_ab_active = dual_ab;
    if (dual_ab) {
        split_microbatch_ab(total_rows, trace.lane_a_rows, trace.lane_b_rows);
    } else {
        trace.lane_a_rows = total_rows;
        trace.lane_b_rows = 0u;
    }

    // 3-Tier zero-reload layer override (`2` = Tier 1/2 2s test, `0` = all compiled layers).
    const uint32_t layer_limit =
        (req.max_layers_override > 0u) ? req.max_layers_override : config_.max_layers_override;
    trace.max_layers_override = layer_limit;

    const auto& all_layers = graph_.layers();
    if (all_layers.empty()) {
        trace.errors.push_back("StepExecutor: compiled graph contains zero layers");
        return trace;
    }
    const size_t active_count =
        (layer_limit == 0u) ? all_layers.size() : std::min<size_t>(layer_limit, all_layers.size());
    trace.active_layers = static_cast<uint32_t>(active_count);
    trace.executed_layer_ids.reserve(active_count);

    std::unordered_set<uint32_t> active_layer_set;
    active_layer_set.reserve(active_count);
    for (size_t i = 0u; i < active_count; ++i) {
        const uint32_t lid = all_layers[i].logical_layer_id;
        trace.executed_layer_ids.push_back(lid);
        active_layer_set.insert(lid);
    }

    // Compute 128B-aligned SRAM ping-pong bank addresses strictly above 64 KiB guard.
    const uint64_t sram_usable_base  = align_up_u64(sram_arena_.usable_base(), ::ge::kSramAlignBytes);
    const uint64_t sram_end          = sram_arena_.end_addr();
    const uint64_t sram_usable_bytes = (sram_end > sram_usable_base) ? (sram_end - sram_usable_base) : 0ull;
    const uint64_t ping_pong_bank_sz =
        std::min<uint64_t>(::ge::kSramPingPongBankBytes, (sram_usable_bytes / 3ull) & ~127ull);
    const uint64_t sram_bank_va[2] = {
        sram_usable_base,
        align_up_u64(sram_usable_base + ping_pong_bank_sz, ::ge::kSramAlignBytes),
    };
    const bool sram_pp_valid = config_.enable_sram_ping_pong && (ping_pong_bank_sz >= ::ge::kSramAlignBytes) &&
                               (sram_bank_va[1] + ping_pong_bank_sz <= sram_end);
    const uint64_t sram_act_va = sram_pp_valid
                                     ? align_up_u64(sram_bank_va[1] + ping_pong_bank_sz, ::ge::kSramAlignBytes)
                                     : sram_usable_base;

    const uint32_t ctx_len = (req.active_context_len > 0u) ? req.active_context_len : graph_.options().context_len;
    const uint32_t active_seqs = (req.max_concurrent_seqs > 0u)
                                     ? req.max_concurrent_seqs
                                     : std::max(1u, std::min(total_rows, graph_.options().max_concurrent_seqs));

    const bool b2b = config_.enable_b2b_no_fence;
    const ExecHwConstants hw{};

    // Helpers to construct clean typed dispatch records.
    auto make_tpc = [&](int32_t layer_idx,
                        uint8_t lane,
                        uint16_t sync_tag,
                        uint8_t bank,
                        uint32_t rows,
                        const std::string& op_name,
                        const std::string& kernel_name,
                        uint32_t raw_work_units,
                        uint64_t hbm_bytes,
                        double flops,
                        double min_comp_us) -> OpDispatchRecord {
        OpDispatchRecord r{};
        r.layer_idx          = layer_idx;
        r.op_kind            = StepOpKind::TPC;
        r.microbatch_lane    = lane;
        r.arc_sync_tag       = sync_tag;
        r.op_name            = op_name;
        r.tpc_kernel_name    = kernel_name;
        r.b2b_no_fence       = b2b;
        const uint32_t raw   = std::max(1u, raw_work_units);
        r.tpc_raw_work_units = raw;
        r.tpc_grid_x         = compute_aligned_tpc_grid(raw);
        r.split_k            = 1u;
        r.rows               = rows;
        r.sram_bank          = bank;
        r.sram_va            = sram_act_va;
        r.est_hbm_bytes      = hbm_bytes;
        r.est_flops          = flops;
        r.est_us             = estimate_tpc_op_us(hbm_bytes, min_comp_us, b2b);
        return r;
    };

    auto make_mme = [&](int32_t layer_idx,
                        uint8_t lane,
                        uint16_t sync_tag,
                        uint8_t bank,
                        const std::string& op_name,
                        const ::ge::MmeShapeKey& base_shape,
                        uint32_t rows,
                        bool want_residual_rmw,
                        bool in_sram) -> OpDispatchRecord {
        OpDispatchRecord r{};
        r.layer_idx       = layer_idx;
        r.op_kind         = StepOpKind::MME;
        r.microbatch_lane = lane;
        r.arc_sync_tag    = sync_tag;
        r.op_name         = op_name;
        r.mme_shape       = base_shape;
        r.mme_shape.m     = rows; // Exact non-padded M!
        r.mme_shape_name  = format_mme_shape_name(r.mme_shape);
        r.b2b_no_fence    = b2b;
        r.rows            = rows;
        r.sram_bank       = bank;
        r.sram_va         = in_sram ? sram_bank_va[bank & 1u] : sram_act_va;

        uint32_t split_k = 1u;
        bool sk_rmw = false;
        if (config_.enable_split_k_mme && config_.enable_mme_rmw_residual) {
            const SplitKMmePlan sk = DualStepPlanner::plan_split_k_mme(rows, r.mme_shape.k, r.mme_shape.n);
            split_k = sk.split_k;
            sk_rmw  = sk.rmw_bf16_add;
        }
        r.split_k       = split_k;
        r.rmw_fused     = (want_residual_rmw && config_.enable_mme_rmw_residual) || sk_rmw;
        r.rmw_user_data = r.rmw_fused ? kMmeRmwBf16AddUserData : 0u;

        // Gaudi 2 HW invariant (Win #9): MME AXI RMW BF16 ADD outputs BF16, never FP8.
        const bool is_fp8 =
            (r.mme_shape.dtype == ::ge::MmeDType::FP8_143 || r.mme_shape.dtype == ::ge::MmeDType::FP8_152);
        r.mme_fp8_out = config_.enable_mme_fp8_out && is_fp8 && !r.rmw_fused;

        r.est_us = estimate_mme_us(r.mme_shape.m,
                                   r.mme_shape.k,
                                   r.mme_shape.n,
                                   r.mme_shape.dtype,
                                   in_sram,
                                   b2b,
                                   r.split_k,
                                   r.mme_fp8_out,
                                   r.est_flops,
                                   r.est_hbm_bytes);
        return r;
    };

    auto make_pdma_engram = [&](int32_t at_layer,
                                uint32_t target_layer,
                                uint8_t lane,
                                uint16_t sync_tag,
                                uint32_t rows,
                                bool is_async) -> OpDispatchRecord {
        const uint64_t xfer = static_cast<uint64_t>(rows) *
                              static_cast<uint64_t>(spec.engram.hash_cols) *
                              static_cast<uint64_t>(spec.engram.packed_row_bytes);
        OpDispatchRecord r{};
        r.layer_idx        = at_layer;
        r.target_layer_idx = static_cast<int32_t>(target_layer);
        r.op_kind          = StepOpKind::PDMA_ENGRAM;
        r.microbatch_lane  = lane;
        r.arc_sync_tag     = sync_tag;
        r.op_name          = "pdma_engram_prefetch_L" + std::to_string(target_layer);
        r.b2b_no_fence     = b2b;
        r.rows             = rows;
        r.sram_va          = sram_act_va;
        r.async_prefetch   = is_async;
        r.est_hbm_bytes    = xfer;
        r.est_flops        = 0.0;
        r.est_us           = is_async
                                 ? hw.pdma_doorbell_us
                                 : (hw.pdma_doorbell_us + (static_cast<double>(xfer) / (hw.pcie_h2d_gbps * 1e9)) * 1e6);
        return r;
    };

    auto make_edma_sram = [&](int32_t at_layer,
                              uint32_t target_layer,
                              uint8_t bank,
                              uint8_t lane,
                              uint16_t sync_tag,
                              uint64_t prefetch_bytes) -> OpDispatchRecord {
        const uint64_t clamped = std::min(prefetch_bytes, ping_pong_bank_sz);
        OpDispatchRecord r{};
        r.layer_idx        = at_layer;
        r.target_layer_idx = static_cast<int32_t>(target_layer);
        r.op_kind          = StepOpKind::EDMA_SRAM;
        r.microbatch_lane  = lane;
        r.arc_sync_tag     = sync_tag;
        r.op_name          = "edma_sram_prefetch_L" + std::to_string(target_layer);
        r.b2b_no_fence     = b2b;
        r.sram_bank        = bank & 1u;
        r.sram_va          = sram_bank_va[bank & 1u];
        r.async_prefetch   = true;
        r.est_hbm_bytes    = clamped;
        r.est_flops        = 0.0;
        r.est_us           = hw.edma_doorbell_us;
        return r;
    };

    auto find_edma_bytes_for_target = [&](uint32_t target_layer) -> uint64_t {
        for (const auto& op : graph_.prologue_ops()) {
            if (op.kind == ::ge::LayerOpKind::OpEdmaPrefetch) {
                const auto& ep = std::get<::ge::OpEdmaPrefetchPayload>(op.payload);
                if (ep.target_layer == target_layer) {
                    return ep.prefetch_bytes;
                }
            }
        }
        for (const auto& lp : all_layers) {
            for (const auto& op : lp.ops) {
                if (op.kind == ::ge::LayerOpKind::OpEdmaPrefetch) {
                    const auto& ep = std::get<::ge::OpEdmaPrefetchPayload>(op.payload);
                    if (ep.target_layer == target_layer) {
                        return ep.prefetch_bytes;
                    }
                }
            }
        }
        return ping_pong_bank_sz;
    };

    // The DeepSeek V4.1 1214 lowering is in model.py order, so its records keep node order (a split prefill runs lane
    // A's layer, then lane B's), and its embedding fills each of the hc_mult stream copies, one launch a copy.
    const bool node_order        = spec.hf_model_type == "deepseek_v41_text";
    const auto push_hc_embedding = [&](uint8_t lane, uint32_t lane_rows) {
        for (uint32_t c = 0u; c < hc_mult; ++c) {
            trace.ops.push_back(make_tpc(-1, lane, 0u, 0u, lane_rows, "embedding_lookup/hc" + std::to_string(c),
                                         "embedding_lookup_bf16", lane_rows * std::max(1u, div_ceil_u32(H, 1024u)),
                                         static_cast<uint64_t>(lane_rows) * H * sizeof(uint16_t) * 2ull,
                                         static_cast<double>(lane_rows) * H, 0.5));
        }
    };

    // ------------------------------------------------------------------------
    // 1) Prologue (`layer_idx = -1`)
    // ------------------------------------------------------------------------
    {
        if (node_order) {
            push_hc_embedding(0u, dual_ab ? trace.lane_a_rows : total_rows);
            if (dual_ab) push_hc_embedding(1u, trace.lane_b_rows);
        } else {
            const uint64_t emb_bytes = static_cast<uint64_t>(total_rows) * H * sizeof(uint16_t) * 2ull;
            trace.ops.push_back(make_tpc(-1, 0u, 0u, 0u, total_rows, "embedding_lookup", "embedding_lookup_bf16",
                                         total_rows * std::max(1u, div_ceil_u32(H, 1024u)), emb_bytes,
                                         static_cast<double>(total_rows) * H, 0.5));
        }

        const uint32_t first_layer = all_layers[0].logical_layer_id;
        if (!node_order && config_.enable_engram_async_prefetch && spec.engram.enabled &&
            spec.is_engram_layer(first_layer)) {
            trace.ops.push_back(make_pdma_engram(-1, first_layer, 0u, 0u, total_rows, true));
        }
        if (sram_pp_valid) {
            trace.ops.push_back(make_edma_sram(
                -1, first_layer, 0u, 0u, 0u, find_edma_bytes_for_target(first_layer)));
        }
    }

    // Helper: expand one compiled `LayerPlan` into causal buckets for a single microbatch lane.
    auto build_lane_buckets = [&](const ::ge::LayerPlan& lp,
                                  size_t slot_idx,
                                  uint8_t lane,
                                  uint32_t rows) -> LaneLayerBuckets {
        LaneLayerBuckets              b{};
        std::vector<OpDispatchRecord> in_order; // node-order lowering: records drained after each node
        const int32_t L = static_cast<int32_t>(lp.logical_layer_id);
        const uint8_t bank = static_cast<uint8_t>(slot_idx & 1u);
        const uint16_t tag_p0 = dual_ab ? make_arc_sync_tag(slot_idx, lane, 0u) : 0u;
        const uint16_t tag_p1 = dual_ab ? make_arc_sync_tag(slot_idx, lane, 1u) : 0u;
        const uint64_t act_bytes = static_cast<uint64_t>(rows) * H * sizeof(uint16_t);
        const uint32_t h_tiles   = std::max(1u, div_ceil_u32(H, 256u));

        bool past_mixer_out = false;
        bool seen_mixer_in  = false;
        bool seen_attention = false;
        bool seen_ffn_start = false;

        for (const auto& node : lp.ops) {
            switch (node.kind) {
                case ::ge::LayerOpKind::OpEdmaPrefetch:
                    // Emitted explicitly at layer start below (pruned cleanly on max_layers_override).
                    break;

                case ::ge::LayerOpKind::OpEngramPrefetchAndFuse: {
                    const auto& ep = std::get<::ge::OpEngramPayload>(node.payload);
                    if (node_order) { // the 1214 gate (layer_graph.cpp add_dsv41_engram): rows come with the step
                        b.post_mixer_ar_tpc.push_back(make_tpc(L, lane, tag_p0, bank, rows, node.name, ep.fuse_kernel,
                                                               rows * hc_mult, node.hbm_bytes, node.flops, 0.5));
                        break;
                    }
                    if (ep.phase == ::ge::EngramPhase::PrefetchPdmaTx0) {
                        // Emitted explicitly at layer start for L+1 before attention/MoE.
                        break;
                    }
                    if (!config_.enable_engram_async_prefetch) {
                        b.post_mixer_ar_tpc.push_back(
                            make_pdma_engram(L, lp.logical_layer_id, lane, tag_p0, rows, false));
                    }
                    const uint64_t xfer = static_cast<uint64_t>(rows) *
                                          static_cast<uint64_t>(spec.engram.hash_cols) *
                                          static_cast<uint64_t>(spec.engram.packed_row_bytes);
                    b.post_mixer_ar_tpc.push_back(make_tpc(
                        L,
                        lane,
                        tag_p0,
                        bank,
                        rows,
                        node.name,
                        ep.fuse_kernel,
                        rows * std::max(1u, spec.engram.num_heads),
                        act_bytes * 2ull + xfer,
                        static_cast<double>(rows) * H * 6.0,
                        1.0));
                    break;
                }

                case ::ge::LayerOpKind::OpMhcResidual: {
                    const auto& mp = std::get<::ge::OpMhcResidualPayload>(node.payload);
                    const uint64_t bytes = act_bytes * (static_cast<uint64_t>(hc_mult) + 1ull);
                    const double flops = static_cast<double>(rows) * H * hc_mult * 2.0;
                    const size_t nk = std::max<size_t>(1u, mp.kernels.size());
                    auto& target_vec = seen_ffn_start
                                           ? b.post_ffn_ar_tpc
                                           : (past_mixer_out ? b.post_mixer_ar_tpc : b.pre_mixer_tpc);
                    const uint16_t tag = seen_ffn_start ? tag_p1 : tag_p0;
                    for (const auto& kname : mp.kernels) {
                        target_vec.push_back(make_tpc(
                            L,
                            lane,
                            tag,
                            bank,
                            rows,
                            node.name + "/" + kname,
                            kname,
                            rows * hc_mult,
                            bytes / nk,
                            flops / static_cast<double>(nk),
                            0.7));
                    }
                    break;
                }

                case ::ge::LayerOpKind::OpNorm: {
                    const auto& np = std::get<::ge::OpNormPayload>(node.payload);
                    const uint64_t norm_act = static_cast<uint64_t>(rows) * np.hidden_size * sizeof(uint16_t);
                    const uint64_t bytes = norm_act * (np.fused_residual_add ? 3ull : 2ull);
                    const double flops = static_cast<double>(rows) * np.hidden_size * 4.0;
                    auto rec = make_tpc(L,
                                        lane,
                                        seen_ffn_start ? tag_p1 : tag_p0,
                                        bank,
                                        rows,
                                        node.name,
                                        np.kernel_name,
                                        rows,
                                        bytes,
                                        flops,
                                        0.7);
                    if (is_mixer_mid_norm(node.name) || np.is_qk_norm) {
                        b.mixer_mid_tpc.push_back(std::move(rec));
                    } else if (node.name == "post_ffn_norm") {
                        b.post_ffn_ar_tpc.push_back(std::move(rec));
                    } else if (node.name == "pre_ffn_norm" || node.name == "post_attn_norm" || past_mixer_out) {
                        b.post_mixer_ar_tpc.push_back(std::move(rec));
                    } else {
                        b.pre_mixer_tpc.push_back(std::move(rec));
                    }
                    break;
                }

                case ::ge::LayerOpKind::OpRecurrent: {
                    const auto& rp = std::get<::ge::OpRecurrentPayload>(node.payload);
                    const uint64_t conv_bytes =
                        static_cast<uint64_t>(rows) * rp.num_heads_local * rp.head_dim * 4ull;
                    const uint64_t state_bytes =
                        static_cast<uint64_t>(rp.num_heads_local) * rp.head_dim * rp.head_dim *
                        4ull * active_seqs * 2ull;
                    const double rec_flops =
                        static_cast<double>(rows) * rp.num_heads_local * rp.head_dim * rp.head_dim * 4.0;
                    b.mixer_core_tpc.push_back(make_tpc(
                        L,
                        lane,
                        tag_p0,
                        bank,
                        rows,
                        node.name + "/conv1d",
                        rp.conv_kernel,
                        rows * rp.num_heads_local,
                        conv_bytes,
                        static_cast<double>(rows) * rp.num_heads_local * rp.head_dim * rp.conv_kernel_size,
                        0.8));
                    b.mixer_core_tpc.push_back(make_tpc(
                        L,
                        lane,
                        tag_p0,
                        bank,
                        rows,
                        node.name + "/recur",
                        rp.recur_kernel,
                        rp.num_heads_local * std::max(1u, active_seqs),
                        state_bytes,
                        rec_flops,
                        3.5));
                    break;
                }

                case ::ge::LayerOpKind::OpRope:
                case ::ge::LayerOpKind::OpActQuant:
                case ::ge::LayerOpKind::OpCompressor:
                case ::ge::LayerOpKind::OpKvWrite:
                case ::ge::LayerOpKind::OpIndexer: {
                    const TpcPassCost c = tpc_pass_cost(node, rows);
                    mixer_pass_bucket(b, seen_mixer_in, seen_attention, past_mixer_out)
                        .push_back(make_tpc(L, lane, tag_p0, bank, rows, node.name, c.kernel, c.work_units,
                                            c.hbm_bytes, c.flops, 0.6));
                    break;
                }

                case ::ge::LayerOpKind::OpAttention: {
                    const auto& ap = std::get<::ge::OpAttentionPayload>(node.payload);
                    seen_attention = true;
                    uint32_t eff_kv = ctx_len;
                    if (ap.sliding_window > 0u) {
                        eff_kv = std::min(eff_kv, ap.sliding_window);
                    }
                    if (ap.sparse_topk > 0u) {
                        eff_kv = std::min(eff_kv, ap.sparse_topk);
                    }
                    const double kv_bpp = kv_dtype_bpp(spec.kv_cache.dtype);
                    const double kv_dim = static_cast<double>(ap.kv_row_elems);
                    // Honor splitkv_int4_inline & qo_side_fwht lever accounting on generic plugins.
                    const bool is_int4_kv =
                        (eff_levers.kv_mode == KvMode::Int4 || eff_levers.kv_mode == KvMode::FwhtInt4) &&
                        kv_bpp <= 0.65;
                    const bool splitkv_inline_explicit_off =
                        !eff_levers.splitkv_int4_inline &&
                        eff_levers.sources[static_cast<size_t>(LeverId::SplitkvInt4Inline)] != LeverSource::Default;
                    const double dequant_factor = (is_int4_kv && splitkv_inline_explicit_off) ? 1.5 : 1.0;
                    const uint64_t kv_bytes = static_cast<uint64_t>(
                        static_cast<double>(active_seqs) * eff_kv * kv_dim * kv_bpp * dequant_factor);
                    double attn_flops =
                        4.0 * static_cast<double>(rows) * eff_kv * ap.num_q_heads_local * ap.head_dim;
                    if (eff_levers.kv_mode == KvMode::FwhtInt4) {
                        const double log_hd = std::log2(static_cast<double>(std::max(2u, ap.head_dim)));
                        if (eff_levers.qo_side_fwht) {
                            // Q/O-side orthogonal rotation: O(rows * H_q * D * log D), zero KV-side cost.
                            attn_flops += 2.0 * static_cast<double>(rows) * ap.num_q_heads_local *
                                          ap.head_dim * log_hd;
                        } else {
                            // KV-side rotation per step when qo_side_fwht=off.
                            attn_flops += 2.0 * static_cast<double>(active_seqs) * eff_kv * kv_dim * log_hd;
                        }
                    }
                    const bool want_splitkv_inline_kernel =
                        eff_levers.splitkv_int4_inline &&
                        eff_levers.sources[static_cast<size_t>(LeverId::SplitkvInt4Inline)] != LeverSource::Default &&
                        prefill_chunk == 0u && eff_kv >= 4096u &&
                        tpc_registry_.find("banz_splitkv_int4_inline_bf16") != nullptr;
                    const size_t nk = std::max<size_t>(1u, ap.kernels.size());
                    for (const auto& kname : ap.kernels) {
                        const bool is_main_attn = ::ge::is_attention_decode_kernel(kname);
                        // The inline split-KV kernel takes no sink, so only the base decode kernel swaps to it.
                        const std::string resolved_kname =
                            (kname == ::ge::kAttnDecodeKernel && want_splitkv_inline_kernel)
                                ? std::string("banz_splitkv_int4_inline_bf16")
                                : kname;
                        const uint64_t k_bytes = is_main_attn ? (kv_bytes + act_bytes) : (act_bytes * 2ull / nk + 128ull);
                        const double k_flops = is_main_attn ? attn_flops : (static_cast<double>(rows) * H * 2.0);
                        b.mixer_core_tpc.push_back(make_tpc(
                            L,
                            lane,
                            tag_p0,
                            bank,
                            rows,
                            node.name + "/" + resolved_kname,
                            resolved_kname,
                            rows * ap.num_q_heads_local,
                            k_bytes,
                            k_flops,
                            is_main_attn ? 2.5 : 0.6));
                    }
                    break;
                }

                case ::ge::LayerOpKind::OpMmeGemm: {
                    const auto& mp = std::get<::ge::OpMmeGemmPayload>(node.payload);
                    const bool want_rmw =
                        mp.use_rmw_residual ||
                        (mp.role == "moe_shared_down") ||
                        (is_residual_out_role(mp.role) && world_size == 1u && !is_mhc &&
                         spec.norm.placement != "pre_and_post");
                    const bool is_ffn_role =
                        (mp.role == "ffn_dense_gate_up" || mp.role == "ffn_dense_down" ||
                         mp.role == "moe_shared_gate_up" || mp.role == "moe_shared_down");
                    const uint16_t tag = is_ffn_role ? tag_p1 : tag_p0;

                    OpDispatchRecord g =
                        make_mme(L, lane, tag, bank, node.name, mp.shape, rows, want_rmw, sram_pp_valid);

                    if (mp.role == "recurrent_in_proj" || mp.role == "attn_qkv_proj" ||
                        mp.role == "mla_qkv_a_proj") {
                        seen_mixer_in = true;
                        b.mixer_in_mme.push_back(std::move(g));
                    } else if (mp.role == "mla_q_b_proj") {
                        b.mixer_mid_mme.push_back(std::move(g));
                    } else if (is_mixer_out_role(mp.role)) {
                        past_mixer_out = true;
                        b.mixer_out_mme.push_back(std::move(g));
                    } else if (mp.role == "ffn_dense_gate_up" || mp.role == "moe_shared_gate_up") {
                        seen_ffn_start = true;
                        b.ffn_up_mme.push_back(std::move(g));
                        if (!mp.post_act_kernel.empty()) {
                            const uint64_t act_sz =
                                static_cast<uint64_t>(rows) * mp.shape.n * sizeof(uint16_t);
                            b.ffn_act_tpc.push_back(make_tpc(
                                L,
                                lane,
                                tag_p1,
                                bank,
                                rows,
                                node.name + "/" + mp.post_act_kernel,
                                mp.post_act_kernel,
                                rows * h_tiles,
                                act_sz * 3ull / 2ull,
                                static_cast<double>(rows) * mp.shape.n * 2.0,
                                0.6));
                        }
                    } else if (mp.role == "ffn_dense_down" || mp.role == "moe_shared_down") {
                        seen_ffn_start = true;
                        b.ffn_down_mme.push_back(std::move(g));
                    } else if (!seen_mixer_in) {
                        b.mixer_in_mme.push_back(std::move(g));
                    } else {
                        b.ffn_down_mme.push_back(std::move(g));
                    }
                    break;
                }

                case ::ge::LayerOpKind::OpMoeDispatch: {
                    seen_ffn_start = true;
                    const auto& mp = std::get<::ge::OpMoeDispatchPayload>(node.payload);
                    if (node_order) { // one TPC launch of its kernel (layer_graph.cpp dsv41_moe_node)
                        b.ffn_router_tpc.push_back(make_tpc(L, lane, tag_p1, bank, rows, node.name, mp.router_kernel,
                                                            rows, node.hbm_bytes, node.flops, 0.5));
                        break;
                    }
                    const uint64_t router_bytes =
                        static_cast<uint64_t>(rows) * H * 2ull +
                        static_cast<uint64_t>(H) * mp.n_routed_experts * 4ull;
                    b.ffn_router_tpc.push_back(make_tpc(
                        L,
                        lane,
                        tag_p1,
                        bank,
                        rows,
                        "moe_router_topk",
                        mp.router_kernel,
                        rows * std::max(1u, mp.top_k),
                        router_bytes,
                        2.0 * static_cast<double>(rows) * H * mp.n_routed_experts,
                        0.9));

                    bool use_mme_path = (rows >= config_.moe_sram_mme_min_rows);
                    const bool is_prefill_or_mixed = (prefill_chunk > 0u);
                    if (is_prefill_or_mixed) {
                        if (eff_levers.sources[static_cast<size_t>(LeverId::MmeGroupedMoePrefill)] !=
                            LeverSource::Default) {
                            use_mme_path = eff_levers.mme_grouped_moe_prefill && (rows >= 2u);
                        }
                    } else if (eff_levers.sources[static_cast<size_t>(LeverId::MmeGroupedMoeDecode)] !=
                               LeverSource::Default) {
                        use_mme_path = eff_levers.mme_grouped_moe_decode && (rows >= 2u);
                    }
                    const double E_d = static_cast<double>(std::max(1u, mp.n_local_experts));
                    const double exp_active =
                        E_d * (1.0 - std::pow(1.0 - 1.0 / E_d, static_cast<double>(rows) * mp.top_k));
                    const double e_bpp = expert_dtype_bpp(spec.ffn.moe.expert_weight_dtype);
                    const uint64_t active_w_bytes = static_cast<uint64_t>(
                        exp_active * 3.0 * static_cast<double>(H) * mp.moe_inter_local * e_bpp);
                    const double total_moe_flops =
                        2.0 * static_cast<double>(rows) * mp.top_k * 3.0 * static_cast<double>(H) *
                        static_cast<double>(mp.moe_inter_local);

                    if (use_mme_path) {
                        if (mp.unpack_or_dequant_kernel == "banz_int4_weight_unpack_sram" ||
                            mp.unpack_or_dequant_kernel == "banz_mxfp4_weight_unpack_sram") {
                            b.ffn_router_tpc.push_back(make_tpc(
                                L,
                                lane,
                                tag_p1,
                                bank,
                                rows,
                                "moe_weight_unpack_sram",
                                mp.unpack_or_dequant_kernel,
                                static_cast<uint32_t>(std::max(1.0, std::ceil(exp_active))) * 4u,
                                active_w_bytes,
                                static_cast<double>(active_w_bytes) * 2.0,
                                1.5));
                        }
                        const uint32_t moe_rows =
                            std::max(1u, div_ceil_u32(rows * mp.top_k, std::max(1u, mp.n_local_experts)));
                        OpDispatchRecord gu = make_mme(
                            L, lane, tag_p1, bank, "moe_gate_up", mp.gate_up_shape, moe_rows, false, sram_pp_valid);
                        gu.est_hbm_bytes = (active_w_bytes * 2ull) / 3ull;
                        gu.est_flops     = (total_moe_flops * 2.0) / 3.0;
                        const bool gu_fp8 =
                            (mp.gate_up_shape.dtype == ::ge::MmeDType::FP8_143 ||
                             mp.gate_up_shape.dtype == ::ge::MmeDType::FP8_152);
                        const double gu_tf = gu_fp8 ? hw.mme_fp8_eff_tflops : hw.mme_bf16_eff_tflops;
                        gu.est_us = std::max((gu.est_flops / (gu_tf * 1e12)) * 1e6,
                                             (static_cast<double>(gu.est_hbm_bytes) / (hw.hbm_eff_gbps * 1e9)) * 1e6) +
                                    (b2b ? hw.mme_b2b_launch_us : hw.mme_launch_us);
                        b.ffn_up_mme.push_back(std::move(gu));

                        b.ffn_act_tpc.push_back(make_tpc(
                            L,
                            lane,
                            tag_p1,
                            bank,
                            rows,
                            "moe_swiglu",
                            mp.act_kernel,
                            rows * mp.top_k,
                            static_cast<uint64_t>(rows) * mp.top_k * mp.moe_inter_local * 6ull,
                            static_cast<double>(rows) * mp.top_k * mp.moe_inter_local * 3.0,
                            0.8));

                        // MoE down_proj accumulates across top-k routed experts via hardware RMW BF16 ADD.
                        OpDispatchRecord dn = make_mme(
                            L, lane, tag_p1, bank, "moe_down", mp.down_shape, moe_rows, true, sram_pp_valid);
                        dn.est_hbm_bytes = active_w_bytes - ((active_w_bytes * 2ull) / 3ull);
                        dn.est_flops     = total_moe_flops / 3.0;
                        dn.est_us = std::max((dn.est_flops / (gu_tf * 1e12)) * 1e6,
                                             (static_cast<double>(dn.est_hbm_bytes) / (hw.hbm_eff_gbps * 1e9)) * 1e6) +
                                    (b2b ? hw.mme_b2b_launch_us : hw.mme_launch_us) +
                                    0.02 * std::max(0.0, E_d - exp_active); // 20ns/cold expert ARC skip
                        b.ffn_down_mme.push_back(std::move(dn));
                    } else {
                        const std::string& gemv_kernel =
                            !mp.unpack_or_dequant_kernel.empty() ? mp.unpack_or_dequant_kernel : mp.act_kernel;
                        b.ffn_act_tpc.push_back(make_tpc(
                            L,
                            lane,
                            tag_p1,
                            bank,
                            rows,
                            "moe_tpc_streaming_gemv",
                            gemv_kernel,
                            rows * mp.top_k * 3u,
                            active_w_bytes,
                            total_moe_flops,
                            (total_moe_flops / (35.0 * 1e12)) * 1e6));
                    }
                    break;
                }

                case ::ge::LayerOpKind::OpCollective: {
                    if (world_size <= 1u) {
                        break; // TP1 zero-overhead bypass
                    }
                    const bool fuse_h2d_res = !is_mhc && (spec.norm.placement != "pre_and_post");
                    const AllReduceDecision dec =
                        hybrid_ar_.plan(world_size, rows, H, H, fuse_h2d_res, 0.0);
                    if (!dec.valid || dec.is_bypass) {
                        break;
                    }
                    OpDispatchRecord ar{};
                    ar.layer_idx               = L;
                    ar.op_kind                 = dec.uses_shm ? StepOpKind::ALLREDUCE_SHM
                                                              : StepOpKind::ALLREDUCE_NIC;
                    ar.microbatch_lane         = lane;
                    ar.arc_sync_tag            = seen_ffn_start ? tag_p1 : tag_p0;
                    ar.op_name                 = node.name;
                    ar.b2b_no_fence            = b2b;
                    ar.rows                    = rows;
                    ar.sram_bank               = bank;
                    ar.sram_va                 = sram_act_va;
                    ar.pdma_h2d_residual_fused = dec.pdma_h2d_residual.enabled;
                    ar.nic_wide_accum          = dec.nic_edma.wide_accumulation;
                    ar.est_hbm_bytes           = dec.bytes_per_rank * 2ull;
                    ar.est_flops               = static_cast<double>(rows) * H * static_cast<double>(world_size - 1u);
                    ar.est_us                  = dec.estimated_effective_us;
                    if (seen_ffn_start) {
                        b.post_ffn_ar_tpc.push_back(std::move(ar));
                    } else {
                        b.post_mixer_ar_tpc.push_back(std::move(ar));
                    }
                    break;
                }

                case ::ge::LayerOpKind::OpEmbed:
                case ::ge::LayerOpKind::OpSampleOrUnmask:
                    break;
            }
            if (node_order) drain_buckets(b, in_order);
        }
        if (node_order) b.pre_mixer_tpc = std::move(in_order);
        return b;
    };

    // ------------------------------------------------------------------------
    // 2) Active Transformer Layers (with L+1 Async Prefetch & Optional Dual-Step A/B)
    // ------------------------------------------------------------------------
    for (size_t i = 0u; i < active_count; ++i) {
        const ::ge::LayerPlan& lp = all_layers[i];
        const int32_t L = static_cast<int32_t>(lp.logical_layer_id);

        // Issue L+1 EDMA SRAM + PDMA Engram prefetches BEFORE layer L's attention/MoE!
        if (i + 1u < active_count) {
            const uint32_t next_layer = all_layers[i + 1u].logical_layer_id;
            const uint8_t prefetch_lane = dual_ab ? 1u : 0u;
            const uint16_t prefetch_tag = dual_ab ? make_arc_sync_tag(i, prefetch_lane, 0u) : 0u;

            if (sram_pp_valid) {
                const uint8_t next_bank = static_cast<uint8_t>((i + 1u) & 1u);
                trace.ops.push_back(make_edma_sram(
                    L, next_layer, next_bank, prefetch_lane, prefetch_tag,
                    find_edma_bytes_for_target(next_layer)));
            }
            if (!node_order && config_.enable_engram_async_prefetch && spec.engram.enabled &&
                spec.is_engram_layer(next_layer) && active_layer_set.count(next_layer) > 0u) {
                trace.ops.push_back(make_pdma_engram(
                    L, next_layer, prefetch_lane, prefetch_tag, total_rows, true));
            }
        }

        if (!dual_ab) {
            LaneLayerBuckets a = build_lane_buckets(lp, i, 0u, trace.lane_a_rows);
            append_bucket(trace.ops, a.pre_mixer_tpc);
            append_bucket(trace.ops, a.mixer_in_mme);
            append_bucket(trace.ops, a.mixer_mid_tpc);
            append_bucket(trace.ops, a.mixer_mid_mme);
            append_bucket(trace.ops, a.mixer_core_tpc);
            append_bucket(trace.ops, a.mixer_out_mme);
            append_bucket(trace.ops, a.post_mixer_ar_tpc);
            append_bucket(trace.ops, a.ffn_router_tpc);
            append_bucket(trace.ops, a.ffn_up_mme);
            append_bucket(trace.ops, a.ffn_act_tpc);
            append_bucket(trace.ops, a.ffn_down_mme);
            append_bucket(trace.ops, a.post_ffn_ar_tpc);
        } else {
            // Causally valid Dual-Step MicroBatch A/B overlap:
            // Lane A MME ops interleave directly with Lane B TPC/EDMA/PDMA/AR ops
            // (and vice versa) using strictly disjoint per-lane ARC sync tags.
            LaneLayerBuckets a = build_lane_buckets(lp, i, 0u, trace.lane_a_rows);
            LaneLayerBuckets b = build_lane_buckets(lp, i, 1u, trace.lane_b_rows);

            append_bucket(trace.ops, a.pre_mixer_tpc);
            append_bucket(trace.ops, a.mixer_in_mme);      // Lane A MME
            append_bucket(trace.ops, b.pre_mixer_tpc);     // || Lane B TPC
            append_bucket(trace.ops, b.mixer_in_mme);      // Lane B MME
            append_bucket(trace.ops, a.mixer_mid_tpc);     // || Lane A TPC
            append_bucket(trace.ops, a.mixer_mid_mme);     // Lane A MME (MLA q_b)
            append_bucket(trace.ops, b.mixer_mid_tpc);     // || Lane B TPC
            append_bucket(trace.ops, b.mixer_mid_mme);     // Lane B MME (MLA q_b)
            append_bucket(trace.ops, a.mixer_core_tpc);    // Lane A Attn/Recurrent TPC
            append_bucket(trace.ops, a.mixer_out_mme);     // Lane A O_proj MME
            append_bucket(trace.ops, b.mixer_core_tpc);    // || Lane B Attn/Recurrent TPC
            append_bucket(trace.ops, b.mixer_out_mme);     // Lane B O_proj MME
            append_bucket(trace.ops, a.post_mixer_ar_tpc); // || Lane A AR + Norm/mHC/Engram TPC
            append_bucket(trace.ops, a.ffn_router_tpc);
            append_bucket(trace.ops, a.ffn_up_mme);        // Lane A FFN/MoE Gate+Up MME
            append_bucket(trace.ops, b.post_mixer_ar_tpc); // || Lane B AR + Norm/mHC/Engram TPC
            append_bucket(trace.ops, b.ffn_router_tpc);
            append_bucket(trace.ops, b.ffn_up_mme);        // Lane B FFN/MoE Gate+Up MME
            append_bucket(trace.ops, a.ffn_act_tpc);       // || Lane A SwiGLU TPC
            append_bucket(trace.ops, a.ffn_down_mme);      // Lane A FFN/MoE Down MME
            append_bucket(trace.ops, b.ffn_act_tpc);       // || Lane B SwiGLU TPC
            append_bucket(trace.ops, b.ffn_down_mme);      // Lane B FFN/MoE Down MME
            append_bucket(trace.ops, a.post_ffn_ar_tpc);   // || Lane A FFN AR + Post TPC
            append_bucket(trace.ops, b.post_ffn_ar_tpc);   // Lane B FFN AR + Post TPC
        }
    }

    // ------------------------------------------------------------------------
    // 3) Epilogue (`layer_idx = -2`): Final Norm + LM Head + Sampler + MTP Verify
    // ------------------------------------------------------------------------
    const uint32_t lm_rows = (decode_rows > 0u) ? decode_rows : 1u;
    for (const auto& node : graph_.epilogue_ops()) {
        if (node.kind == ::ge::LayerOpKind::OpNorm) {
            const auto& np = std::get<::ge::OpNormPayload>(node.payload);
            const uint64_t bytes = static_cast<uint64_t>(lm_rows) * H * sizeof(uint16_t) * 2ull;
            trace.ops.push_back(make_tpc(
                -2, 0u, 0u, 0u, lm_rows, node.name, np.kernel_name, lm_rows,
                bytes, static_cast<double>(lm_rows) * H * 4.0, 0.7));
        } else if (node.kind == ::ge::LayerOpKind::OpMmeGemm) {
            const auto& mp = std::get<::ge::OpMmeGemmPayload>(node.payload);
            trace.ops.push_back(make_mme(
                -2, 0u, 0u, 0u, node.name, mp.shape, lm_rows, false, false));
        } else if (node.kind == ::ge::LayerOpKind::OpSampleOrUnmask) {
            const auto& sp = std::get<::ge::OpSampleOrUnmaskPayload>(node.payload);
            const uint64_t logits_bytes =
                static_cast<uint64_t>(lm_rows) * div_ceil_u32(spec.vocab_size, world_size) * sizeof(uint16_t);
            const size_t nk = std::max<size_t>(1u, sp.kernels.size());
            for (const auto& kname : sp.kernels) {
                trace.ops.push_back(make_tpc(
                    -2,
                    0u,
                    0u,
                    0u,
                    lm_rows,
                    node.name + "/" + kname,
                    kname,
                    lm_rows * 4u,
                    logits_bytes / nk,
                    static_cast<double>(lm_rows) * spec.vocab_size / static_cast<double>(world_size * nk),
                    0.8));
            }
        }
    }

    const bool is_spec_model =
        (spec.decode_loop.kind == "Speculative") || (spec.decode_loop.speculation.native_mtp_layers > 0u);
    bool emit_mtp_verify = // the 1214's MTP layer is not lowered yet
        !node_order && req.enable_mtp_verify && decode_rows > 0u && (req.num_draft_k > 0u || is_spec_model);
    uint32_t selected_k = req.num_draft_k;
    if (emit_mtp_verify && eff_levers.adaptive_curve_k) {
        std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
        auto& map = aux_state_map();
        if (auto it = map.find(this); it != map.end() && !it->second.curve_k_stats.empty()) {
            const uint32_t max_k = (req.num_draft_k > 0u) ? req.num_draft_k : 16u;
            const uint32_t prior_k = (req.num_draft_k > 0u) ? req.num_draft_k : 3u;
            bool had_obs = false;
            const uint32_t rec_k = recommend_online_curve_k(
                it->second, world_size, active_seqs, ctx_len, max_k, prior_k, had_obs);
            if (had_obs) {
                selected_k = rec_k;
                it->second.last_selected_k = rec_k;
                if (rec_k == 0u) {
                    emit_mtp_verify = false;
                }
            }
        }
    }
    (void)selected_k;
    if (emit_mtp_verify) {
        OpDispatchRecord mtp{};
        mtp.layer_idx          = -2;
        mtp.op_kind            = StepOpKind::MTP_VERIFY;
        mtp.microbatch_lane    = 0u;
        mtp.arc_sync_tag       = 0u;
        mtp.op_name            = "mtp_verify_advance";
        mtp.tpc_kernel_name    = "mtp_verify_advance_bf16";
        mtp.b2b_no_fence       = b2b;
        mtp.tpc_raw_work_units = std::max(1u, decode_rows);
        mtp.tpc_grid_x         = compute_aligned_tpc_grid(mtp.tpc_raw_work_units);
        mtp.split_k            = 1u;
        mtp.rows               = decode_rows;
        mtp.sram_va            = sram_act_va;
        mtp.est_hbm_bytes      = static_cast<uint64_t>(decode_rows) * (H * sizeof(uint16_t) + kMtpStateBytes);
        mtp.est_flops          = static_cast<double>(decode_rows) * H;
        mtp.est_us             = estimate_tpc_op_us(mtp.est_hbm_bytes, 0.5, b2b);
        trace.ops.push_back(std::move(mtp));
    }

    number_records(trace);
    trace.ok = trace.errors.empty();
    return trace;
}

std::vector<StepExecTrace> StepExecutor::compile_chunked_prefill_plans(
    uint32_t decode_rows,
    uint32_t total_prefill_tokens,
    uint32_t max_ridge_tokens,
    uint32_t active_context_len,
    uint32_t max_layers_override,
    bool allow_dual_step_ab) const {
    const uint32_t H = graph_.compiled() ? graph_.spec().hidden_size : 4096u;
    const auto sched = DualStepPlanner::plan_chunked_prefill_schedule(
        decode_rows, total_prefill_tokens, max_ridge_tokens, H, H);

    std::vector<StepExecTrace> plans;
    plans.reserve(sched.size());
    for (const auto& s : sched) {
        StepRequest req{};
        req.step_id              = s.step_index;
        req.decode_rows          = s.decode_tokens;
        req.prefill_chunk_tokens = s.prefill_chunk;
        req.max_ridge_tokens     = max_ridge_tokens;
        req.active_context_len   = active_context_len;
        req.max_layers_override  = max_layers_override;
        req.allow_dual_step_ab   = allow_dual_step_ab;
        plans.push_back(compile_step_plan(req));
    }
    return plans;
}

StepExecTrace StepExecutor::execute_dry_run_step(const StepRequest& req) const {
    if (abort_coord_ != nullptr && abort_coord_->is_aborted(req.expected_abort_epoch)) {
        StepExecTrace aborted{};
        aborted.ok      = false;
        aborted.aborted = true;
        aborted.dry_run = true;
        aborted.step_id = req.step_id;
        aborted.errors.push_back("StepExecutor: aborted before dry-run step (abort_epoch mismatch)");
        return aborted;
    }

    StepExecTrace trace = compile_step_plan(req);
    trace.dry_run = true;
    if (!trace.ok) {
        return trace;
    }

    trace.total_elapsed_us = 0.0;
    for (auto& op : trace.ops) {
        op.elapsed_us = op.est_us;
        trace.total_elapsed_us += op.elapsed_us;
        if (config_.enable_layer_timing) {
            trace.layer_elapsed_us[op.layer_idx] += op.elapsed_us;
        }
    }
    return trace;
}

uint64_t StepExecutor::resolve_weight_va(const OpDispatchRecord& rec,
                                         const LiveStepBuffers& bufs) noexcept {
    if (rec.layer_idx >= 0) {
        const std::string scoped = "L" + std::to_string(rec.layer_idx) + "." + rec.op_name;
        if (auto it = bufs.op_weight_vas.find(scoped); it != bufs.op_weight_vas.end() && it->second != 0ull) {
            return it->second;
        }
        if (bufs.weights != nullptr) {
            if (const auto* tv = bufs.weights->find(scoped); tv != nullptr && tv->valid()) {
                return tv->addr;
            }
        }
    }
    if (auto it = bufs.op_weight_vas.find(rec.op_name); it != bufs.op_weight_vas.end() && it->second != 0ull) {
        return it->second;
    }
    if (bufs.weights != nullptr) {
        if (const auto* tv = bufs.weights->find(rec.op_name); tv != nullptr && tv->valid()) {
            return tv->addr;
        }
    }
    return 0ull;
}

// ---------------------------------------------------------------------------------------------------------------------
// Live step: pre-flight (LiveReadiness), then dispatch (LiveDispatch). Every card call goes through the step's port.
// ---------------------------------------------------------------------------------------------------------------------

namespace {

// RMW BF16 add on the template's own words and on each engine descriptor: the GEMM adds into C (the residual).
void enable_rmw_bf16_add_all(::ge::MmeDescriptorTemplate& tmpl) noexcept {
    ::ge::MmeDescriptorTemplate::enable_rmw_bf16_add(tmpl.dwords);
    for (auto& ed : tmpl.descs) {
        ::ge::MmeDescriptorTemplate::enable_rmw_bf16_add(ed.dwords);
    }
}

// Async chains are opt-in: BANZ_ASYNC_CHAIN=1 (unset or anything else keeps every chain synchronous).
bool async_chain_on() noexcept {
    const char* v = std::getenv("BANZ_ASYNC_CHAIN");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool step_family_timing_on() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = std::getenv("BANZ_STEP_FAMILY_TIMING");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

uint64_t step_family_timing_target() noexcept {
    static const uint64_t target = []() noexcept {
        const char* v = std::getenv("BANZ_STEP_FAMILY_STEP");
        if (v == nullptr || v[0] == '\0') {
            return 24ull;
        }
        char*                    end = nullptr;
        const unsigned long long n   = std::strtoull(v, &end, 10);
        return end != v && end != nullptr && *end == '\0' ? static_cast<uint64_t>(n) : 24ull;
    }();
    return target;
}

bool claim_step_family_timing(uint64_t step_id, uint32_t rows, uint32_t rank) noexcept {
    (void)step_id;
    (void)rank;
    if (!step_family_timing_on()) return false;
    if (const char* rv = std::getenv("BANZ_STEP_FAMILY_ROWS"); rv != nullptr && rv[0] != '\0') {
        const uint32_t bucket = padded_row_bucket(rows);
        // Match comma-separated row counts or padded row buckets on the 2nd warm call (all ranks in lockstep).
        bool matched = false;
        const char* p = rv;
        while (*p != '\0') {
            char* end = nullptr;
            const unsigned long n = std::strtoul(p, &end, 10);
            if (end != p && (static_cast<uint32_t>(n) == rows || static_cast<uint32_t>(n) == bucket)) {
                matched = true;
                break;
            }
            if (end == p) break;
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
        if (!matched) return false;
        static std::mutex mu;
        static std::unordered_map<uint64_t, uint32_t> seen;
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t key = (static_cast<uint64_t>(rank) << 32) | static_cast<uint64_t>(bucket);
        const uint32_t c   = ++seen[key];
        return c == 2u || c == 8u;
    }
    static std::atomic<uint64_t> call_seq{0};
    if (call_seq.fetch_add(1, std::memory_order_relaxed) != step_family_timing_target()) {
        return false;
    }
    static std::atomic<bool> claimed{false};
    bool                     expected = false;
    return claimed.compare_exchange_strong(expected, true, std::memory_order_relaxed);
}

std::string step_op_family(const std::string& op_name) {
    size_t first = 0u;
    if (op_name.size() >= 3u && op_name[0] == 'L') {
        size_t dot = 1u;
        while (dot < op_name.size() && op_name[dot] >= '0' && op_name[dot] <= '9') {
            ++dot;
        }
        if (dot > 1u && dot < op_name.size() && op_name[dot] == '.') {
            first = dot + 1u;
        }
    }
    std::string family = op_name.substr(first);
    const size_t tag   = family.find('/');
    if (tag != std::string::npos && tag + 2u < family.size() &&
        (family[tag + 1u] == 't' || family[tag + 1u] == 'x') && family[tag + 2u] >= '0' &&
        family[tag + 2u] <= '9') {
        family.resize(tag + 2u);
    }
    return family;
}

// The most async chains a step keeps in flight before it drains them: bounds the completion group's SO sets in use.
constexpr size_t kMaxAsyncChains = 32u;

} // namespace

// Pre-flight of one live plan: every referenced TPC kernel loaded, MME template cached, buffer VA set, SRAM guard kept
// and collective bound. A missing kernel or shape is reported once.
struct StepExecutor::LiveReadiness {
    LiveReadiness(const StepExecutor& e, const LiveStepBuffers& b, std::vector<std::string>& out) noexcept
        : ex(e), bufs(b), errors(out) {}

    void check_step();
    void check_op(const OpDispatchRecord& op);
    void check_tpc(const OpDispatchRecord& op);
    void check_mme(const OpDispatchRecord& op);
    void check_edma(const OpDispatchRecord& op);
    bool is_skipped(const OpDispatchRecord& op) const {
        return bufs.op_hooks.skip && bufs.op_hooks.skip(op);
    }

    const StepExecutor&             ex;
    const LiveStepBuffers&          bufs;
    std::vector<std::string>&       errors;
    std::unordered_set<std::string> missing_kernels;
    std::unordered_set<std::string> unbound_kernels;
    std::unordered_set<std::string> missing_shapes;
};

void StepExecutor::LiveReadiness::check_step() {
    if (ex.graph_.compiled()) {
        SpeedLevers eff_levers{};
        std::string lever_err;
        if (!resolve_effective_levers(&ex, ex.graph_.spec(), ex.config_, eff_levers, lever_err)) {
            errors.push_back(lever_err);
        }
    }
    // / P1-6: refuse EDMA SRAM ping-pong on live hardware until 2-engine gate passes.
    if (ex.config_.enable_sram_ping_pong && !::ge::kEdmaPingPongSiliconValidated) {
        errors.push_back("enable_sram_ping_pong=true refused on live path: ge::kEdmaPingPongSiliconValidated is false");
    }
    if (bufs.act_in_va == 0ull || bufs.act_out_va == 0ull) {
        errors.push_back("Missing required activation HBM VAs (act_in_va / act_out_va)");
    }
}

void StepExecutor::LiveReadiness::check_op(const OpDispatchRecord& op) {
    if (bufs.op_hooks.replace_pred && bufs.op_hooks.replace_fn && bufs.op_hooks.replace_pred(op)) {
        return;
    }
    if (bufs.op_hooks.expand_pred && bufs.op_hooks.expand_fn && bufs.op_hooks.expand_pred(op)) {
        return;
    }
    switch (op.op_kind) {
        case StepOpKind::TPC:
        case StepOpKind::MTP_VERIFY: check_tpc(op); return;
        case StepOpKind::MME: check_mme(op); return;
        case StepOpKind::EDMA_SRAM: check_edma(op); return;
        case StepOpKind::PDMA_ENGRAM:
            if (op.est_hbm_bytes > 0ull && (bufs.engram_host_dev_va == 0ull || bufs.engram_dst_hbm_va == 0ull) &&
                !is_skipped(op)) {
                errors.push_back("Missing Engram PDMA VA(s) for " + op.op_name);
            }
            return;
        case StepOpKind::ALLREDUCE_SHM:
            if (!bufs.collective_cb && !is_skipped(op)) {
                errors.push_back("Missing collective_cb for ALLREDUCE_SHM op: " + op.op_name);
            }
            return;
        case StepOpKind::ALLREDUCE_NIC:
            if (!bufs.collective_cb && !ex.hybrid_ar_.has_live_hccl() && !is_skipped(op)) {
                errors.push_back("Missing collective_cb or attached HcclApi for ALLREDUCE_NIC op: " + op.op_name);
            }
            return;
    }
}

void StepExecutor::LiveReadiness::check_tpc(const OpDispatchRecord& op) {
    const ::ge::TpcKernelSlot* slot = ex.tpc_registry_.find(op.tpc_kernel_name);
    if ((slot == nullptr || !slot->loaded || slot->hbm_va == 0ull) && !is_skipped(op) &&
        missing_kernels.insert(op.tpc_kernel_name).second) {
        errors.push_back("Missing or unloaded TPC kernel: " + op.tpc_kernel_name);
    }
    // A kernel launched without its binder's tensors reads and writes the wrong buffers (Sol recheck g3).
    if (!bufs.tpc_params_cb && !is_skipped(op) && unbound_kernels.insert(op.tpc_kernel_name).second) {
        errors.push_back("Unbound TPC kernel (set LiveStepBuffers::tpc_params_cb to a kernel binder): " +
                         op.tpc_kernel_name);
    }
    if (op.op_kind != StepOpKind::MTP_VERIFY) {
        return;
    }
    if (bufs.mtp_state_hbm_va == 0ull) {
        if (!is_skipped(op)) {
            errors.push_back("Missing 128B-aligned mtp_state_hbm_va for MTP_VERIFY");
        }
    } else if ((bufs.mtp_state_hbm_va % kMtpStateBytes) != 0ull) {
        if (!is_skipped(op)) {
            errors.push_back("mtp_state_hbm_va must be 128-byte aligned for MtpState ABI");
        }
    }
}

void StepExecutor::LiveReadiness::check_mme(const OpDispatchRecord& op) {
    if (!ex.mme_cache_.lookup(op.mme_shape).has_value() && !is_skipped(op) &&
        missing_shapes.insert(op.mme_shape_name).second) {
        errors.push_back("Missing cached MME descriptor template: " + op.mme_shape_name);
    }
    if (resolve_weight_va(op, bufs) == 0ull && !is_skipped(op)) {
        errors.push_back("Missing weight HBM VA for MME op: " + op.op_name + " (layer " + std::to_string(op.layer_idx) +
                         ")");
    }
    if (op.rmw_fused && bufs.residual_va == 0ull && !is_skipped(op)) {
        errors.push_back("RMW-fused MME op requires non-zero residual_va: " + op.op_name + " (layer " +
                         std::to_string(op.layer_idx) + ")");
    }
}

void StepExecutor::LiveReadiness::check_edma(const OpDispatchRecord& op) {
    if (!::ge::kEdmaPingPongSiliconValidated && !is_skipped(op)) {
        errors.push_back("EDMA_SRAM op refused on live path until ge::kEdmaPingPongSiliconValidated is true: " +
                         op.op_name);
    }
    const SramArena& sram = ex.sram_arena_;
    if ((op.sram_va < sram.usable_base() || op.sram_va >= sram.end_addr() ||
         (op.sram_va % ::ge::kSramAlignBytes) != 0ull) && !is_skipped(op)) {
        errors.push_back("EDMA SRAM VA violates 64 KiB guard or 128B alignment: " + op.op_name);
    }
}

bool StepExecutor::validate_live_readiness(const StepExecTrace& plan,
                                           const LiveStepBuffers& bufs,
                                           std::vector<std::string>& out_errors) const {
    out_errors.clear();
    if (!plan.ok) {
        out_errors.push_back("Plan is invalid (compile_step_plan failed)");
        return false;
    }
    LiveReadiness check(*this, bufs, out_errors);
    check.check_step();
    for (const auto& op : plan.ops) {
        check.check_op(op);
    }
    return out_errors.empty();
}

// One live step's dispatch through a LaunchPort: TPC launches bound (all before the first launch, or each when it
// first launches under the caller's bind key), then chains of two or more consecutive TPC and MME ops when allowed,
// else one prepared or staged launch per op. The first failure ends the step with its error (fail).
// The plan's records are read in place (`src`): the executor's kept plan for execute_live_step_status, the trace's own
// copy for execute_live_step.
struct StepExecutor::LiveDispatch {
    LiveDispatch(const StepExecutor& e, const StepRequest& r, const LiveStepBuffers& b, LaunchPort& p,
                 StepExecTrace& t, bool copy) noexcept
        : ex(e), req(r), bufs(b), port(p), trace(t), copy_ops(copy) {}

    bool     plan();
    bool     run();
    uint64_t binder_calls() const noexcept { return bind_calls; }
    uint64_t sync_flush_count() const noexcept { return sync_flushes; }
    uint64_t async_flush_count() const noexcept { return async_flushes; }
    uint64_t chain_host_spill_count() const noexcept { return step_chain_host_spills; }

private:
    const std::vector<OpDispatchRecord>& ops() const noexcept { return src->ops; }
    bool       fail(std::string msg);
    bool       take_plan();
    bool       preflight();
    ReadyStamp ready_stamp() const noexcept;
    uint64_t   bufs_signature() const noexcept;
    bool       aborted_before(const OpDispatchRecord& op);
    size_t     chain_end(size_t op_pos) const;
    bool       skipped(size_t op_pos) const;
    bool       replaced(size_t op_pos) const;
    bool       replace_is_async_op(size_t op_pos) const;
    bool       next_is_async_replace(size_t pos) const;
    bool       expanded(size_t op_pos) const;
    bool       async_collective(size_t op_pos) const;
    size_t     skip_span(size_t op_pos) const;
    uint32_t   block_len(size_t op_pos) const;
    bool       syncs(size_t op_pos) const;
    bool       async_afters(size_t op_pos) const;
    bool       after_op(size_t op_pos);
    void       note_slow_paths() const;
    bool       run_family_timed(std::chrono::steady_clock::time_point step_t0);
    bool       run_chain(size_t op_pos, size_t seg_end, bool force_async = false);
    uint64_t   segment_key(size_t op_pos, size_t seg_len) const noexcept;
    bool       chain_fits(const PreparedChainCacheEntry& entry) const noexcept;
    void       stamp_chain(PreparedChainCacheEntry& entry) const noexcept;
    std::shared_ptr<PreparedChainCacheEntry> kept_chain(size_t op_pos, size_t seg_len) const;
    bool       launch_entry(const std::shared_ptr<PreparedChainCacheEntry>& entry, size_t op_pos,
                            bool force_async = false);
    bool       launch_async(const std::shared_ptr<PreparedChainCacheEntry>& entry, size_t op_pos);
    bool       flush_pending_chains(bool for_sync_drain = false);
    bool       drain();
    bool       abandon();
    bool     chain_mme(const OpDispatchRecord& op, std::vector<::ge::MmeDescriptorTemplate>& owned,
                       ::ge::ChainOpSpec& cop, uint64_t& seg_sig);
    bool     chain_tpc(const OpDispatchRecord& op, ::ge::ChainOpSpec& cop, uint64_t& seg_sig);
    void     set_barrier(const OpDispatchRecord& op, ::ge::ChainOpSpec& cop);
    bool     launch_chain(size_t op_pos, size_t seg_len, uint64_t seg_sig, const std::vector<::ge::ChainOpSpec>& ops,
                          bool force_async = false);
    std::shared_ptr<PreparedChainCacheEntry> cached_chain(size_t op_pos, size_t seg_len, uint64_t seg_sig,
                                                          uint64_t epoch);
    std::shared_ptr<PreparedChainCacheEntry> prepare_entry(const std::vector<::ge::ChainOpSpec>& ops, size_t op_pos,
                                                           uint64_t seg_sig);
    bool     make_chain_room(const void* device);
    void     keep_chain(size_t op_pos, size_t seg_len, const std::shared_ptr<PreparedChainCacheEntry>& entry);
    bool     run_op(size_t op_pos);
    bool     issue(const OpDispatchRecord& op, double& op_us);
    bool     issue_tpc(const OpDispatchRecord& op, double& op_us);
    bool     issue_mme(const OpDispatchRecord& op, double& op_us);
    bool     issue_pdma(const OpDispatchRecord& op, double& op_us);
    bool     issue_allreduce_nic(const OpDispatchRecord& op);
    void     pick_bindings();
    bool     bind_all();
    bool     bind_at(size_t pos);
    bool     tpc_params(const OpDispatchRecord& op, ::ge::TpcLaunchParams& params);
    const ::ge::TpcLaunchParams* bound_launch(const OpDispatchRecord& op);
    bool     mme_addrs(const OpDispatchRecord& op, uint64_t& a_va, uint64_t& out_va);
    template <typename Prepare>
    bool launch_prepared(const OpDispatchRecord& op, uint64_t sig, const char* prepare_name, const char* kind,
                         Prepare&& prepare, std::optional<uint64_t> kernel_hash, ::ge::LaunchTimingUs* timing);
    void finish(std::chrono::steady_clock::time_point step_t0);

    const StepExecutor&    ex;
    const StepRequest&     req;
    const LiveStepBuffers& bufs;
    LaunchPort&            port;
    StepExecTrace&         trace;
    const bool             copy_ops;                // execute_live_step: the trace keeps a copy of the records
    StepExecTrace          scratch;                 // the compiled plan when none is kept
    const StepExecTrace*   src            = nullptr;  // the records dispatched: a kept plan, scratch or the trace
    ReadyStamp*            stamp          = nullptr;  // the kept plan's pre-flight stamp, nullptr when not kept
    uint64_t               plan_key       = 0ull;     // step_request_key of the request
    uint64_t               registry_epoch = 0ull;     // the registry's reload epoch at the step's start
    SpeedLevers            levers{};
    bool                   use_chain      = false;
    bool                   use_async      = false;  // chains launch with no host wait (BANZ_ASYNC_CHAIN=1)
    bool                   zero_drain_replace = false; // BANZ_STEP_ZERO_DRAIN_REPLACE != 0 && port.has_async_chain()
    bool                   family_timing  = false;
    std::vector<std::shared_ptr<PreparedChainCacheEntry>> in_flight;       // async chains not yet waited on, kept alive
    std::vector<std::shared_ptr<PreparedChainCacheEntry>> pending_chains;  // queued for packed-CCB batch submit
    bool                   hook_async_launched  = false;  // async hook submitted async chains directly on compute0
    bool                   replace_async_active = false;  // zero-drain async replace ran since last drain
    uint8_t                prev_group     = 0xFFu;  // engine group of the chain op before the one being built
    ::ge::ChainBarrierMode group_wait     = ::ge::ChainBarrierMode::kNone;  // wait of the barrier group's lead op
    uint64_t               chain_launches         = 0ull;
    uint64_t               sync_flushes           = 0ull;
    uint64_t               async_flushes          = 0ull;
    uint64_t               step_chain_host_spills = 0ull;
    uint32_t               row_bucket     = 0u;     // padded_row_bucket of the step's decode rows: cache key part
    uint32_t               cache_cap      = 0u;     // chain_cache_cap at the step's start (0: no cap)
    bool                   delta_chains   = false;  // chain_delta_compaction at the step's start
    std::string            err;
    KeptBindings*          binds      = nullptr;   // the plan's kept launches under a bind key, else `local`
    KeptBindings           local;                  // this step's launches when the caller gave no bind key
    uint64_t               bind_calls = 0ull;      // binder calls this step
};

bool StepExecutor::LiveDispatch::fail(std::string msg) {
    trace.ok = false;
    trace.errors.push_back(std::move(msg));
    return false;
}

// Steps 3 to 5 of a live step: the compiled plan and its pre-flight, the port's abort binding at the step's epoch
//, eviction of cached launches and chains on a kernel epoch bump, the levers and the chain switch.
bool StepExecutor::LiveDispatch::plan() {
    if (!take_plan() || !preflight()) {
        return false;
    }
    if (ex.abort_coord_ != nullptr) {
        port.set_abort(ex.abort_coord_, req.expected_abort_epoch);
    }
    const uint64_t active_kernel_epoch = port.kernel_epoch();
    if (ex.cached_kernel_epoch_ != 0ull && ex.cached_kernel_epoch_ != active_kernel_epoch) {
        ex.clear_prepared_cache();
    }
    ex.cached_kernel_epoch_ = active_kernel_epoch;
    std::string lever_err;
    if (!resolve_effective_levers(&ex, ex.graph_.spec(), ex.config_, levers, lever_err)) {
        return fail("StepExecutor: " + lever_err);
    }
    const bool want_chain = levers.chained_step_ecb || ex.config_.force_chained_launches;
    use_chain = ex.config_.use_prepared_launches && !ex.config_.enable_layer_timing && port.has_qman_chain_sync() &&
                want_chain;
    use_async          = use_chain && port.has_async_chain() && async_chain_on();
    zero_drain_replace = port.has_async_chain() && step_zero_drain_replace();
    cache_cap = use_chain ? chain_cache_cap() : 0u;
    delta_chains = use_chain && chain_delta_compaction();
    const uint32_t fam_rows = req.decode_rows + req.prefill_chunk_tokens;
    family_timing = claim_step_family_timing(req.step_id, fam_rows, ex.config_.rank);
    if (family_timing) {
        use_chain          = false;
        use_async          = false;
        zero_drain_replace = false;
    } else {
        note_slow_paths();
    }
    pick_bindings();
    return true;
}

// The step's plan: the kept one read in place (copied into the trace only for execute_live_step), else compiled.
bool StepExecutor::LiveDispatch::take_plan() {
    src            = ex.plan_ref(req, scratch, &stamp);
    row_bucket     = padded_row_bucket(req.decode_rows);
    plan_key       = step_request_key(req);
    registry_epoch = ex.tpc_registry_.reload_epoch();
    if (copy_ops) {
        trace = src == &scratch ? std::move(scratch) : *src;
        src   = &trace;
    } else {
        trace.ok     = src->ok;
        trace.errors = src->errors;
    }
    trace.step_id = req.step_id;
    trace.dry_run = false;
    return trace.ok;
}

// The plan's pre-flight (validate_live_readiness), skipped when its kept plan passed it under the same stamp.
bool StepExecutor::LiveDispatch::preflight() {
    const ReadyStamp now = ready_stamp();
    if (now.valid && stamp != nullptr && *stamp == now) {
        return true;
    }
    std::vector<std::string> preflight_errors;
    if (!ex.validate_live_readiness(*src, bufs, preflight_errors)) {
        trace.ok = false;
        trace.errors.insert(trace.errors.end(), preflight_errors.begin(), preflight_errors.end());
        return false;
    }
    if (stamp != nullptr) {
        *stamp = now;
    }
    return true;
}

// What the pre-flight depends on beyond the plan: valid only under a bind key, whose caller vouches for the binder,
// weights and views (LiveStepBuffers::tpc_bind_key).
StepExecutor::ReadyStamp StepExecutor::LiveDispatch::ready_stamp() const noexcept {
    ReadyStamp s{};
    s.valid          = bufs.tpc_bind_key != 0ull;
    s.bind_key       = bufs.tpc_bind_key;
    s.kernel_epoch   = port.kernel_epoch();
    s.registry_epoch = registry_epoch;
    s.bufs_sig       = bufs_signature();
    s.mme_templates  = ex.mme_cache_.size();
    s.port           = &port;
    return s;
}

// The buffer VAs, weight map and callbacks the pre-flight reads.
uint64_t StepExecutor::LiveDispatch::bufs_signature() const noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (const uint64_t v : {bufs.act_in_va, bufs.act_out_va, bufs.residual_va, bufs.engram_host_dev_va,
                             bufs.engram_dst_hbm_va, bufs.mtp_state_hbm_va,
                             static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bufs.weights)),
                             static_cast<uint64_t>(bufs.op_weight_vas.size())}) {
        fnv1a_mix_pod(h, v);
    }
    const uint8_t set = static_cast<uint8_t>((bufs.tpc_params_cb ? 1u : 0u) | (bufs.collective_cb ? 2u : 0u) |
                                             (ex.hybrid_ar_.has_live_hccl() ? 4u : 0u) |
                                             (bufs.tpc_params_exact_grid ? 8u : 0u) |
                                             ((bufs.op_hooks.expand_pred && bufs.op_hooks.expand_fn) ? 16u : 0u) |
                                             ((bufs.op_hooks.replace_pred && bufs.op_hooks.replace_fn) ? 32u : 0u));
    fnv1a_mix_pod(h, set);
    return h;
}

// The slower paths this step takes than the ones it could: staged launches, or a port without chain sync while the
// levers ask for chains (force_chained_launches chains only where the port can, so it counts nothing).
void StepExecutor::LiveDispatch::note_slow_paths() const {
    if (!ex.config_.use_prepared_launches) {
        note_fallback("staged_launches", "prepared launches are off: every op is staged and launched each step");
    } else if (levers.chained_step_ecb && !ex.config_.enable_layer_timing && !port.has_qman_chain_sync()) {
        note_fallback("no_chain_sync", "the levers ask for chained launches but the port has no QMAN chain sync");
    }
    if (req.decode_rows > kPaddedRowBuckets.back()) {
        note_fallback("row_bucket", std::to_string(req.decode_rows) + " decode rows are past the largest padded bucket");
    }
}

// The dispatch loop (every TPC launch bound first when the caller gave no bind key): an abort check before each op or
// chain, an op or block the hooks skip left out, then a chain segment or one op, and the hooks' read back after an op
// they sync on. Async chains in flight are drained before a lone op, a sync point and the step's end, and waited on
// when the step ends early.
bool StepExecutor::LiveDispatch::run() {
    const auto step_t0 = std::chrono::steady_clock::now();
    if (bufs.tpc_bind_key == 0ull && !bind_all()) {
        return false;
    }
    if (family_timing) {
        return run_family_timed(step_t0);
    }
    static const bool cb_stats = []() {
        const char* v = std::getenv("BANZ_CHAIN_BREAK_STATS");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    uint64_t n_chains = 0, n_lone = 0, n_drains = 0, n_syncs = 0, n_skips = 0, n_ops_run = 0;
    double us_chain = 0, us_lone = 0, us_drain = 0, us_after = 0;
    std::unordered_map<std::string, std::pair<uint64_t, double>> lone_map;
    auto now_us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    for (size_t op_pos = 0u; op_pos < ops().size(); ++op_pos) {
        if (aborted_before(ops()[op_pos])) {
            return abandon();
        }
        if (const size_t skip = skip_span(op_pos); skip > 0u) {
            n_skips += skip;
            op_pos += skip - 1u;
            continue;
        }
        const bool use_expand = use_chain && expanded(op_pos);
        if (!use_expand && (replaced(op_pos) || (expanded(op_pos) && bufs.op_hooks.replace_fn))) {
            const bool is_async_rep = replace_is_async_op(op_pos);
            const bool async_rep    = zero_drain_replace && is_async_rep;
            if (cb_stats) {
                auto t0 = std::chrono::steady_clock::now();
                bool okd = async_rep ? flush_pending_chains(false) : drain();
                auto t1 = std::chrono::steady_clock::now();
                if (!async_rep) {
                    us_drain += now_us(t0, t1);
                    ++n_drains;
                }
                if (!okd) {
                    return abandon();
                }
                if (!bufs.op_hooks.replace_fn(ops()[op_pos], &err)) {
                    fail("op hook replace failed on " + ops()[op_pos].op_name + ": " + err);
                    return abandon();
                }
                auto t2 = std::chrono::steady_clock::now();
                double dt_l = now_us(t1, t2);
                us_lone += dt_l;
                ++n_lone;
                auto& lm = lone_map[ops()[op_pos].op_name];
                ++lm.first;
                lm.second += dt_l;
            } else {
                const bool okd = async_rep ? flush_pending_chains(false) : drain();
                if (!okd) {
                    return abandon();
                }
                if (!bufs.op_hooks.replace_fn(ops()[op_pos], &err)) {
                    fail("op hook replace failed on " + ops()[op_pos].op_name + ": " + err);
                    return abandon();
                }
            }
            if (async_rep) {
                hook_async_launched  = true;
                replace_async_active = true;
            } else if (port.has_async_chain()) {
                hook_async_launched = true;
                if (!zero_drain_replace && is_async_rep) {
                    if (cb_stats) {
                        auto t0 = std::chrono::steady_clock::now();
                        bool okd = drain();
                        us_drain += now_us(t0, std::chrono::steady_clock::now());
                        ++n_drains;
                        if (!okd) return abandon();
                    } else if (!drain()) {
                        return abandon();
                    }
                }
            }
            ++n_ops_run;
            continue;
        }
        const size_t seg_end = chain_end(op_pos);
        bool ran = false;
        if (seg_end == op_pos) {
            if (expanded(op_pos)) {
                if (!port.has_qman_chain_sync()) {
                    fail("op hook expand_fn requires QMAN chain sync or replace_fn fallback on " +
                         ops()[op_pos].op_name);
                    return abandon();
                }
                ran = drain() && run_chain(op_pos, op_pos + 1u);
                if (cb_stats) {
                    ++n_chains;
                    ++n_ops_run;
                }
            } else {
                const bool async_coll = async_collective(op_pos);
                if (cb_stats) {
                    auto t0 = std::chrono::steady_clock::now();
                    bool okd = async_coll ? flush_pending_chains(false) : drain();
                    auto t1 = std::chrono::steady_clock::now();
                    if (!async_coll) {
                        us_drain += now_us(t0, t1);
                        ++n_drains;
                    }
                    ran = okd && run_op(op_pos);
                    if (ran && async_coll && port.has_async_chain()) {
                        hook_async_launched = true;
                    }
                    auto t2 = std::chrono::steady_clock::now();
                    double dt_l = now_us(t1, t2); us_lone += dt_l; ++n_lone; ++n_ops_run;
                    auto& lm = lone_map[ops()[op_pos].op_name]; ++lm.first; lm.second += dt_l;
                } else {
                    ran = (async_coll ? flush_pending_chains(false) : drain()) && run_op(op_pos);
                    if (ran && async_coll && port.has_async_chain()) {
                        hook_async_launched = true;
                    }
                }
            }
        } else {
            const bool force_async =
                !use_async && zero_drain_replace &&
                (replace_async_active ||
                 (!syncs(seg_end - 1u) && !async_afters(seg_end - 1u) && next_is_async_replace(seg_end)));
            if (cb_stats) {
                auto t0 = std::chrono::steady_clock::now();
                ran = run_chain(op_pos, seg_end, force_async);
                us_chain += now_us(t0, std::chrono::steady_clock::now());
                ++n_chains; n_ops_run += (seg_end - op_pos);
            } else {
                ran = run_chain(op_pos, seg_end, force_async);
            }
            op_pos = seg_end - 1u;
        }
        const bool do_sync  = syncs(op_pos);
        const bool do_async = !do_sync && async_afters(op_pos);
        if (!ran) return abandon();
        if (do_sync) {
            if (cb_stats) {
                auto t0 = std::chrono::steady_clock::now();
                bool okd = drain();
                us_drain += now_us(t0, std::chrono::steady_clock::now()); ++n_drains; ++n_syncs;
                if (!okd) return abandon();
            } else if (!drain()) {
                return abandon();
            }
        } else if (do_async) {
            if (!flush_pending_chains(false)) {
                return abandon();
            }
        }
        if (cb_stats) {
            auto t0 = std::chrono::steady_clock::now();
            bool oka = after_op(op_pos);
            us_after += now_us(t0, std::chrono::steady_clock::now());
            if (!oka) return abandon();
        } else if (!after_op(op_pos)) {
            return abandon();
        }
        if (do_async && port.has_async_chain()) {
            hook_async_launched = true;
        }
    }
    if (cb_stats) {
        auto t0 = std::chrono::steady_clock::now();
        bool okd = drain();
        auto t1 = std::chrono::steady_clock::now();
        us_drain += now_us(t0, t1); ++n_drains;
        if (!okd) return abandon();
        static std::atomic<uint64_t> printed{0};
        const uint64_t c = printed.fetch_add(1, std::memory_order_relaxed);
        if (c < 40 || (c % 50) == 0) {
            double tot_ms = now_us(step_t0, t1) / 1000.0;
            std::fprintf(stderr, "[CB_STATS] c=%llu total_ops=%zu run=%llu skip=%llu chains=%llu lone=%llu drains=%llu syncs=%llu sync_flushes=%llu async_flushes=%llu host_spills=%llu tot=%.2fms chain=%.2fms drain=%.2fms lone=%.2fms after=%.2fms\n",
                (unsigned long long)c, ops().size(), (unsigned long long)n_ops_run, (unsigned long long)n_skips,
                (unsigned long long)n_chains, (unsigned long long)n_lone, (unsigned long long)n_drains, (unsigned long long)n_syncs,
                (unsigned long long)sync_flushes, (unsigned long long)async_flushes, (unsigned long long)step_chain_host_spills,
                tot_ms, us_chain/1000.0, us_drain/1000.0, us_lone/1000.0, us_after/1000.0);
            if (c == 4 || c == 26 || c == 50 || c == 100) {
                std::vector<std::tuple<double, uint64_t, std::string>> v;
                for (auto& [k, p] : lone_map) v.emplace_back(p.second, p.first, k);
                std::sort(v.begin(), v.end(), [](auto& a, auto& b){ return std::get<0>(a) > std::get<0>(b); });
                for (size_t i = 0; i < v.size() && i < 10; ++i) std::fprintf(stderr, "  [LONE c=%llu] %-28s n=%3llu %.2fms\n", (unsigned long long)c, std::get<2>(v[i]).c_str(), (unsigned long long)std::get<1>(v[i]), std::get<0>(v[i])/1000.0);
            }
        }
    } else if (!drain()) {
        return abandon();
    }
    finish(step_t0);
    return true;
}

bool StepExecutor::LiveDispatch::run_family_timed(std::chrono::steady_clock::time_point step_t0) {
    struct FamilyTiming {
        uint64_t count    = 0ull;
        double   total_us = 0.0;
    };
    std::unordered_map<std::string, FamilyTiming> families;
    families.reserve(32u);
    uint64_t op_count = 0ull;
    for (size_t op_pos = 0u; op_pos < ops().size(); ++op_pos) {
        if (aborted_before(ops()[op_pos])) {
            return abandon();
        }
        if (const size_t skip = skip_span(op_pos); skip > 0u) {
            op_pos += skip - 1u;
            continue;
        }
        if (expanded(op_pos) && !bufs.op_hooks.replace_fn) {
            const auto op_t0 = std::chrono::steady_clock::now();
            const bool ran   = drain() && run_chain(op_pos, op_pos + 1u) && drain();
            const double elapsed_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - op_t0).count();
            const std::string family = step_op_family(ops()[op_pos].op_name);
            FamilyTiming& timing = families[family];
            timing.count += 1ull;
            timing.total_us += elapsed_us;
            op_count += 1ull;
            if (!ran) {
                return abandon();
            }
            continue;
        }
        if (replaced(op_pos) || (expanded(op_pos) && bufs.op_hooks.replace_fn)) {
            const auto op_t0 = std::chrono::steady_clock::now();
            bool ran = drain() && bufs.op_hooks.replace_fn(ops()[op_pos], &err);
            if (ran && port.has_async_chain()) {
                hook_async_launched = true;
                ran = drain();
            }
            const double elapsed_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - op_t0).count();
            const std::string family = step_op_family(ops()[op_pos].op_name);
            FamilyTiming& timing = families[family];
            timing.count += 1ull;
            timing.total_us += elapsed_us;
            op_count += 1ull;
            if (!ran) {
                fail("op hook replace failed on " + ops()[op_pos].op_name + ": " + err);
                return abandon();
            }
            continue;
        }
        const auto op_t0  = std::chrono::steady_clock::now();
        const bool ran    = drain() && run_op(op_pos);
        const bool synced = ran && (!syncs(op_pos) || drain());
        const bool after  = synced && after_op(op_pos);
        if (after && port.has_async_chain() && (async_afters(op_pos) || bufs.op_hooks.after)) {
            hook_async_launched = true;
            if (!drain()) {
                return abandon();
            }
        }
        const double elapsed_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - op_t0).count();
        const StepOpKind kind = ops()[op_pos].op_kind;
        const std::string family = kind == StepOpKind::ALLREDUCE_SHM ? "ALLREDUCE_SHM"
                                 : kind == StepOpKind::ALLREDUCE_NIC ? "ALLREDUCE_NIC"
                                                                    : step_op_family(ops()[op_pos].op_name);
        FamilyTiming& timing = families[family];
        timing.count += 1ull;
        timing.total_us += elapsed_us;
        op_count += 1ull;
        if (!ran || !after) {
            return abandon();
        }
    }
    if (!drain()) {
        return abandon();
    }
    const auto step_t1 = std::chrono::steady_clock::now();
    finish(step_t0);
    std::vector<std::pair<std::string, FamilyTiming>> sorted(families.begin(), families.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.second.total_us != b.second.total_us ? a.second.total_us > b.second.total_us : a.first < b.first;
    });
    const uint32_t fam_rows   = req.decode_rows + req.prefill_chunk_tokens;
    const uint32_t fam_bucket = padded_row_bucket(fam_rows);
    if (ex.config_.rank == 0u) {
        const size_t limit = std::min<size_t>(30u, sorted.size());
        for (size_t i = 0u; i < limit; ++i) {
            std::fprintf(stderr, "[FAM b=%u rows=%u] %s count=%llu total_us=%.3f\n", fam_bucket, fam_rows,
                         sorted[i].first.c_str(), static_cast<unsigned long long>(sorted[i].second.count),
                         sorted[i].second.total_us);
        }
        const double step_ms = std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
        std::fprintf(stderr, "[FAM_TOTAL b=%u rows=%u] step=%llu step_ms=%.3f ops=%llu\n", fam_bucket, fam_rows,
                     static_cast<unsigned long long>(req.step_id), step_ms,
                     static_cast<unsigned long long>(op_count));
    }
    return true;
}

// One wait for every async chain in flight (the last one's completion covers the earlier ones), then their cache
// entries are let go. True at once with none in flight, so synchronous chains never wait here.
bool StepExecutor::LiveDispatch::flush_pending_chains(bool for_sync_drain) {
    if (pending_chains.empty()) {
        return true;
    }
    std::vector<const ::ge::PreparedChain*> ptrs;
    ptrs.reserve(pending_chains.size());
    for (const auto& e : pending_chains) ptrs.push_back(&e->chain);
    const bool ok = port.launch_chains_batch_async(ptrs.data(), ptrs.size(), &err);
    for (auto& e : pending_chains) in_flight.push_back(std::move(e));
    pending_chains.clear();
    if (!ok) {
        return fail("launch_chains_batch_async failed: " + err);
    }
    if (!for_sync_drain) {
        async_flushes += 1ull;
    }
    return true;
}

bool StepExecutor::LiveDispatch::drain() {
    if (!flush_pending_chains(/*for_sync_drain=*/true)) {
        in_flight.clear();
        hook_async_launched  = false;
        replace_async_active = false;
        return false;
    }
    if (in_flight.empty() && !hook_async_launched) {
        replace_async_active = false;
        return true;
    }
    const bool ok = port.wait_chain(&err);
    in_flight.clear();
    hook_async_launched  = false;
    replace_async_active = false;
    if (!ok) {
        return fail("wait_chain failed with async chains in flight: " + err);
    }
    sync_flushes += 1ull;
    return true;
}

// The step ends early: its async chains are still waited on before their entries go, the first error kept first.
bool StepExecutor::LiveDispatch::abandon() {
    pending_chains.clear();
    if (!in_flight.empty() || hook_async_launched) {
        std::string wait_err;
        if (!port.wait_chain(&wait_err)) {
            trace.errors.push_back("wait_chain failed after the step ended early: " + wait_err);
        }
        in_flight.clear();
        hook_async_launched = false;
    }
    replace_async_active = false;
    return false;
}

bool StepExecutor::LiveDispatch::skipped(size_t op_pos) const {
    return bufs.op_hooks.skip && bufs.op_hooks.skip(ops()[op_pos]);
}

bool StepExecutor::LiveDispatch::replaced(size_t op_pos) const {
    return bufs.op_hooks.replace_pred && bufs.op_hooks.replace_fn && bufs.op_hooks.replace_pred(ops()[op_pos]);
}

bool StepExecutor::LiveDispatch::replace_is_async_op(size_t op_pos) const {
    return bufs.op_hooks.replace_is_async ||
           (bufs.op_hooks.replace_async_pred && bufs.op_hooks.replace_async_pred(ops()[op_pos]));
}

bool StepExecutor::LiveDispatch::next_is_async_replace(size_t pos) const {
    if (!zero_drain_replace) {
        return false;
    }
    while (pos < ops().size()) {
        if (const size_t skip = skip_span(pos); skip > 0u) {
            pos += skip;
            continue;
        }
        const bool use_exp = use_chain && expanded(pos);
        return !use_exp && (replaced(pos) || (expanded(pos) && bufs.op_hooks.replace_fn)) &&
               replace_is_async_op(pos);
    }
    return false;
}

bool StepExecutor::LiveDispatch::expanded(size_t op_pos) const {
    return bufs.op_hooks.expand_pred && bufs.op_hooks.expand_fn && bufs.op_hooks.expand_pred(ops()[op_pos]);
}

bool StepExecutor::LiveDispatch::async_collective(size_t op_pos) const {
    return bufs.op_hooks.async_collective_pred && bufs.op_hooks.async_collective_pred(ops()[op_pos]);
}

// Ops from op_pos to the end of its skip block (StepOpHooks::block), 0 outside one, never past the plan's end.
uint32_t StepExecutor::LiveDispatch::block_len(size_t op_pos) const {
    if (!bufs.op_hooks.block) {
        return 0u;
    }
    const size_t rest = ops().size() - op_pos;
    return static_cast<uint32_t>(std::min<size_t>(bufs.op_hooks.block(ops()[op_pos]), rest));
}

// Ops the hooks leave out from op_pos: 0 when it runs, its whole block when skipped inside one, else 1.
size_t StepExecutor::LiveDispatch::skip_span(size_t op_pos) const {
    if (!skipped(op_pos)) {
        return 0u;
    }
    return std::max<size_t>(1u, block_len(op_pos));
}

bool StepExecutor::LiveDispatch::syncs(size_t op_pos) const {
    return bufs.op_hooks.sync_after && bufs.op_hooks.sync_after(ops()[op_pos]);
}

bool StepExecutor::LiveDispatch::async_afters(size_t op_pos) const {
    return bufs.op_hooks.async_after && bufs.op_hooks.async_after(ops()[op_pos]);
}

// The hooks' callback once the op at `op_pos` (a lone op or a segment's last) has completed (sync_after)
// or been flushed onto the force-ordered compute0 stream (async_after).
bool StepExecutor::LiveDispatch::after_op(size_t op_pos) {
    if (!bufs.op_hooks.after || (!syncs(op_pos) && !async_afters(op_pos))) {
        return true;
    }
    return bufs.op_hooks.after(ops()[op_pos], &err)
               ? true
               : fail("op hook failed after " + ops()[op_pos].op_name + ": " + err);
}

bool StepExecutor::LiveDispatch::aborted_before(const OpDispatchRecord& op) {
    if (ex.abort_coord_ == nullptr || !ex.abort_coord_->is_aborted(req.expected_abort_epoch)) {
        return false;
    }
    trace.aborted = true;
    trace.ok      = false;
    trace.errors.push_back("StepExecutor: aborted mid-step before op " + op.op_name);
    return true;
}

// One past the last op of the chain segment that starts at op_pos: two or more consecutive TPC or MME ops while
// chains are on, ending before an op the hooks skip, right after one they sync on, and at a skip block's edge (a
// segment that starts in a block ends with it; one outside ends before the next block). op_pos itself when the op
// runs alone.
size_t StepExecutor::LiveDispatch::chain_end(size_t op_pos) const {
    const auto replaced_not_expanded = [this](size_t p) { return replaced(p) && !expanded(p); };
    const bool first_exp             = expanded(op_pos);
    if (!use_chain || (!is_chainable_op_kind(ops()[op_pos].op_kind) && !first_exp) ||
        (syncs(op_pos) && !first_exp) || replaced_not_expanded(op_pos)) {
        return op_pos;
    }
    const uint32_t own     = block_len(op_pos);
    const size_t   limit   = own > 0u ? op_pos + own : ops().size();
    size_t         seg_end = op_pos + 1u;
    if (!syncs(op_pos) && !async_afters(op_pos)) {
        while (seg_end < limit && (is_chainable_op_kind(ops()[seg_end].op_kind) || expanded(seg_end)) &&
               (own > 0u || block_len(seg_end) == 0u) && !skipped(seg_end) && !replaced_not_expanded(seg_end)) {
            ++seg_end;
            if (syncs(seg_end - 1u) || async_afters(seg_end - 1u)) {
                break;
            }
        }
    }
    static const bool single_op = [](){ const char* v = std::getenv("BANZ_CHAIN_SINGLE_OP"); return v == nullptr || v[0] != '0'; }();
    return (seg_end - op_pos >= (single_op ? 1u : 2u) || first_exp) ? seg_end : op_pos;
}

// Under a bind key, the chain kept for this segment is launched as it is (kept_chain): no template copy, address
// callback, binding or hash. Else the chain ops of ops [op_pos, seg_end) and the segment signature (position,
// length, then each op's launch signature, row balance and barrier), then the cached chain's launch.
bool StepExecutor::LiveDispatch::run_chain(size_t op_pos, size_t seg_end, bool force_async) {
    const size_t seg_len = seg_end - op_pos;
    if (bufs.tpc_bind_key != 0ull) {
        if (const std::shared_ptr<PreparedChainCacheEntry> kept = kept_chain(op_pos, seg_len); kept != nullptr) {
            return launch_entry(kept, op_pos, force_async);
        }
    }
    std::vector<::ge::MmeDescriptorTemplate> owned_tmpls;  // chain ops point into it: reserved & relocated on growth
    owned_tmpls.reserve(seg_len * 4u);
    std::vector<::ge::ChainOpSpec> chain_ops;
    chain_ops.reserve(seg_len * 2u);
    auto relocate_tmpl_ptrs = [](uintptr_t old_base, size_t old_n, const ::ge::MmeDescriptorTemplate* new_data,
                                 std::vector<::ge::ChainOpSpec>& c_ops, size_t limit_ops) noexcept {
        const uintptr_t new_base = reinterpret_cast<uintptr_t>(new_data);
        if (old_n == 0u || new_base == old_base) {
            return;
        }
        const uintptr_t old_end = old_base + old_n * sizeof(::ge::MmeDescriptorTemplate);
        for (size_t k = 0u; k < limit_ops; ++k) {
            if (c_ops[k].mme_tmpl != nullptr) {
                const uintptr_t p = reinterpret_cast<uintptr_t>(c_ops[k].mme_tmpl);
                if (p >= old_base && p < old_end) {
                    const size_t idx = (p - old_base) / sizeof(::ge::MmeDescriptorTemplate);
                    c_ops[k].mme_tmpl = new_data + idx;
                }
            }
        }
    };
    auto ensure_tmpl_room = [&relocate_tmpl_ptrs](std::vector<::ge::MmeDescriptorTemplate>& tmpls,
                                                  std::vector<::ge::ChainOpSpec>& c_ops,
                                                  size_t need) {
        if (tmpls.capacity() - tmpls.size() >= need) {
            return;
        }
        const uintptr_t old_base = reinterpret_cast<uintptr_t>(tmpls.data());
        const size_t    old_n    = tmpls.size();
        tmpls.reserve(std::max(tmpls.capacity() * 2u, tmpls.size() + need));
        relocate_tmpl_ptrs(old_base, old_n, tmpls.data(), c_ops, c_ops.size());
    };
    uint64_t seg_sig = 14695981039346656037ULL;
    fnv1a_mix_pod(seg_sig, op_pos);
    fnv1a_mix_pod(seg_sig, seg_len);
    prev_group = 0xFFu;
    group_wait = ::ge::ChainBarrierMode::kNone;
    for (size_t j = op_pos; j < seg_end; ++j) {
        const OpDispatchRecord& sop = ops()[j];
        if (expanded(j)) {
            ensure_tmpl_room(owned_tmpls, chain_ops, 16u);
            const uintptr_t pre_base = reinterpret_cast<uintptr_t>(owned_tmpls.data());
            const size_t    pre_n    = owned_tmpls.size();
            const size_t    pre_ops  = chain_ops.size();
            uint8_t         last_grp = prev_group;
            if (!bufs.op_hooks.expand_fn(sop, prev_group, owned_tmpls, chain_ops, seg_sig, last_grp, &err)) {
                return fail("op hook expand_fn failed on " + sop.op_name + ": " + err);
            }
            relocate_tmpl_ptrs(pre_base, pre_n, owned_tmpls.data(), chain_ops, pre_ops);
            const size_t added_ops = chain_ops.size() - pre_ops;
            fnv1a_mix_pod(seg_sig, added_ops);
            for (size_t k = pre_ops; k < chain_ops.size(); ++k) {
                fnv1a_mix_pod(seg_sig, chain_ops[k].wait_before);
                if (chain_ops[k].flags != 0u) {
                    fnv1a_mix_pod(seg_sig, chain_ops[k].flags);
                }
            }
            prev_group = last_grp;
            group_wait = ::ge::ChainBarrierMode::kNone;
            continue;
        }
        ::ge::ChainOpSpec cop{};
        cop.signal_after = true;
        if (sop.op_kind == StepOpKind::MME) {
            ensure_tmpl_room(owned_tmpls, chain_ops, 1u);
        }
        const bool built = sop.op_kind == StepOpKind::MME ? chain_mme(sop, owned_tmpls, cop, seg_sig)
                                                          : chain_tpc(sop, cop, seg_sig);
        if (!built) {
            return false;
        }
        fnv1a_mix_pod(seg_sig, cop.wait_before);
        if (cop.flags != 0u) {
            fnv1a_mix_pod(seg_sig, cop.flags);  // pipelined tiles only: a serial chain hashes as it always did
        }
        chain_ops.push_back(std::move(cop));
    }
    if (chain_ops.empty()) {
        return true;
    }
    return launch_chain(op_pos, seg_len, seg_sig, chain_ops, force_async);
}

ChainBarrier chain_barrier(const OpDispatchRecord& op, uint8_t prev_group, ::ge::ChainBarrierMode lead_wait) noexcept {
    const bool     piped = op.tile_pipe != TilePipe::kOff && op.tile_bank != 0u && prev_group != 0xFFu;
    const TilePipe pipe  = piped ? op.tile_pipe : TilePipe::kOff;
    switch (pipe) {
    case TilePipe::kExpandLead:
        return {::ge::ChainBarrierMode::kWaitMme, false};
    case TilePipe::kExpandSibling:
        return {lead_wait, true};
    case TilePipe::kMmeSibling:
        return {::ge::ChainBarrierMode::kWaitTpc, true};
    case TilePipe::kMmeLead:
        return {::ge::ChainBarrierMode::kWaitTpc, false};
    default:
        break;
    }
    const ::ge::ChainBarrierMode serial = prev_group == ::ge::kScalGroupMme   ? ::ge::ChainBarrierMode::kWaitMme
                                          : prev_group == ::ge::kScalGroupTpc ? ::ge::ChainBarrierMode::kWaitTpc
                                                                              : ::ge::ChainBarrierMode::kNone;
    return {serial, false};
}

// chain_barrier of `op` into `cop`; group_wait keeps the wait of the barrier group's lead.
void StepExecutor::LiveDispatch::set_barrier(const OpDispatchRecord& op, ::ge::ChainOpSpec& cop) {
    const ChainBarrier b = chain_barrier(op, prev_group, group_wait);
    cop.wait_before      = b.wait;
    if (b.same_group) {
        cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
    } else {
        group_wait = b.wait;
    }
}

// An MME chain op: the cached template (RMW add when fused) kept in `owned`, A the activations, B the weight, C the
// output or the residual. Its barrier: set_barrier.
bool StepExecutor::LiveDispatch::chain_mme(const OpDispatchRecord& op, std::vector<::ge::MmeDescriptorTemplate>& owned,
                                           ::ge::ChainOpSpec& cop, uint64_t& seg_sig) {
    cop.engine_group = ::ge::kScalGroupMme;
    set_barrier(op, cop);
    owned.push_back(*ex.mme_cache_.lookup(op.mme_shape));
    ::ge::MmeDescriptorTemplate& tmpl = owned.back();
    if (op.rmw_fused) {
        enable_rmw_bf16_add_all(tmpl);
    }
    const uint64_t w_va   = resolve_weight_va(op, bufs);
    uint64_t       a_va   = 0ull;
    uint64_t       out_va = 0ull;
    if (!mme_addrs(op, a_va, out_va)) {
        return false;
    }
    cop.mme_tmpl   = &tmpl;
    cop.mme_addr_a = a_va;
    cop.mme_addr_b = w_va;
    cop.mme_addr_c = out_va;
    fnv1a_mix_pod(seg_sig, hash_mme_launch_sig(tmpl, op.rmw_fused, a_va, w_va, out_va));
    prev_group = ::ge::kScalGroupMme;
    return true;
}

// A TPC chain op: its bound launch and binned row balance. Its barrier: set_barrier.
bool StepExecutor::LiveDispatch::chain_tpc(const OpDispatchRecord& op, ::ge::ChainOpSpec& cop, uint64_t& seg_sig) {
    const ::ge::TpcLaunchParams* launch = bound_launch(op);
    if (launch == nullptr) {
        return false;
    }
    cop.engine_group = ::ge::kScalGroupTpc;
    set_barrier(op, cop);
    cop.tpc         = *launch;
    cop.row_balance = resolve_binned_row_balance(port, cop.tpc);
    fnv1a_mix_pod(seg_sig, binds->sigs[op.dispatch_idx]);
    fnv1a_mix_pod(seg_sig, cop.row_balance.lane);
    fnv1a_mix_pod(seg_sig, cop.row_balance.peer_rows);
    fnv1a_mix_pod(seg_sig, cop.row_balance.mode);
    prev_group = ::ge::kScalGroupTpc;
    return true;
}

// The chain cache key of a segment: padded row bucket and start op_pos (seg_len is validated on the entry
// so varying sparse-MoE active run lengths replace in place instead of leaking O(N^2) slab entries).
uint64_t StepExecutor::LiveDispatch::segment_key(size_t op_pos, size_t /*seg_len*/) const noexcept {
    return (static_cast<uint64_t>(row_bucket & 0xFFFFu) << 48u) | (static_cast<uint64_t>(op_pos) & 0xFFFFFFFFFFFFull);
}

// True when `entry` was prepared or last checked in full for this step's port, bind key, plan, registry reload and
// icache mode: then the same ops bind the same launches (LiveStepBuffers::tpc_bind_key) and it may launch unchecked.
bool StepExecutor::LiveDispatch::chain_fits(const PreparedChainCacheEntry& entry) const noexcept {
    return entry.chain.valid() && entry.owner == &port && entry.bind_key != 0ull &&
           entry.bind_key == bufs.tpc_bind_key && entry.plan_key == plan_key && entry.plan_epoch == ex.plan_epoch_ &&
           entry.registry_epoch == registry_epoch && entry.cold_icache == !levers.warm_tpc_icache;
}

void StepExecutor::LiveDispatch::stamp_chain(PreparedChainCacheEntry& entry) const noexcept {
    entry.bind_key       = bufs.tpc_bind_key;
    entry.plan_key       = plan_key;
    entry.plan_epoch     = ex.plan_epoch_;
    entry.registry_epoch = registry_epoch;
    entry.cold_icache    = !levers.warm_tpc_icache;
}

// The kept chain of a segment when it fits this step (chain_fits) under the port's current kernel epoch, else
// nullptr: the segment is then built and checked in full, and launch_chain frees chains of an older epoch.
std::shared_ptr<PreparedChainCacheEntry> StepExecutor::LiveDispatch::kept_chain(size_t op_pos, size_t seg_len) const {
    std::shared_lock<std::shared_mutex> lock(aux_state_mutex());
    const auto&                 map = aux_state_map();
    const auto                  aux = map.find(&ex);
    if (aux == map.end() || aux->second.chain_kernel_epoch != port.kernel_epoch()) {
        return nullptr;
    }
    const auto it = aux->second.chain_cache.find(segment_key(op_pos, seg_len));
    if (it == aux->second.chain_cache.end() || it->second->seg_len != seg_len || !chain_fits(*it->second)) {
        return nullptr;
    }
    touch_chain_locked(*it->second);
    return it->second;
}

// One launch of a prepared chain (async when the step allows it); the segment's head op names it in errors.
bool StepExecutor::LiveDispatch::launch_entry(const std::shared_ptr<PreparedChainCacheEntry>& entry, size_t op_pos,
                                              bool force_async) {
    if (entry->spilled_from_slab) {
        step_chain_host_spills += 1ull;
    }
    if (use_async || force_async) {
        return launch_async(entry, op_pos);
    }
    if ((!in_flight.empty() || !pending_chains.empty() || hook_async_launched) && !drain()) {
        return false;
    }
    if (!port.launch_chain_sync(entry->chain, nullptr, &err)) {
        return fail("launch_chain_sync failed at op " + ops()[op_pos].op_name + ": " + err);
    }
    chain_launches += 1ull;
    sync_flushes += 1ull;
    return true;
}

// An async chain launch, its cache entry held in flight until the next drain (a cache replacement or epoch free
// cannot free a chain the card still runs); a full run of kMaxAsyncChains is drained first.
bool StepExecutor::LiveDispatch::launch_async(const std::shared_ptr<PreparedChainCacheEntry>& entry, size_t op_pos) {
    static const bool batch_ccb = []() {
        const char* v = std::getenv("BANZ_CHAIN_BATCH_CCB");
        return v == nullptr || v[0] != '0';
    }();
    if (in_flight.size() + pending_chains.size() >= kMaxAsyncChains && !drain()) {
        return false;
    }
    if (batch_ccb) {
        pending_chains.push_back(entry);
        chain_launches += 1ull;
        if (pending_chains.size() >= 16u && !flush_pending_chains(/*for_sync_drain=*/false)) {
            return false;
        }
        return true;
    }
    if (!port.launch_chain_async(entry->chain, &err)) {
        return fail("launch_chain_async failed at op " + ops()[op_pos].op_name + ": " + err);
    }
    in_flight.push_back(entry);
    chain_launches += 1ull;
    async_flushes += 1ull;
    return true;
}

// The segment's PreparedChain, cached by segment_key: prepared again after a kernel epoch bump or when the signature
// changed (prepare_entry, which makes room when the card has none), stamped for later steps under the same bind key
// (chain_fits), kept least recently used first out (keep_chain), then launched.
bool StepExecutor::LiveDispatch::launch_chain(size_t op_pos, size_t seg_len, uint64_t seg_sig,
                                              const std::vector<::ge::ChainOpSpec>& chain_ops, bool force_async) {
    const uint64_t cur_epoch = port.kernel_epoch();
    if ((!in_flight.empty() && in_flight.back()->chain.kernel_epoch != cur_epoch) ||
        (!pending_chains.empty() && pending_chains.back()->chain.kernel_epoch != cur_epoch)) {
        if (!drain()) return false;
    }
    if (false) {
        return false;  // a kernel epoch bump frees every kept chain below: none may be in flight then
    }
    std::shared_ptr<PreparedChainCacheEntry> entry = cached_chain(op_pos, seg_len, seg_sig, cur_epoch);
    if (entry == nullptr) {
        entry = prepare_entry(chain_ops, op_pos, seg_sig);
        if (entry == nullptr) {
            return false;
        }
        entry->seg_len = static_cast<uint32_t>(seg_len);
        keep_chain(op_pos, seg_len, entry);
    }
    return launch_entry(entry, op_pos, force_async);
}

// The kept chain of the segment while its signature holds, touched as just used, else nullptr: a stale one is let go
// first (freed now unless a step holds it in flight), so its image room is free for the new one. A kernel epoch bump
// frees every chain kept under the old epoch.
std::shared_ptr<PreparedChainCacheEntry> StepExecutor::LiveDispatch::cached_chain(size_t op_pos, size_t seg_len,
                                                                                  uint64_t seg_sig, uint64_t epoch) {
    std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
    auto&                       aux = aux_state_map()[&ex];
    if (aux.chain_kernel_epoch != 0ull && aux.chain_kernel_epoch != epoch) {
        free_aux_chains_locked(aux);
    }
    aux.chain_kernel_epoch = epoch;
    const auto it          = aux.chain_cache.find(segment_key(op_pos, seg_len));
    if (it == aux.chain_cache.end()) {
        return nullptr;
    }
    if (it->second->seg_len != seg_len || it->second->signature != seg_sig || !it->second->chain.valid()) {
        aux.chain_cache.erase(it);
        return nullptr;
    }
    stamp_chain(*it->second);
    touch_chain_locked(*it->second);
    return it->second;
}

// A new chain of the segment's ops. When the card has no chain image room left (chain_out_of_room), make_chain_room
// frees the least recently launched chains and the prepare runs again, until it succeeds or nothing is left to free:
// then the step fails with the card's error. Prepared outside the cache lock, so other ranks' steps never wait on it.
std::shared_ptr<PreparedChainCacheEntry> StepExecutor::LiveDispatch::prepare_entry(
    const std::vector<::ge::ChainOpSpec>& chain_ops, size_t op_pos, uint64_t seg_sig) {
    ::ge::ChainBuildOptions build_opts{};
    build_opts.in_chain_sob_reset  = true;
    build_opts.initial_cold_icache = !levers.warm_tpc_icache;
    build_opts.enable_qman_delta_compaction = delta_chains;
    static const bool chain_turbo = []() {
        const char* v = std::getenv("BANZ_CHAIN_TURBO");
        return v != nullptr && v[0] == '1';
    }();
    if (chain_turbo) {
        build_opts.enable_tpc_shadow_preload_fix = true;
        build_opts.enable_mme_hw_autosignal      = true;
        build_opts.enable_qman_compaction        = true;
    }
    static const bool mme_b2b = []() {
        const char* v = std::getenv("BANZ_CHAIN_MME_B2B");
        return v != nullptr && v[0] == '1';
    }();
    if (mme_b2b) {
        build_opts.enable_mme_b2b_no_eb = true;
    }
    auto entry       = std::make_shared<PreparedChainCacheEntry>();
    entry->owner     = &port;
    entry->device    = port_device(port);
    entry->signature = seg_sig;
    while (!port.prepare_chain(chain_ops, entry->chain, build_opts, &err)) {
        const std::string why = err;
        if (!chain_out_of_room(why) || !make_chain_room(entry->device)) {
            fail("prepare_chain failed at op " + ops()[op_pos].op_name + ": " + why);
            return nullptr;
        }
    }
    if (const uint64_t spilled_imgs = count_chain_slab_spills(port, entry->chain); spilled_imgs > 0ull) {
        entry->spilled_from_slab = true;
        note_chain_host_spills(spilled_imgs);
    }
    return entry;
}

// Room for one more chain on `device`: the step's async chains drained first (a chain in flight frees nothing and
// must never be freed), then the least recently launched chains on the card that no step holds. False when the drain
// fails or none is left to free.
bool StepExecutor::LiveDispatch::make_chain_room(const void* device) {
    if (!drain()) {
        return false;
    }
    uint64_t freed = 0ull;
    {
        std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
        static std::atomic<bool> logged_once{false};
        if (!logged_once.exchange(true, std::memory_order_relaxed)) {
            std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> by_bucket;
            for (const auto& [exec_p, st] : aux_state_map()) {
                for (const auto& [key, ent] : st.chain_cache) {
                    if (ent->device != device) continue;
                    auto& acc = by_bucket[key_row_bucket(key)];
                    acc.first  += 1ull;
                    acc.second += uint64_t(ent->chain.tpc_image_bytes) + uint64_t(ent->chain.mme_image_bytes);
                }
            }
            std::fprintf(stderr, "[CHAIN_EVICT_DIAG] first eviction on device=%p (cur_bucket=%u):", device, row_bucket);
            for (const auto& [rb, p] : by_bucket) {
                std::fprintf(stderr, " b=%u(n=%llu,%.1fMiB)", rb,
                             static_cast<unsigned long long>(p.first), double(p.second) / (1024.0 * 1024.0));
            }
            std::fprintf(stderr, "\n");
        }
        freed = free_oldest_chains_locked(device, port);
    }
    note_chain_evictions(freed);
    return freed > 0ull;
}

// A new chain into the executor's cache, stamped and touched, then the cache trimmed to its cap (chain_cache_cap) and
// the prepare counted (note_chain_prepared: the [STATS] line with the chains kept).
void StepExecutor::LiveDispatch::keep_chain(size_t op_pos, size_t seg_len,
                                            const std::shared_ptr<PreparedChainCacheEntry>& entry) {
    uint64_t dropped = 0ull;
    {
        std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
        auto&                       aux = aux_state_map()[&ex];
        stamp_chain(*entry);
        touch_chain_locked(*entry);
        aux.chain_cache.insert_or_assign(segment_key(op_pos, seg_len), entry);
        dropped = trim_to_cap_locked(aux, cache_cap, entry.get());
    }
    note_chain_evictions(dropped);
    note_chain_prepared();
}

// One op outside a chain, then its time into the layer timing when timing is on (the launch's own time, else wall);
// the op's own elapsed_us only when the trace holds a copy of the records.
bool StepExecutor::LiveDispatch::run_op(size_t op_pos) {
    const OpDispatchRecord& op    = ops()[op_pos];
    const bool              timed = ex.config_.enable_layer_timing;
    const auto op_t0 = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    double     op_us = 0.0;
    if (!issue(op, op_us)) {
        return false;
    }
    if (timed) {
        if (op_us <= 0.0) {
            op_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - op_t0).count();
        }
        if (copy_ops) {
            trace.ops[op_pos].elapsed_us = op_us;
        }
        trace.layer_elapsed_us[op.layer_idx] += op_us;
    }
    return true;
}

bool StepExecutor::LiveDispatch::issue(const OpDispatchRecord& op, double& op_us) {
    switch (op.op_kind) {
        case StepOpKind::TPC:
        case StepOpKind::MTP_VERIFY: return issue_tpc(op, op_us);
        case StepOpKind::MME: return issue_mme(op, op_us);
        case StepOpKind::PDMA_ENGRAM: return issue_pdma(op, op_us);
        case StepOpKind::ALLREDUCE_NIC: return issue_allreduce_nic(op);
        case StepOpKind::EDMA_SRAM:
            if (bufs.edma_cb && !bufs.edma_cb(op, &err)) {
                return fail("edma_cb failed for " + op.op_name + ": " + err);
            }
            return true;
        case StepOpKind::ALLREDUCE_SHM:
            if (!bufs.collective_cb(op, bufs.act_out_va, &err)) {
                return fail("collective_cb(SHM) failed for " + op.op_name + ": " + err);
            }
            return true;
    }
    return true;
}

// The launches this step binds into: the plan's kept ones under the caller's bind key (started over when the key,
// the kernel epoch or the plan's size changed), else a fresh set for this step alone.
void StepExecutor::LiveDispatch::pick_bindings() {
    const uint64_t epoch = port.kernel_epoch();
    const size_t   n     = ops().size();
    if (bufs.tpc_bind_key != 0ull) {
        if (ex.kept_binds_.find(plan_key) == ex.kept_binds_.end() && ex.kept_binds_.size() >= kMaxReusedPlans) {
            ex.kept_binds_.clear();
        }
        binds = &ex.kept_binds_[plan_key];
    } else {
        binds = &local;
    }
    KeptBindings& k = *binds;
    if (binds == &local || k.bind_key != bufs.tpc_bind_key || k.kernel_epoch != epoch ||
        k.registry_epoch != registry_epoch || k.params.size() != n) {
        k                = KeptBindings{};
        k.bind_key       = bufs.tpc_bind_key;
        k.kernel_epoch   = epoch;
        k.registry_epoch = registry_epoch;
        k.params.resize(n);
        k.sigs.assign(n, 0ull);
        k.bound.assign(n, 0u);
    }
}

// Binds every TPC launch of the step before its first launch, so a kernel the binder cannot bind ends the step with
// nothing launched (recheck g3): the path of a caller that gives no bind key.
bool StepExecutor::LiveDispatch::bind_all() {
    for (size_t pos = 0u; pos < ops().size(); ++pos) {
        const OpDispatchRecord& op  = ops()[pos];
        const bool              tpc = op.op_kind == StepOpKind::TPC || op.op_kind == StepOpKind::MTP_VERIFY;
        if (op.dispatch_idx != pos) {
            return fail("StepExecutor: plan op " + op.op_name + " has dispatch index " +
                        std::to_string(op.dispatch_idx) + " at position " + std::to_string(pos) +
                        " (compile_step_plan numbers ops in order)");
        }
        if (tpc && !expanded(pos) && !replaced(pos) && !bind_at(pos)) {
            return false;
        }
    }
    return true;
}

// The launch at plan position `pos`, bound once: kept with its launch signature, so a later step of the same plan
// and bind key reuses both.
bool StepExecutor::LiveDispatch::bind_at(size_t pos) {
    KeptBindings& k = *binds;
    if (k.bound[pos] != 0u) {
        return true;
    }
    if (!tpc_params(ops()[pos], k.params[pos])) {
        k.params[pos] = ::ge::TpcLaunchParams{};
        return false;
    }
    k.sigs[pos]  = hash_tpc_launch_sig(k.params[pos]);
    k.bound[pos] = 1u;
    k.count += 1u;
    bind_calls += 1ull;
    return true;
}

// The bound launch of `op` (bound now when it was not), or nullptr after fail when the binder refuses or the op is
// not at its plan position (compile_step_plan numbers ops in order).
const ::ge::TpcLaunchParams* StepExecutor::LiveDispatch::bound_launch(const OpDispatchRecord& op) {
    const size_t pos = op.dispatch_idx;
    if (pos >= ops().size() || &ops()[pos] != &op) {
        fail("StepExecutor: plan op " + op.op_name + " is not at its dispatch index " + std::to_string(pos));
        return nullptr;
    }
    return bind_at(pos) ? &binds->params[pos] : nullptr;
}

// A TPC launch of `op`: the kernel slot's text, VLM size and code hash, the compiled grid, then the tensors and grid
// of bind_tpc_launch.
bool StepExecutor::LiveDispatch::tpc_params(const OpDispatchRecord& op, ::ge::TpcLaunchParams& params) {
    const ::ge::TpcKernelSlot* slot = ex.tpc_registry_.find(op.tpc_kernel_name);
    params.kernel_text_hbm_va = slot->hbm_va;
    params.small_vlm          = slot->image.small_vlm;  // honor `.tpc_metadata[4]`
    params.code_hash          = (slot->code_hash != 0ull) ? slot->code_hash : slot->fnv1a_hash;
    params.grid_size[0]       = op.tpc_grid_x;
    params.box_size[0]        = 1u;
    if (!bind_tpc_launch(op, bufs, params, &err)) {
        return fail("tpc_params_cb failed for " + op.op_name + ": " + err);
    }
    return true;
}

// The MME's A and C: from mme_addrs_cb (the step's activation plan) when set; else the activations in, and for C the
// residual for a fused RMW add or the activations out. Never act_out with RMW add on.
bool StepExecutor::LiveDispatch::mme_addrs(const OpDispatchRecord& op, uint64_t& a_va, uint64_t& out_va) {
    if (bufs.mme_addrs_cb) {
        return bufs.mme_addrs_cb(op, a_va, out_va, &err) ? true
                                                         : fail("mme_addrs_cb failed for " + op.op_name + ": " + err);
    }
    if (op.rmw_fused && bufs.residual_va == 0ull) {
        return fail("rmw_fused MME op missing residual_va: " + op.op_name);
    }
    a_va   = bufs.act_in_va;
    out_va = op.rmw_fused ? bufs.residual_va : bufs.act_out_va;
    return true;
}

// The prepared path of one op: its cached PreparedLaunch for (dispatch index, kernel epoch), freed and prepared again
// when the launch signature changed, then launched. `kernel_hash` is the TPC kernel's code hash to check; MME launches
// check the hash their own preparation recorded.
template <typename Prepare>
bool StepExecutor::LiveDispatch::launch_prepared(const OpDispatchRecord& op, uint64_t sig, const char* prepare_name,
                                                 const char* kind, Prepare&& prepare,
                                                 std::optional<uint64_t> kernel_hash, ::ge::LaunchTimingUs* timing) {
    const uint64_t cur_epoch = port.kernel_epoch();
    if (cur_epoch != ex.cached_kernel_epoch_) {
        ex.clear_prepared_cache();
        ex.cached_kernel_epoch_ = cur_epoch;
    }
    const PreparedCacheKey key{op.dispatch_idx, cur_epoch, row_bucket};
    auto&                  entry = ex.prepared_cache_[key];
    if (!entry.launch.valid() || entry.signature != sig) {
        port.free_prepared_launch(entry.launch);
        if (!prepare(entry.launch)) {
            ex.prepared_cache_.erase(key);
            return fail(std::string(prepare_name) + " failed for " + op.op_name + ": " + err);
        }
        entry.signature = sig;
    }
    if (!port.launch_prepared_sync(entry.launch, timing, &err, kernel_hash.value_or(entry.launch.code_hash))) {
        return fail("launch_prepared_sync(" + std::string(kind) + ") failed for " + op.op_name + ": " + err);
    }
    return true;
}

bool StepExecutor::LiveDispatch::issue_tpc(const OpDispatchRecord& op, double& op_us) {
    const ::ge::TpcLaunchParams* launch = bound_launch(op);
    if (launch == nullptr) {
        return false;
    }
    const ::ge::TpcLaunchParams& params = *launch;
    ::ge::LaunchTimingUs         lt{};
    ::ge::LaunchTimingUs*        timing = ex.config_.enable_layer_timing ? &lt : nullptr;
    if (ex.config_.use_prepared_launches) {
        const auto prepare = [&](::ge::PreparedLaunch& out) {
            return port.prepare_tpc_launch(params, out, &err, /*invalidate_icache=*/true);
        };
        if (!launch_prepared(op, binds->sigs[op.dispatch_idx], "prepare_tpc_launch", "TPC", prepare, params.code_hash,
                             timing)) {
            return false;
        }
    } else if (!port.launch_tpc_sync(params, timing, &err)) {
        return fail("launch_tpc_sync failed for " + op.op_name + ": " + err);
    }
    if (timing != nullptr) {
        op_us = lt.total_us;
    }
    return true;
}

bool StepExecutor::LiveDispatch::issue_mme(const OpDispatchRecord& op, double& op_us) {
    ::ge::MmeDescriptorTemplate tmpl = *ex.mme_cache_.lookup(op.mme_shape);
    if (op.rmw_fused) {
        enable_rmw_bf16_add_all(tmpl);
    }
    const uint64_t w_va   = resolve_weight_va(op, bufs);
    uint64_t       a_va   = 0ull;
    uint64_t       out_va = 0ull;
    if (!mme_addrs(op, a_va, out_va)) {
        return false;
    }
    ::ge::LaunchTimingUs  lt{};
    ::ge::LaunchTimingUs* timing = ex.config_.enable_layer_timing ? &lt : nullptr;
    if (ex.config_.use_prepared_launches) {
        const auto prepare = [&](::ge::PreparedLaunch& out) {
            return port.prepare_mme_launch(tmpl, a_va, w_va, out_va, out, &err);
        };
        const uint64_t sig = hash_mme_launch_sig(tmpl, op.rmw_fused, a_va, w_va, out_va);
        if (!launch_prepared(op, sig, "prepare_mme_launch", "MME", prepare, std::nullopt, timing)) {
            return false;
        }
    } else if (!port.launch_mme_sync(tmpl, a_va, w_va, out_va, timing, &err)) {
        return fail("launch_mme_sync failed for " + op.op_name + ": " + err);
    }
    if (timing != nullptr) {
        op_us = lt.total_us;
    }
    return true;
}

bool StepExecutor::LiveDispatch::issue_pdma(const OpDispatchRecord& op, double& op_us) {
    if (op.est_hbm_bytes == 0ull) {
        return true;
    }
    const bool timed   = ex.config_.enable_layer_timing;
    double     pdma_us = 0.0;
    if (!port.memcpy_h2d(bufs.engram_dst_hbm_va, bufs.engram_host_dev_va, op.est_hbm_bytes,
                         timed ? &pdma_us : nullptr, &err)) {
        return fail("memcpy_h2d failed for " + op.op_name + ": " + err);
    }
    if (timed) {
        op_us = pdma_us;
    }
    return true;
}

bool StepExecutor::LiveDispatch::issue_allreduce_nic(const OpDispatchRecord& op) {
    if (bufs.collective_cb) {
        if (!bufs.collective_cb(op, bufs.act_out_va, &err)) {
            return fail("collective_cb(NIC) failed for " + op.op_name + ": " + err);
        }
        return true;
    }
    const size_t numel = static_cast<size_t>(op.rows) * static_cast<size_t>(ex.graph_.spec().hidden_size);
    if (!ex.hybrid_ar_.execute_live_nic_bf16(bufs.act_out_va, bufs.act_out_va, numel, bufs.hccl_stream, &err)) {
        return fail("execute_live_nic_bf16 failed for " + op.op_name + ": " + err);
    }
    return true;
}

void StepExecutor::LiveDispatch::finish(std::chrono::steady_clock::time_point step_t0) {
    if (chain_launches > 0ull) {
        std::unique_lock<std::shared_mutex> lock(aux_state_mutex());
        aux_state_map()[&ex].last_chain_launches = chain_launches;
    }
    trace.sync_flush_count       = sync_flushes;
    trace.async_flush_count      = async_flushes;
    trace.chain_host_spill_count = step_chain_host_spills;
    const auto step_t1           = std::chrono::steady_clock::now();
    trace.total_elapsed_us       = std::chrono::duration<double, std::micro>(step_t1 - step_t0).count();
    trace.ok                     = true;
}

void StepExecutor::run_live_step(const StepRequest& req, const LiveStepBuffers& bufs, StepExecTrace& trace,
                                 bool copy_ops) const {
    trace.step_id = req.step_id;
    trace.dry_run = false;

    // 1) Wait-free cross-rank AbortCoordinator epoch check BEFORE any hardware touch.
    if (abort_coord_ != nullptr && abort_coord_->is_aborted(req.expected_abort_epoch)) {
        trace.aborted = true;
        trace.ok      = false;
        trace.errors.push_back("StepExecutor: aborted before live dispatch (abort_epoch mismatch)");
        return;
    }

    // 2) Fail-closed card readiness & poison check.
    LaunchPort* const port = live_port();
    if (port == nullptr || !port->is_open() || port->poisoned()) {
        trace.ok = false;
        trace.errors.push_back(
            (port != nullptr && port->poisoned())
                ? "StepExecutor: DirectScalCard is poisoned (requires close() + reopen/reset)"
                : "StepExecutor: DirectScalCard is null or not open");
        return;
    }

    // 3) to 5): plan, pre-flight, levers, then the Direct-SCAL dispatch loop (chains or one launch per op).
    LiveDispatch dispatch(*this, req, bufs, *port, trace, copy_ops);
    if (dispatch.plan()) {
        dispatch.run();
    }
    last_tpc_binds_              = dispatch.binder_calls();
    last_sync_flush_count_       = dispatch.sync_flush_count();
    last_async_flush_count_      = dispatch.async_flush_count();
    last_chain_host_spill_count_ = dispatch.chain_host_spill_count();
    trace.sync_flush_count       = last_sync_flush_count_;
    trace.async_flush_count      = last_async_flush_count_;
    trace.chain_host_spill_count = last_chain_host_spill_count_;
}

StepExecTrace StepExecutor::execute_live_step(const StepRequest& req, const LiveStepBuffers& bufs) const {
    StepExecTrace trace{};
    run_live_step(req, bufs, trace, true);
    return trace;
}

bool StepExecutor::execute_live_step_status(const StepRequest& req, const LiveStepBuffers& bufs,
                                            LiveStepStatus* out) const {
    StepExecTrace trace{};  // the step's outcome only: the records stay in the kept plan
    run_live_step(req, bufs, trace, false);
    if (out != nullptr) {
        out->ok                     = trace.ok;
        out->aborted                = trace.aborted;
        out->error                  = trace.errors.empty() ? std::string() : trace.errors.front();
        out->elapsed_us             = trace.total_elapsed_us;
        out->sync_flush_count       = trace.sync_flush_count;
        out->async_flush_count      = trace.async_flush_count;
        out->chain_host_spill_count = trace.chain_host_spill_count;
    }
    return trace.ok;
}

RooflineSummary StepExecutor::compute_roofline_summary(const StepExecTrace& trace,
                                                       double wall_us_override) {
    RooflineSummary s{};
    s.active_layers      = trace.active_layers;
    s.total_model_layers = trace.total_model_layers;
    if (trace.active_layers > 0u && trace.total_model_layers > 0u) {
        s.extrapolation_factor =
            static_cast<double>(trace.total_model_layers) / static_cast<double>(trace.active_layers);
    }

    std::map<int32_t, LayerRooflineEntry> by_layer;
    double sum_op_us = 0.0;
    double sum_layer_us = 0.0;

    for (const auto& op : trace.ops) {
        const double u = (op.elapsed_us > 0.0) ? op.elapsed_us : op.est_us;
        sum_op_us         += u;
        s.total_hbm_bytes += op.est_hbm_bytes;
        s.total_flops     += op.est_flops;
        if (op.op_kind == StepOpKind::MME) {
            s.total_mme_flops += op.est_flops;
        }

        if (op.layer_idx >= 0) {
            auto& entry = by_layer[op.layer_idx];
            entry.layer_idx = op.layer_idx;
            entry.op_count += 1u;
            entry.hbm_bytes += op.est_hbm_bytes;
            entry.flops     += op.est_flops;
            if (op.op_kind == StepOpKind::MME) {
                entry.mme_flops += op.est_flops;
            }
            entry.elapsed_us += u;
            sum_layer_us     += u;
        }
    }

    const double wall_us = (wall_us_override > 0.0)
                               ? wall_us_override
                               : ((trace.total_elapsed_us > 0.0) ? trace.total_elapsed_us : sum_op_us);
    s.total_wall_us = wall_us;
    if (wall_us <= 0.0) {
        s.valid = false;
        return s;
    }

    // SI unit conversion:
    //   1 TB/s    = 1e12 B/s    = 1e6 B/us    => TB/s    = bytes / (wall_us * 1e6)
    //   1 TFLOP/s = 1e12 FLOP/s = 1e6 FLOP/us => TFLOP/s = flops / (wall_us * 1e6)
    const double denom_t = wall_us * 1e6;
    s.effective_hbm_tbs      = static_cast<double>(s.total_hbm_bytes) / denom_t;
    s.effective_mme_tflops   = s.total_mme_flops / denom_t;
    s.effective_total_tflops = s.total_flops / denom_t;
    s.pct_hbm_decode_peak    = (s.effective_hbm_tbs / kGaudi2PeakHbmDecodeTbs) * 100.0;
    s.pct_mme_fp8_peak       = (s.effective_mme_tflops / kGaudi2PeakMmeFp8Tflops) * 100.0;

    // Extrapolate active layer time to full model while preserving prologue + epilogue time.
    const double non_layer_us = std::max(0.0, sum_op_us - sum_layer_us);
    if (sum_layer_us > 0.0 && wall_us_override <= 0.0) {
        const double scale = (sum_op_us > 0.0) ? (wall_us / sum_op_us) : 1.0;
        s.extrapolated_full_wall_us = (non_layer_us + sum_layer_us * s.extrapolation_factor) * scale;
    } else {
        s.extrapolated_full_wall_us = wall_us * s.extrapolation_factor;
    }

    s.per_layer.reserve(by_layer.size());
    for (auto& kv : by_layer) {
        LayerRooflineEntry& e = kv.second;
        if (e.elapsed_us > 0.0) {
            const double ld = e.elapsed_us * 1e6;
            e.effective_hbm_tbs    = static_cast<double>(e.hbm_bytes) / ld;
            e.effective_mme_tflops = e.mme_flops / ld;
            e.pct_hbm_decode_peak  = (e.effective_hbm_tbs / kGaudi2PeakHbmDecodeTbs) * 100.0;
            e.pct_mme_fp8_peak     = (e.effective_mme_tflops / kGaudi2PeakMmeFp8Tflops) * 100.0;
        }
        if (e.elapsed_us > s.bottleneck_layer_us) {
            s.bottleneck_layer_us  = e.elapsed_us;
            s.bottleneck_layer_idx = e.layer_idx;
        }
        s.per_layer.push_back(e);
    }

    if (s.pct_hbm_decode_peak > s.pct_mme_fp8_peak * 1.15) {
        s.bottleneck_regime = "memory_bound";
    } else if (s.pct_mme_fp8_peak > s.pct_hbm_decode_peak * 1.15) {
        s.bottleneck_regime = "compute_bound";
    } else {
        s.bottleneck_regime = "balanced";
    }

    s.valid = true;
    return s;
}

} // namespace banz
