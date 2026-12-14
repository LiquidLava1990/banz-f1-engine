// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Live StepExecutor & Zero-Bubble ARC Chain Planner.

#include "banz/step_executor.hpp"
#include "banz/speed_levers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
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
    return role == "attn_o_proj" || role == "recurrent_out_proj" ||
           role == "ffn_dense_down" || role == "moe_shared_down";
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
    DirectScalCard*     owner = nullptr;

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

std::mutex& aux_state_mutex() noexcept {
    static std::mutex m;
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
        std::lock_guard<std::mutex> lock(aux_state_mutex());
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

::ge::TpcRowBalance resolve_binned_row_balance(const DirectScalCard& card,
                                               const ::ge::TpcLaunchParams& p) noexcept {
    ::ge::TpcRowBalance balance{};
    const ::ge::TpcBinningInfo binning = card.tpc_binning();
    if (!::ge::binning_aware_tpc_env_enabled() || card.chain_num_tpc() != 24u ||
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

void free_aux_chains_locked(StepExecAuxState& st, DirectScalCard* card) noexcept {
    (void)card;
    st.chain_cache.clear();
    st.chain_kernel_epoch = 0ull;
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
    std::lock_guard<std::mutex> lock(aux_state_mutex());
    auto& st = aux_state_map()[&exec];
    st.explicit_levers = levers;
    st.has_explicit_levers = true;
    return true;
}

void step_executor_clear_levers(const StepExecutor& exec) {
    std::lock_guard<std::mutex> lock(aux_state_mutex());
    if (auto it = aux_state_map().find(&exec); it != aux_state_map().end()) {
        it->second.has_explicit_levers = false;
        it->second.explicit_levers = SpeedLevers{};
    }
}

uint32_t step_executor_set_prefix_skip_tokens(const StepExecutor& exec, uint32_t raw_cached_tokens) {
    const bool has_rec = exec.graph().compiled() && graph_has_recurrent_layers(exec.graph());
    const uint32_t aligned = align_prefix_skip_tokens(raw_cached_tokens, has_rec);
    std::lock_guard<std::mutex> lock(aux_state_mutex());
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
    std::lock_guard<std::mutex> lock(aux_state_mutex());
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
    std::lock_guard<std::mutex> lock(aux_state_mutex());
    auto& map = aux_state_map();
    const auto it = map.find(&exec);
    if (it == map.end()) {
        return (active_seqs > tp_tier_burst_max_c(ws)) ? 0u : std::min(prior_k, max_k);
    }
    bool had_obs = false;
    return recommend_online_curve_k(it->second, ws, active_seqs, context_len, max_k, prior_k, had_obs);
}

uint32_t step_executor_last_prefix_skipped(const StepExecutor& exec) {
    std::lock_guard<std::mutex> lock(aux_state_mutex());
    const auto& map = aux_state_map();
    const auto it = map.find(&exec);
    return (it == map.end()) ? 0u : it->second.last_prefix_skipped;
}

uint64_t step_executor_last_chain_launches(const StepExecutor& exec) {
    std::lock_guard<std::mutex> lock(aux_state_mutex());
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
      abort_coord_(abort_coord) {
    HybridAllReducePolicy ar_pol{};
    ar_pol.shm_max_bytes_per_rank        = config_.shm_max_bytes_per_rank;
    ar_pol.enable_split_half             = true;
    ar_pol.enable_pdma_h2d_residual_fusion = config_.enable_pdma_h2d_residual_fusion;
    ar_pol.enable_parallel_rank_slicing  = true;
    ar_pol.enable_nic_wide_accumulation  = true;
    hybrid_ar_.set_policy(ar_pol);
    sync_card_abort_binding();
}

StepExecutor::~StepExecutor() {
    clear_prepared_cache();
    std::lock_guard<std::mutex> lock(aux_state_mutex());
    aux_state_map().erase(this);
}

void StepExecutor::clear_prepared_cache() const noexcept {
    if (card_ != nullptr) {
        for (auto& kv : prepared_cache_) {
            card_->free_prepared_launch(kv.second.launch);
        }
    }
    prepared_cache_.clear();
    cached_kernel_epoch_ = 0ull;
    std::lock_guard<std::mutex> lock(aux_state_mutex());
    auto& map = aux_state_map();
    if (auto it = map.find(this); it != map.end()) {
        free_aux_chains_locked(it->second, card_);
    }
}

void StepExecutor::sync_card_abort_binding() const noexcept {
    if (card_ != nullptr) {
        if (abort_coord_ != nullptr) {
            card_->set_abort(abort_coord_, abort_coord_->current_epoch());
        } else {
            card_->set_abort(nullptr, 0ull);
        }
    }
}

void StepExecutor::set_card(DirectScalCard* card) noexcept {
    if (card != card_) {
        clear_prepared_cache();
        card_ = card;
    }
    sync_card_abort_binding();
}

void StepExecutor::set_abort_coordinator(AbortCoordinator* coord) noexcept {
    abort_coord_ = coord;
    sync_card_abort_binding();
}

uint32_t StepExecutor::compute_aligned_tpc_grid(uint32_t raw_work_units) noexcept {
    if (raw_work_units == 0u) {
        return 0u;
    }
    return DualStepPlanner::align_tpc_grid_24(raw_work_units);
}

std::string StepExecutor::format_mme_shape_name(const ::ge::MmeShapeKey& key) {
    std::ostringstream oss;
    oss << "m" << key.m << "_k" << key.k << "_n" << key.n << "_" << mme_dtype_tag(key.dtype);
    return oss.str();
}

StepExecTrace StepExecutor::compile_step_plan(const StepRequest& req) const {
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
            std::lock_guard<std::mutex> lock(aux_state_mutex());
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
        std::lock_guard<std::mutex> lock(aux_state_mutex());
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

    // ------------------------------------------------------------------------
    // 1) Prologue (`layer_idx = -1`)
    // ------------------------------------------------------------------------
    {
        const uint64_t emb_bytes = static_cast<uint64_t>(total_rows) * H * sizeof(uint16_t) * 2ull;
        trace.ops.push_back(make_tpc(
            -1,
            0u,
            0u,
            0u,
            total_rows,
            "embedding_lookup",
            "embedding_lookup_bf16",
            total_rows * std::max(1u, div_ceil_u32(H, 1024u)),
            emb_bytes,
            static_cast<double>(total_rows) * H,
            0.5));

        const uint32_t first_layer = all_layers[0].logical_layer_id;
        if (config_.enable_engram_async_prefetch && spec.engram.enabled &&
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
        LaneLayerBuckets b{};
        const int32_t L = static_cast<int32_t>(lp.logical_layer_id);
        const uint8_t bank = static_cast<uint8_t>(slot_idx & 1u);
        const uint16_t tag_p0 = dual_ab ? make_arc_sync_tag(slot_idx, lane, 0u) : 0u;
        const uint16_t tag_p1 = dual_ab ? make_arc_sync_tag(slot_idx, lane, 1u) : 0u;
        const uint64_t act_bytes = static_cast<uint64_t>(rows) * H * sizeof(uint16_t);
        const uint32_t h_tiles   = std::max(1u, div_ceil_u32(H, 256u));

        bool past_mixer_out = false;
        bool seen_mixer_in  = false;
        bool seen_ffn_start = false;

        for (const auto& node : lp.ops) {
            switch (node.kind) {
                case ::ge::LayerOpKind::OpEdmaPrefetch:
                    // Emitted explicitly at layer start below (pruned cleanly on max_layers_override).
                    break;

                case ::ge::LayerOpKind::OpEngramPrefetchAndFuse: {
                    const auto& ep = std::get<::ge::OpEngramPayload>(node.payload);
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
                    if (node.name == "mla_latent_norm" || np.is_qk_norm) {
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

                case ::ge::LayerOpKind::OpAttention: {
                    const auto& ap = std::get<::ge::OpAttentionPayload>(node.payload);
                    uint32_t eff_kv = ctx_len;
                    if (ap.sliding_window > 0u) {
                        eff_kv = std::min(eff_kv, ap.sliding_window);
                    }
                    if (ap.sparse_topk > 0u) {
                        eff_kv = std::min(eff_kv, ap.sparse_topk);
                    }
                    const double kv_bpp = kv_dtype_bpp(spec.kv_cache.dtype);
                    const double kv_dim =
                        ap.is_mla
                            ? static_cast<double>(spec.attention.kv_lora_rank + spec.attention.qk_rope_head_dim)
                            : static_cast<double>(2u * ap.num_kv_heads_local * ap.head_dim);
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
                        const bool is_main_attn = (kname == "mla_dsa_attn_decode_bf16");
                        const std::string resolved_kname =
                            (is_main_attn && want_splitkv_inline_kernel)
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
                    } else if (mp.role == "recurrent_out_proj" || mp.role == "attn_o_proj") {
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
        }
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
            if (config_.enable_engram_async_prefetch && spec.engram.enabled &&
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
    bool emit_mtp_verify =
        req.enable_mtp_verify && decode_rows > 0u && (req.num_draft_k > 0u || is_spec_model);
    uint32_t selected_k = req.num_draft_k;
    if (emit_mtp_verify && eff_levers.adaptive_curve_k) {
        std::lock_guard<std::mutex> lock(aux_state_mutex());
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

    // Assign sequential dispatch indices and accumulate estimated totals.
    for (size_t idx = 0u; idx < trace.ops.size(); ++idx) {
        auto& op = trace.ops[idx];
        op.dispatch_idx = static_cast<uint32_t>(idx);
        trace.total_est_hbm_bytes += op.est_hbm_bytes;
        trace.total_est_flops     += op.est_flops;
        trace.total_est_us        += op.est_us;
    }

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

bool StepExecutor::validate_live_readiness(const StepExecTrace& plan,
                                           const LiveStepBuffers& bufs,
                                           std::vector<std::string>& out_errors) const {
    out_errors.clear();
    if (!plan.ok) {
        out_errors.push_back("Plan is invalid (compile_step_plan failed)");
        return false;
    }
    if (graph_.compiled()) {
        SpeedLevers eff_levers{};
        std::string lever_err;
        if (!resolve_effective_levers(this, graph_.spec(), config_, eff_levers, lever_err)) {
            out_errors.push_back(lever_err);
        }
    }
    // Audit A R2 / P1-6: refuse EDMA SRAM ping-pong on live hardware until 2-engine gate passes.
    if (config_.enable_sram_ping_pong && !::ge::kEdmaPingPongSiliconValidated) {
        out_errors.push_back(
            "enable_sram_ping_pong=true refused on live path: ge::kEdmaPingPongSiliconValidated is false");
    }
    if (bufs.act_in_va == 0ull || bufs.act_out_va == 0ull) {
        out_errors.push_back("Missing required activation HBM VAs (act_in_va / act_out_va)");
    }

    std::unordered_set<std::string> reported_missing_kernels;
    std::unordered_set<std::string> reported_missing_shapes;

    for (const auto& op : plan.ops) {
        switch (op.op_kind) {
            case StepOpKind::TPC:
            case StepOpKind::MTP_VERIFY: {
                const ::ge::TpcKernelSlot* slot = tpc_registry_.find(op.tpc_kernel_name);
                if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ull) {
                    if (reported_missing_kernels.insert(op.tpc_kernel_name).second) {
                        out_errors.push_back("Missing or unloaded TPC kernel: " + op.tpc_kernel_name);
                    }
                }
                if (op.op_kind == StepOpKind::MTP_VERIFY && bufs.mtp_state_hbm_va == 0ull) {
                    out_errors.push_back("Missing 128B-aligned mtp_state_hbm_va for MTP_VERIFY");
                } else if (op.op_kind == StepOpKind::MTP_VERIFY && (bufs.mtp_state_hbm_va % kMtpStateBytes) != 0ull) {
                    out_errors.push_back("mtp_state_hbm_va must be 128-byte aligned for MtpState ABI");
                }
                break;
            }

            case StepOpKind::MME: {
                if (!mme_cache_.lookup(op.mme_shape).has_value()) {
                    if (reported_missing_shapes.insert(op.mme_shape_name).second) {
                        out_errors.push_back("Missing cached MME descriptor template: " + op.mme_shape_name);
                    }
                }
                if (resolve_weight_va(op, bufs) == 0ull) {
                    out_errors.push_back("Missing weight HBM VA for MME op: " + op.op_name +
                                         " (layer " + std::to_string(op.layer_idx) + ")");
                }
                if (op.rmw_fused && bufs.residual_va == 0ull) {
                    out_errors.push_back("RMW-fused MME op requires non-zero residual_va: " +
                                         op.op_name + " (layer " + std::to_string(op.layer_idx) + ")");
                }
                break;
            }

            case StepOpKind::PDMA_ENGRAM: {
                if (op.est_hbm_bytes > 0ull &&
                    (bufs.engram_host_dev_va == 0ull || bufs.engram_dst_hbm_va == 0ull)) {
                    out_errors.push_back("Missing Engram PDMA VA(s) for " + op.op_name);
                }
                break;
            }

            case StepOpKind::EDMA_SRAM: {
                if (!::ge::kEdmaPingPongSiliconValidated) {
                    out_errors.push_back(
                        "EDMA_SRAM op refused on live path until ge::kEdmaPingPongSiliconValidated is true: " +
                        op.op_name);
                }
                if (op.sram_va < sram_arena_.usable_base() || op.sram_va >= sram_arena_.end_addr() ||
                    (op.sram_va % ::ge::kSramAlignBytes) != 0ull) {
                    out_errors.push_back("EDMA SRAM VA violates 64 KiB guard or 128B alignment: " + op.op_name);
                }
                break;
            }

            case StepOpKind::ALLREDUCE_SHM: {
                if (!bufs.collective_cb) {
                    out_errors.push_back("Missing collective_cb for ALLREDUCE_SHM op: " + op.op_name);
                }
                break;
            }

            case StepOpKind::ALLREDUCE_NIC: {
                if (!bufs.collective_cb && !hybrid_ar_.has_live_hccl()) {
                    out_errors.push_back("Missing collective_cb or attached HcclApi for ALLREDUCE_NIC op: " +
                                         op.op_name);
                }
                break;
            }
        }
    }

    return out_errors.empty();
}

StepExecTrace StepExecutor::execute_live_step(const StepRequest& req,
                                              const LiveStepBuffers& bufs) const {
    StepExecTrace trace{};
    trace.step_id = req.step_id;
    trace.dry_run = false;

    // 1) Wait-free cross-rank AbortCoordinator epoch check BEFORE any hardware touch.
    if (abort_coord_ != nullptr && abort_coord_->is_aborted(req.expected_abort_epoch)) {
        trace.aborted = true;
        trace.ok      = false;
        trace.errors.push_back("StepExecutor: aborted before live dispatch (abort_epoch mismatch)");
        return trace;
    }

    // 2) Fail-closed card readiness & poison check.
    if (card_ == nullptr || !card_->is_open() || card_->poisoned()) {
        trace.ok = false;
        trace.errors.push_back(
            (card_ != nullptr && card_->poisoned())
                ? "StepExecutor: DirectScalCard is poisoned (requires close() + reopen/reset)"
                : "StepExecutor: DirectScalCard is null or not open");
        return trace;
    }

    // 3) Compile step plan.
    trace = compile_step_plan(req);
    trace.dry_run = false;
    if (!trace.ok) {
        return trace;
    }

    // 4) Atomic pre-flight validation of every kernel, MME template, buffer VA, and SRAM guard.
    std::vector<std::string> preflight_errors;
    if (!validate_live_readiness(trace, bufs, preflight_errors)) {
        trace.ok = false;
        trace.errors.insert(trace.errors.end(), preflight_errors.begin(), preflight_errors.end());
        return trace;
    }

    // Ensure DirectScalCard polls our attached AbortCoordinator at `expected_abort_epoch` (Audit A P0-4).
    if (abort_coord_ != nullptr) {
        card_->set_abort(abort_coord_, req.expected_abort_epoch);
    }

    // Evict stale cached PreparedLaunches & PreparedChains immediately on kernel epoch bump.
    const uint64_t active_kernel_epoch = card_->kernel_epoch();
    if (cached_kernel_epoch_ != 0ull && cached_kernel_epoch_ != active_kernel_epoch) {
        clear_prepared_cache();
    }
    cached_kernel_epoch_ = active_kernel_epoch;

    SpeedLevers eff_levers{};
    {
        std::string lever_err;
        if (!resolve_effective_levers(this, graph_.spec(), config_, eff_levers, lever_err)) {
            trace.ok = false;
            trace.errors.push_back("StepExecutor: " + lever_err);
            return trace;
        }
    }
    const bool use_prepared_chain =
        config_.use_prepared_launches && !config_.enable_layer_timing &&
        card_->has_qman_chain_sync() && eff_levers.chained_step_ecb;
    uint64_t chain_launches_this_step = 0ull;

    // 5) Direct-SCAL dispatch loop (PreparedChain multi-op HW SOB+Monitor+FENCE when enabled &
    //    supported by DirectScalCard::has_qman_chain_sync(), otherwise per-op PreparedLaunch/sync).
    const auto step_t0 = std::chrono::steady_clock::now();
    std::string err;

    for (size_t op_pos = 0u; op_pos < trace.ops.size(); ++op_pos) {
        auto& op = trace.ops[op_pos];
        if (abort_coord_ != nullptr && abort_coord_->is_aborted(req.expected_abort_epoch)) {
            trace.aborted = true;
            trace.ok      = false;
            trace.errors.push_back("StepExecutor: aborted mid-step before op " + op.op_name);
            return trace;
        }

        // Fast multi-op PreparedChain path across contiguous TPC/MME segments (len >= 2).
        if (use_prepared_chain && is_chainable_op_kind(op.op_kind)) {
            size_t seg_end = op_pos + 1u;
            while (seg_end < trace.ops.size() && is_chainable_op_kind(trace.ops[seg_end].op_kind)) {
                ++seg_end;
            }
            if (seg_end - op_pos >= 2u) {
                std::vector<::ge::MmeDescriptorTemplate> owned_tmpls;
                owned_tmpls.reserve(seg_end - op_pos);
                std::vector<::ge::ChainOpSpec> chain_ops;
                chain_ops.reserve(seg_end - op_pos);
                uint64_t seg_sig = 14695981039346656037ULL;
                const size_t seg_len = seg_end - op_pos;
                fnv1a_mix_pod(seg_sig, op_pos);
                fnv1a_mix_pod(seg_sig, seg_len);

                uint8_t prev_grp = 0xFFu;
                for (size_t j = op_pos; j < seg_end; ++j) {
                    const auto& sop = trace.ops[j];
                    ::ge::ChainOpSpec cop{};
                    cop.signal_after = true;
                    if (sop.op_kind == StepOpKind::MME) {
                        cop.engine_group = ::ge::kScalGroupMme;
                        cop.wait_before = (prev_grp == ::ge::kScalGroupTpc)
                                              ? ::ge::ChainBarrierMode::kWaitTpc
                                              : ::ge::ChainBarrierMode::kNone;
                        auto tmpl_opt = mme_cache_.lookup(sop.mme_shape);
                        owned_tmpls.push_back(*tmpl_opt);
                        auto& tmpl = owned_tmpls.back();
                        if (sop.rmw_fused) {
                            ::ge::MmeDescriptorTemplate::enable_rmw_bf16_add(tmpl.dwords);
                            for (auto& ed : tmpl.descs) {
                                ::ge::MmeDescriptorTemplate::enable_rmw_bf16_add(ed.dwords);
                            }
                        }
                        const uint64_t w_va = resolve_weight_va(sop, bufs);
                        if (sop.rmw_fused && bufs.residual_va == 0ull) {
                            trace.ok = false;
                            trace.errors.push_back("rmw_fused MME op missing residual_va: " + sop.op_name);
                            return trace;
                        }
                        const uint64_t out_va = sop.rmw_fused ? bufs.residual_va : bufs.act_out_va;
                        cop.mme_tmpl   = &tmpl;
                        cop.mme_addr_a = bufs.act_in_va;
                        cop.mme_addr_b = w_va;
                        cop.mme_addr_c = out_va;
                        const uint64_t osig = hash_mme_launch_sig(tmpl, sop.rmw_fused, bufs.act_in_va, w_va, out_va);
                        fnv1a_mix_pod(seg_sig, osig);
                        prev_grp = ::ge::kScalGroupMme;
                    } else {
                        cop.engine_group = ::ge::kScalGroupTpc;
                        cop.wait_before = (prev_grp == ::ge::kScalGroupMme)
                                              ? ::ge::ChainBarrierMode::kWaitMme
                                              : ::ge::ChainBarrierMode::kNone;
                        const ::ge::TpcKernelSlot* slot = tpc_registry_.find(sop.tpc_kernel_name);
                        cop.tpc.kernel_text_hbm_va = slot->hbm_va;
                        cop.tpc.small_vlm          = slot->image.small_vlm;
                        cop.tpc.code_hash          = (slot->code_hash != 0ull) ? slot->code_hash : slot->fnv1a_hash;
                        cop.tpc.grid_size[0]       = sop.tpc_grid_x;
                        cop.tpc.box_size[0]        = 1u;
                        if (bufs.tpc_params_cb) {
                            if (!bufs.tpc_params_cb(sop, cop.tpc, &err)) {
                                trace.ok = false;
                                trace.errors.push_back("tpc_params_cb failed for " + sop.op_name + ": " + err);
                                return trace;
                            }
                            cop.tpc.grid_size[0] = compute_aligned_tpc_grid(std::max(1u, cop.tpc.grid_size[0]));
                        } else {
                            const uint32_t dim0 = graph_.spec().hidden_size;
                            const uint32_t dim1 = std::max(1u, sop.rows);
                            cop.tpc.tensors.push_back(
                                ::ge::make_tpc_tensor_2d(bufs.act_in_va, ::ge::kTpcDtBf16, dim0, dim1, false));
                            cop.tpc.tensors.push_back(
                                ::ge::make_tpc_tensor_2d(bufs.act_out_va, ::ge::kTpcDtBf16, dim0, dim1, false));
                        }
                        cop.row_balance = resolve_binned_row_balance(*card_, cop.tpc);
                        const uint64_t osig = hash_tpc_launch_sig(cop.tpc);
                        fnv1a_mix_pod(seg_sig, osig);
                        fnv1a_mix_pod(seg_sig, cop.row_balance.lane);
                        fnv1a_mix_pod(seg_sig, cop.row_balance.peer_rows);
                        fnv1a_mix_pod(seg_sig, cop.row_balance.mode);
                        prev_grp = ::ge::kScalGroupTpc;
                    }
                    fnv1a_mix_pod(seg_sig, cop.wait_before);
                    chain_ops.push_back(std::move(cop));
                }

                const uint64_t seg_key = (static_cast<uint64_t>(op_pos) << 32u) | static_cast<uint64_t>(seg_len);
                const uint64_t cur_epoch = card_->kernel_epoch();
                ::ge::ChainBuildOptions build_opts{};
                build_opts.in_chain_sob_reset  = true;
                build_opts.initial_cold_icache = !eff_levers.warm_tpc_icache;

                std::shared_ptr<PreparedChainCacheEntry> launch_entry;
                {
                    std::lock_guard<std::mutex> lock(aux_state_mutex());
                    auto& aux = aux_state_map()[this];
                    if (aux.chain_kernel_epoch != 0ull && aux.chain_kernel_epoch != cur_epoch) {
                        free_aux_chains_locked(aux, card_);
                    }
                    aux.chain_kernel_epoch = cur_epoch;
                    auto it = aux.chain_cache.find(seg_key);
                    if (it == aux.chain_cache.end() || it->second->signature != seg_sig ||
                        !it->second->chain.valid()) {
                        auto replacement = std::make_shared<PreparedChainCacheEntry>();
                        replacement->owner = card_;
                        if (!card_->prepare_chain(chain_ops, replacement->chain, build_opts, &err)) {
                            trace.ok = false;
                            trace.errors.push_back("prepare_chain failed at op " + op.op_name + ": " + err);
                            return trace;
                        }
                        replacement->signature = seg_sig;
                        it = aux.chain_cache.insert_or_assign(seg_key, std::move(replacement)).first;
                    }
                    launch_entry = it->second;
                }
                if (!card_->launch_chain_sync(launch_entry->chain, nullptr, &err)) {
                    trace.ok = false;
                    trace.errors.push_back("launch_chain_sync failed at op " + op.op_name + ": " + err);
                    return trace;
                }
                chain_launches_this_step += 1ull;
                op_pos = seg_end - 1u;
                continue;
            }
        }

        double op_us = 0.0;
        const auto op_t0 = config_.enable_layer_timing ? std::chrono::steady_clock::now()
                                                       : std::chrono::steady_clock::time_point{};

        switch (op.op_kind) {
            case StepOpKind::TPC:
            case StepOpKind::MTP_VERIFY: {
                const ::ge::TpcKernelSlot* slot = tpc_registry_.find(op.tpc_kernel_name);
                ::ge::TpcLaunchParams params{};
                params.kernel_text_hbm_va = slot->hbm_va;
                params.small_vlm          = slot->image.small_vlm; // Audit A P1-11: honor `.tpc_metadata[4]`
                params.code_hash          = (slot->code_hash != 0ull) ? slot->code_hash : slot->fnv1a_hash;
                params.grid_size[0]       = op.tpc_grid_x;
                params.box_size[0]        = 1u;

                if (bufs.tpc_params_cb) {
                    if (!bufs.tpc_params_cb(op, params, &err)) {
                        trace.ok = false;
                        trace.errors.push_back("tpc_params_cb failed for " + op.op_name + ": " + err);
                        return trace;
                    }
                    // Enforce strict 24-TPC alignment invariant even on callback-provided grids.
                    params.grid_size[0] = compute_aligned_tpc_grid(std::max(1u, params.grid_size[0]));
                } else {
                    const uint32_t dim0 = graph_.spec().hidden_size;
                    const uint32_t dim1 = std::max(1u, op.rows);
                    params.tensors.push_back(
                        ::ge::make_tpc_tensor_2d(bufs.act_in_va, ::ge::kTpcDtBf16, dim0, dim1, false));
                    params.tensors.push_back(
                        ::ge::make_tpc_tensor_2d(bufs.act_out_va, ::ge::kTpcDtBf16, dim0, dim1, false));
                }

                ::ge::LaunchTimingUs lt{};
                if (config_.use_prepared_launches) {
                    const uint64_t cur_epoch = card_->kernel_epoch();
                    if (cur_epoch != cached_kernel_epoch_) {
                        clear_prepared_cache();
                        cached_kernel_epoch_ = cur_epoch;
                    }
                    const PreparedCacheKey key{op.dispatch_idx, cur_epoch};
                    const uint64_t sig = hash_tpc_launch_sig(params);
                    auto& entry = prepared_cache_[key];
                    if (!entry.launch.valid() || entry.signature != sig) {
                        card_->free_prepared_launch(entry.launch);
                        if (!card_->prepare_tpc_launch(params, entry.launch, &err, /*invalidate_icache=*/true)) {
                            prepared_cache_.erase(key);
                            trace.ok = false;
                            trace.errors.push_back("prepare_tpc_launch failed for " + op.op_name + ": " + err);
                            return trace;
                        }
                        entry.signature = sig;
                    }
                    if (!card_->launch_prepared_sync(
                            entry.launch, config_.enable_layer_timing ? &lt : nullptr, &err, params.code_hash)) {
                        trace.ok = false;
                        trace.errors.push_back("launch_prepared_sync(TPC) failed for " + op.op_name + ": " + err);
                        return trace;
                    }
                } else if (!card_->launch_tpc_sync(params, config_.enable_layer_timing ? &lt : nullptr, &err)) {
                    trace.ok = false;
                    trace.errors.push_back("launch_tpc_sync failed for " + op.op_name + ": " + err);
                    return trace;
                }
                if (config_.enable_layer_timing) {
                    op_us = lt.total_us;
                }
                break;
            }

            case StepOpKind::MME: {
                auto tmpl_opt = mme_cache_.lookup(op.mme_shape);
                ::ge::MmeDescriptorTemplate tmpl = *tmpl_opt;
                if (op.rmw_fused) {
                    ::ge::MmeDescriptorTemplate::enable_rmw_bf16_add(tmpl.dwords);
                    for (auto& ed : tmpl.descs) {
                        ::ge::MmeDescriptorTemplate::enable_rmw_bf16_add(ed.dwords);
                    }
                }
                const uint64_t w_va = resolve_weight_va(op, bufs);
                // Audit A P1-4: never silently fall back to act_out_va with RMW ADD enabled!
                if (op.rmw_fused && bufs.residual_va == 0ull) {
                    trace.ok = false;
                    trace.errors.push_back("rmw_fused MME op missing residual_va: " + op.op_name);
                    return trace;
                }
                const uint64_t out_va = op.rmw_fused ? bufs.residual_va : bufs.act_out_va;

                ::ge::LaunchTimingUs lt{};
                if (config_.use_prepared_launches) {
                    const uint64_t cur_epoch = card_->kernel_epoch();
                    if (cur_epoch != cached_kernel_epoch_) {
                        clear_prepared_cache();
                        cached_kernel_epoch_ = cur_epoch;
                    }
                    const PreparedCacheKey key{op.dispatch_idx, cur_epoch};
                    const uint64_t sig = hash_mme_launch_sig(tmpl, op.rmw_fused, bufs.act_in_va, w_va, out_va);
                    auto& entry = prepared_cache_[key];
                    if (!entry.launch.valid() || entry.signature != sig) {
                        card_->free_prepared_launch(entry.launch);
                        if (!card_->prepare_mme_launch(
                                tmpl, bufs.act_in_va, w_va, out_va, entry.launch, &err)) {
                            prepared_cache_.erase(key);
                            trace.ok = false;
                            trace.errors.push_back("prepare_mme_launch failed for " + op.op_name + ": " + err);
                            return trace;
                        }
                        entry.signature = sig;
                    }
                    if (!card_->launch_prepared_sync(
                            entry.launch,
                            config_.enable_layer_timing ? &lt : nullptr,
                            &err,
                            entry.launch.code_hash)) {
                        trace.ok = false;
                        trace.errors.push_back("launch_prepared_sync(MME) failed for " + op.op_name + ": " + err);
                        return trace;
                    }
                } else if (!card_->launch_mme_sync(
                        tmpl, bufs.act_in_va, w_va, out_va,
                        config_.enable_layer_timing ? &lt : nullptr, &err)) {
                    trace.ok = false;
                    trace.errors.push_back("launch_mme_sync failed for " + op.op_name + ": " + err);
                    return trace;
                }
                if (config_.enable_layer_timing) {
                    op_us = lt.total_us;
                }
                break;
            }

            case StepOpKind::PDMA_ENGRAM: {
                if (op.est_hbm_bytes > 0ull) {
                    double pdma_us = 0.0;
                    if (!card_->memcpy_h2d(bufs.engram_dst_hbm_va,
                                           bufs.engram_host_dev_va,
                                           op.est_hbm_bytes,
                                           config_.enable_layer_timing ? &pdma_us : nullptr,
                                           &err)) {
                        trace.ok = false;
                        trace.errors.push_back("memcpy_h2d failed for " + op.op_name + ": " + err);
                        return trace;
                    }
                    if (config_.enable_layer_timing) {
                        op_us = pdma_us;
                    }
                }
                break;
            }

            case StepOpKind::EDMA_SRAM: {
                if (bufs.edma_cb && !bufs.edma_cb(op, &err)) {
                    trace.ok = false;
                    trace.errors.push_back("edma_cb failed for " + op.op_name + ": " + err);
                    return trace;
                }
                break;
            }

            case StepOpKind::ALLREDUCE_SHM: {
                if (!bufs.collective_cb(op, bufs.act_out_va, &err)) {
                    trace.ok = false;
                    trace.errors.push_back("collective_cb(SHM) failed for " + op.op_name + ": " + err);
                    return trace;
                }
                break;
            }

            case StepOpKind::ALLREDUCE_NIC: {
                if (bufs.collective_cb) {
                    if (!bufs.collective_cb(op, bufs.act_out_va, &err)) {
                        trace.ok = false;
                        trace.errors.push_back("collective_cb(NIC) failed for " + op.op_name + ": " + err);
                        return trace;
                    }
                } else {
                    const size_t numel =
                        static_cast<size_t>(op.rows) * static_cast<size_t>(graph_.spec().hidden_size);
                    if (!hybrid_ar_.execute_live_nic_bf16(
                            bufs.act_out_va, bufs.act_out_va, numel, bufs.hccl_stream, &err)) {
                        trace.ok = false;
                        trace.errors.push_back("execute_live_nic_bf16 failed for " + op.op_name + ": " + err);
                        return trace;
                    }
                }
                break;
            }
        }

        if (config_.enable_layer_timing) {
            if (op_us <= 0.0) {
                const auto op_t1 = std::chrono::steady_clock::now();
                op_us = std::chrono::duration<double, std::micro>(op_t1 - op_t0).count();
            }
            op.elapsed_us = op_us;
            trace.layer_elapsed_us[op.layer_idx] += op_us;
        }
    }

    if (chain_launches_this_step > 0ull) {
        std::lock_guard<std::mutex> lock(aux_state_mutex());
        aux_state_map()[this].last_chain_launches = chain_launches_this_step;
    }

    const auto step_t1 = std::chrono::steady_clock::now();
    trace.total_elapsed_us = std::chrono::duration<double, std::micro>(step_t1 - step_t0).count();
    trace.ok = true;
    return trace;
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
