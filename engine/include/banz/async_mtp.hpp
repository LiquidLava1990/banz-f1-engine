// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Zero-Host-Sync Async MTP, Depth-2 Ring, Dual-Step Chunked
// Prefill + MicroBatch A/B Overlap, Split-K MME, 24-TPC Wavefront Alignment,
// and Gaudi 2 Sysfs Power/Clock Telemetry.
//
// Clean-room C++20 module (`namespace banz`).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace banz {

// ============================================================================
// Gaudi 2 Async MTP & Roofline Hardware Constants
// ============================================================================

inline constexpr int32_t  kMtpMinDraftK                 = 1;
inline constexpr int32_t  kMtpMaxDraftK                 = 16;
inline constexpr size_t   kMtpStateWords                = 32u;
inline constexpr size_t   kMtpStateBytes                = 128u;
inline constexpr uint32_t kMtpRingDepth                 = 2u;

inline constexpr uint32_t kGaudi2TpcCount               = 24u;
inline constexpr uint32_t kMmeSplitKRmwBf16AddUserData  = 0x03F0340Du;
inline constexpr uint64_t kGaudi2TdpMicroWatts          = 600000000ULL; // 600W ceiling

inline constexpr std::array<uint32_t, 4> kGaudi2MmeRidgeSweetSpots = {
    256u, 512u, 1024u, 2048u
};

// ============================================================================
// Exact 128-Byte Aligned MtpState ABI (shared across C / C++ / Gaudi 2 TPC-C)
// ============================================================================

struct alignas(128) MtpState {
    int32_t accepted_count;       // word[0]:  1 .. K+1 (where K in [1, 16])
    int32_t bonus_token_id;       // word[1]:  target argmax token at accepted_count - 1
    int32_t last_accepted_idx;    // word[2]:  accepted_count - 1 (in 0..K)
    int32_t kv_write_pos_prev;    // word[3]:  input base KV position for this step
    int32_t kv_write_pos_next;    // word[4]:  clamped kv_write_pos_prev + accepted_count
    int32_t eos_hit_flag;         // word[5]:  1 if any accepted token == eos/eos2, else 0
    int32_t step_seq_id;          // word[6]:  incremented by 1 on-device
    int32_t num_draft_k;          // word[7]:  K clamped to [1, 16]
    int32_t accepted_tokens[16];  // word[8..23]: accepted tokens contiguously, padded with -1
    int32_t reserved[8];          // word[24..31]: zeroed (reserved for rng_state/spec stats)
};

static_assert(sizeof(MtpState) == kMtpStateBytes,
              "MtpState must be exactly 128 bytes (32 x int32_t)");
static_assert(alignof(MtpState) == kMtpStateBytes,
              "MtpState must be 128-byte aligned for Gaudi 2 HBM/cacheline ABI");
static_assert(std::is_standard_layout_v<MtpState>,
              "MtpState must be standard-layout for C/TPC-C ABI parity");
static_assert(std::is_trivially_copyable_v<MtpState>,
              "MtpState must be trivially copyable for HBM DMA");

static_assert(offsetof(MtpState, accepted_count)    == 0u,  "word[0] offset mismatch");
static_assert(offsetof(MtpState, bonus_token_id)    == 4u,  "word[1] offset mismatch");
static_assert(offsetof(MtpState, last_accepted_idx) == 8u,  "word[2] offset mismatch");
static_assert(offsetof(MtpState, kv_write_pos_prev) == 12u, "word[3] offset mismatch");
static_assert(offsetof(MtpState, kv_write_pos_next) == 16u, "word[4] offset mismatch");
static_assert(offsetof(MtpState, eos_hit_flag)      == 20u, "word[5] offset mismatch");
static_assert(offsetof(MtpState, step_seq_id)       == 24u, "word[6] offset mismatch");
static_assert(offsetof(MtpState, num_draft_k)       == 28u, "word[7] offset mismatch");
static_assert(offsetof(MtpState, accepted_tokens)   == 32u, "word[8..23] offset mismatch");
static_assert(offsetof(MtpState, reserved)          == 96u, "word[24..31] offset mismatch");

// ============================================================================
// CPU Reference Verifier (bit-exact with mtp_verify_advance_bf16.c)
// ============================================================================

struct MtpVerifyCpuParams {
    const int32_t*  target_argmax_ids  = nullptr; // [K + 1]
    const int32_t*  draft_token_ids    = nullptr; // [K]
    const uint16_t* hidden_states_bf16 = nullptr; // optional: [K + 1, hidden_dim] row-major BF16
    int32_t         num_draft_k        = 1;       // clamped to [1, 16]
    int32_t         hidden_dim         = 0;       // BF16 elements per row
    int32_t         eos_token_id       = -1;      // < 0 disables
    int32_t         eos_token_id_2     = -1;      // < 0 disables
    int32_t         max_seq_len        = 0;       // <= 0 disables clamp
};

// Bit-exact CPU reference of `mtp_verify_advance_bf16.c`.
// Updates `state_io` in-place, writes `bonus_token_id` to `next_step_input_token_out`
// (if non-null), and copies `hidden_states_bf16[last_accepted_idx, :]` into
// `selected_hidden_out` (if `hidden_dim > 0`, `hidden_states_bf16 != nullptr`,
// and `selected_hidden_out != nullptr`).
bool verify_mtp_step_cpu(const MtpVerifyCpuParams& params,
                         MtpState& state_io,
                         uint16_t* selected_hidden_out = nullptr,
                         int32_t*  next_step_input_token_out = nullptr) noexcept;

// Extracts all `state.accepted_count` tokens contiguously into `out_tokens` (appending).
// Handles both `accepted_count <= 16` and `accepted_count == 17` (K=16 full accept, where
// token 16 is carried in `state.bonus_token_id`).
size_t extract_accepted_tokens(const MtpState& state, std::vector<int32_t>& out_tokens);

// ============================================================================
// Depth-2 Alternating HBM Ring (Zero Host Sync: Step N+1 Queued While Step N-1 Drains)
// ============================================================================

struct MtpRingSlot {
    uint64_t hbm_va         = 0ULL;
    MtpState host_mirror    = {};
    uint64_t queued_step_id = 0ULL;
    int32_t  num_draft_k    = 1;
    bool     in_flight      = false;
    bool     completed      = false;
};

class Depth2MtpRing {
public:
    Depth2MtpRing() noexcept;

    // Initialize with two 128-byte aligned HBM slot addresses and initial KV position.
    bool init(uint64_t hbm_slot0_va,
              uint64_t hbm_slot1_va,
              int32_t  initial_kv_pos = 0,
              int32_t  max_seq_len = 0) noexcept;

    // Convenience reset for host-side simulation / unit tests (assigns synthetic aligned VAs).
    void reset(int32_t initial_kv_pos = 0, int32_t max_seq_len = 0) noexcept;

    static constexpr uint32_t slot_for_step(uint64_t step_id) noexcept {
        return static_cast<uint32_t>(step_id & 1ULL);
    }

    uint64_t slot_va(uint32_t slot) const noexcept { return slots_[slot & 1u].hbm_va; }
    const MtpRingSlot& slot(uint32_t idx) const noexcept { return slots_[idx & 1u]; }

    // True if the target alternating slot (step_id & 1) is free to accept a new step.
    bool can_enqueue(uint64_t step_id) const noexcept;

    // Queue step `step_id` into alternating slot `step_id & 1` without waiting for `step_id - 1`.
    bool enqueue_step(uint64_t step_id,
                      int32_t  num_draft_k,
                      uint32_t* out_slot = nullptr) noexcept;

    // Record device DMA/kernel completion for `slot` with its 128-byte MtpState snapshot.
    // Fail-closed checks (internal A P1-9):
    //   1. Verifies `device_state.step_seq_id == static_cast<int32_t>(queued_step_id + 1)`
    //      (rejects stale D2H snapshots from previous slot occupants).
    //   2. Verifies `accepted_count` is in `[1, num_draft_k + 1]`.
    //   3. Verifies device `kv_write_pos_prev` / `kv_write_pos_next` agree strictly with
    //      host KV tracking (returns false on divergence instead of clamping or `std::max`).
    bool complete_slot(uint32_t slot, const MtpState& device_state) noexcept;

    // Drain the oldest completed step (in strict step_id order) for host SSE streaming.
    // Appends accepted tokens to `out_tokens`, advances running acceptance stats & KV cursor,
    // and releases the slot for step `N + 2`.
    bool drain_next_completed(std::vector<int32_t>& out_tokens,
                              MtpState* out_state = nullptr,
                              uint64_t* out_step_id = nullptr);

    // True if `next_drain_step_` has completed on-device and is ready to drain.
    bool has_drainable_step() const noexcept;

    // Running metrics & state.
    double   mean_accepted_tokens() const noexcept;
    uint64_t total_accepted_tokens() const noexcept { return total_accepted_tokens_; }
    uint64_t completed_steps() const noexcept { return completed_steps_; }
    uint32_t in_flight_count() const noexcept { return in_flight_count_; }
    int32_t  current_kv_pos() const noexcept { return current_kv_pos_; }
    int32_t  max_seq_len() const noexcept { return max_seq_len_; }
    bool     eos_reached() const noexcept { return eos_reached_; }
    bool     diverged() const noexcept { return diverged_; }
    uint64_t next_drain_step() const noexcept { return next_drain_step_; }

private:
    MtpRingSlot slots_[kMtpRingDepth];
    int32_t     current_kv_pos_        = 0;
    int32_t     max_seq_len_           = 0;
    uint64_t    total_accepted_tokens_ = 0ULL;
    uint64_t    completed_steps_       = 0ULL;
    uint64_t    next_drain_step_       = 0ULL;
    uint32_t    in_flight_count_       = 0u;
    bool        eos_reached_           = false;
    bool        diverged_              = false;
};

// ============================================================================
// Dual-Step Chunked Prefill + MicroBatch A/B Overlap + Split-K MME + 24-TPC Wavefront
// ============================================================================

enum class StreamEnginePhase : uint8_t {
    kMme       = 0u,
    kTpcEdmaNic = 1u,
};

struct SplitKMmePlan {
    uint32_t m             = 0u;
    uint32_t k             = 0u;
    uint32_t n             = 0u;
    uint32_t split_k       = 1u;     // in {1, 2, 4}
    uint32_t k_per_slice   = 0u;     // k / split_k
    bool     rmw_bf16_add  = false;  // true iff split_k > 1
    uint32_t mme_user_data = 0u;     // 0x03F0340Du when rmw_bf16_add, else 0
};

struct TpcWavefrontGrid {
    uint32_t work_units   = 0u;
    uint32_t grid_size    = 0u;      // aligned grid (multiple of 24 for work_units > 24)
    uint32_t items_per_wg = 0u;      // ceil(work_units / grid_size)
    uint32_t waves        = 0u;      // ceil(grid_size / 24)
    bool     folded_tail  = false;   // true when small tail wave was folded into existing waves
};

struct DualStepPlan {
    uint32_t          step_index                = 0u;
    uint32_t          decode_tokens             = 0u;
    uint32_t          prefill_chunk             = 0u;
    uint32_t          total_active_tokens       = 0u; // decode_tokens + prefill_chunk
    uint32_t          ridge_target_tokens       = 0u; // snapped to {256, 512, 1024, 2048}
    bool              is_exact_ridge_aligned    = false;

    // Dual-Step MicroBatch A/B overlap (Stream A on MME while Stream B on TPC/EDMA/NIC)
    uint32_t          microbatch_a_tokens       = 0u;
    uint32_t          microbatch_b_tokens       = 0u;
    bool              dual_step_overlap_enabled = false;
    StreamEnginePhase stream_a_phase0           = StreamEnginePhase::kMme;
    StreamEnginePhase stream_b_phase0           = StreamEnginePhase::kTpcEdmaNic;
    StreamEnginePhase stream_a_phase1           = StreamEnginePhase::kTpcEdmaNic;
    StreamEnginePhase stream_b_phase1           = StreamEnginePhase::kMme;

    // Optional Split-K MME recommendation for this step's active token rows
    SplitKMmePlan     split_k_mme               = {};
};

class DualStepPlanner {
public:
    // Snap a token budget to Gaudi 2 MME-ridge sweet spots {256, 512, 1024, 2048}.
    static uint32_t snap_to_ridge_sweet_spot(uint32_t tokens) noexcept;

    // Plan a single step with chunked prefill piggybacked onto active decode tokens.
    static DualStepPlan plan_single_step(uint32_t step_index,
                                         uint32_t decode_tokens,
                                         uint32_t remaining_prefill_tokens,
                                         uint32_t max_ridge_tokens = 1024u,
                                         uint32_t gemm_k = 4096u,
                                         uint32_t gemm_n = 4096u) noexcept;

    // Plan the full chunked prefill schedule piggybacked onto continuous decode steps
    // (e.g., 15360 prefill tokens + C4 decode with zero decode stall).
    static std::vector<DualStepPlan> plan_chunked_prefill_schedule(
        uint32_t decode_tokens,
        uint32_t total_prefill_tokens,
        uint32_t max_ridge_tokens = 1024u,
        uint32_t gemm_k = 4096u,
        uint32_t gemm_n = 4096u);

    // Compute Split-K MME partition factor (`split_k in {1, 2, 4}`) for skinny decode GEMMs
    // (`M <= 16 && K >= 4096`) with `rmw_bf16_add = (split_k > 1)` (`USER_DATA = 0x03F0340Du`).
    static SplitKMmePlan plan_split_k_mme(uint32_t m, uint32_t k, uint32_t n) noexcept;

    // Enforce 24-TPC Wavefront Alignment, eliminating catastrophic 25-workgroup tail waves.
    // Returns 0 for 0, work_units for 1..24, and an exact multiple of 24 for > 24
    // (folding small tail waves rem <= 12 into existing waves, e.g. 25 -> 24, 49 -> 48).
    static uint32_t align_tpc_grid_24(uint32_t work_units) noexcept;

    // Detailed wavefront grid metadata (grid size, items per workgroup, wave count).
    static TpcWavefrontGrid plan_tpc_wavefront_24(uint32_t work_units) noexcept;
};

// ============================================================================
// Gaudi 2 Sysfs Power & Clock Ceiling Check (600W TDP + Thermal Throttle Guard)
// ============================================================================

struct CardPowerReport {
    uint32_t accel_idx           = 0u;
    bool     sysfs_available     = false;
    uint64_t power_cap_uw        = 0ULL; // power1_cap (uW)
    uint64_t power_cap_max_uw    = 0ULL; // power1_cap_max (uW)
    uint64_t clk_max_freq_mhz    = 0ULL; // clk_max_freq
    uint64_t clk_cur_freq_mhz    = 0ULL; // clk_cur_freq
    bool     below_tdp_ceiling   = false;
    bool     thermally_throttled = false;
    bool     healthy             = false;
};

// Reads `/sys/class/accel/accel{idx}/device/{power1_cap,power1_cap_max,clk_max_freq,clk_cur_freq}`
// on Linux (graceful non-Linux stub) and flags if below 600W TDP or thermally throttled.
CardPowerReport check_gaudi2_power_and_clocks(uint32_t accel_idx);

// Testable sysfs parser reading `{sysfs_root}/accel{idx}/device/{...}` directly.
CardPowerReport check_gaudi2_power_and_clocks_from_root(uint32_t accel_idx,
                                                        const std::string& sysfs_root);

// ============================================================================
// Hybrid Speculative Recurrent + Conv1D State Bank (O(1) Pointer-Swap Commit)
// (`O_HYBRID_SPEC_STATE_SLOTS_1202`, `O_WRIGHT_KDA_VERIFY_COMMIT_1202`,
//  `O_GDN_SPEC_BUG_UPSTREAM_1202`)
// ============================================================================
// Tracks `(1 + max_draft_k)` per-draft-position state slots per sequence for
// BOTH KDA/GDN FP32 recurrent state AND `causal_conv1d` rolling state.
// `commit_accepted(seq, accepted_count)` promotes ONLY slot `accepted_count - 1`
// as the new canonical slot via O(1) index/pointer swap — ZERO state copy and
// ZERO corruption on rejected drafts (GLM-5.3-Flash & Qwen4-35B-A3B).

inline constexpr uint64_t kHybridStateAlignBytes = 128ULL;

struct HybridVerifySlotPlan {
    uint32_t seq_id               = 0u;
    uint32_t draft_k              = 0u;   // Active draft depth in [0, max_draft_k]
    uint32_t num_slots            = 0u;   // 1 + draft_k distinct physical slots
    uint32_t input_canonical_slot = 0u;   // Pre-step canonical physical slot ID
    uint64_t input_recurrent_va   = 0ULL; // HBM VA of pre-step KDA/GDN FP32 state
    uint64_t input_conv_va        = 0ULL; // HBM VA of pre-step causal_conv1d state
    std::array<uint32_t, kMtpMaxDraftK + 1> draft_slots{};   // Output slot ID for pos 0..draft_k
    std::array<uint64_t, kMtpMaxDraftK + 1> recurrent_vas{}; // Output FP32 state VA per pos
    std::array<uint64_t, kMtpMaxDraftK + 1> conv_vas{};      // Output conv1d state VA per pos
    bool     valid                = false;
};

class HybridSpecStateBank {
public:
    HybridSpecStateBank() = default;

    // Initialize bank with `max_seqs * (1 + max_draft_k)` physical slots for both
    // FP32 recurrent state and causal_conv1d rolling state. Base VAs must be 128B-aligned
    // and address ranges must be non-overlapping.
    bool init(uint32_t max_seqs,
              uint32_t max_draft_k,
              uint64_t recurrent_base_va,
              uint64_t recurrent_slot_bytes,
              uint64_t conv_base_va,
              uint64_t conv_slot_bytes) noexcept;

    // Convenience initializer with synthetic disjoint 128B-aligned HBM base VAs for tests.
    bool init_synthetic(uint32_t max_seqs,
                        uint32_t max_draft_k,
                        uint64_t recurrent_slot_bytes,
                        uint64_t conv_slot_bytes) noexcept;

    bool reset_seq(uint32_t seq) noexcept;
    void reset_all() noexcept;

    // Begin speculative verify step of depth `draft_k` (0..max_draft_k) for `seq`.
    // Populates `1 + draft_k` strictly distinct physical slot IDs and HBM VAs.
    bool begin_verify_step(uint32_t              seq,
                           uint32_t              draft_k,
                           HybridVerifySlotPlan& out_plan) noexcept;

    // Commit ONLY `draft_slots[accepted_count - 1]` (`1 <= accepted_count <= draft_k + 1`)
    // as the new canonical slot via O(1) index swap (zero state copy!).
    // Rejects `accepted_count <= 0` or out-of-range counts cleanly without mutating canonical state
    // (prevents upstream `O_GDN_SPEC_BUG_UPSTREAM_1202` zero-accepted overwrite bug).
    bool commit_accepted(uint32_t  seq,
                         int32_t   accepted_count,
                         uint32_t* out_new_canonical_slot = nullptr) noexcept;

    // Convenience commit driven directly from on-device 128-byte `MtpState`.
    bool commit_from_mtp_state(uint32_t        seq,
                               const MtpState& state,
                               uint32_t*       out_new_canonical_slot = nullptr) noexcept;

    // Cancel an uncommitted verify step without changing the canonical slot.
    bool abort_verify_step(uint32_t seq) noexcept;

    bool     valid() const noexcept { return valid_; }
    uint32_t max_seqs() const noexcept { return max_seqs_; }
    uint32_t max_draft_k() const noexcept { return max_draft_k_; }
    uint32_t slots_per_seq() const noexcept { return slots_per_seq_; }
    uint32_t total_slots() const noexcept { return max_seqs_ * slots_per_seq_; }
    uint64_t recurrent_slot_bytes() const noexcept { return recurrent_slot_bytes_; }
    uint64_t conv_slot_bytes() const noexcept { return conv_slot_bytes_; }
    uint64_t total_recurrent_bytes() const noexcept { return total_recurrent_bytes_; }
    uint64_t total_conv_bytes() const noexcept { return total_conv_bytes_; }

    uint32_t canonical_slot(uint32_t seq) const noexcept;
    uint64_t canonical_recurrent_va(uint32_t seq) const noexcept;
    uint64_t canonical_conv_va(uint32_t seq) const noexcept;
    uint64_t recurrent_slot_va(uint32_t global_slot) const noexcept;
    uint64_t conv_slot_va(uint32_t global_slot) const noexcept;
    bool     has_pending_verify(uint32_t seq) const noexcept;

    uint64_t total_commits() const noexcept { return total_commits_; }
    uint64_t total_pointer_swaps() const noexcept { return total_pointer_swaps_; }
    uint64_t total_state_copies() const noexcept { return 0ULL; } // Always zero-copy O(1) swap

    // Exact per-slot byte calculators matching `models/glm53_flash.json` (34 KDA layers)
    // and `models/qwen4_35b_a3b.json` (30 GDN layers), both FP32 state + k=4 BF16 conv1d.
    static uint64_t glm53_flash_recurrent_slot_bytes(uint32_t tp_world_size = 4u) noexcept;
    static uint64_t glm53_flash_conv_slot_bytes(uint32_t tp_world_size = 4u) noexcept;
    static uint64_t qwen4_35b_a3b_recurrent_slot_bytes(uint32_t tp_world_size = 4u) noexcept;
    static uint64_t qwen4_35b_a3b_conv_slot_bytes(uint32_t tp_world_size = 4u) noexcept;

private:
    struct SeqEntry {
        uint32_t canonical_local = 0u; // Local slot index in [0, slots_per_seq_)
        uint32_t active_draft_k  = 0u;
        bool     verify_pending  = false;
        uint64_t commit_count    = 0ULL;
        std::array<uint32_t, kMtpMaxDraftK + 1> draft_locals{};
    };

    bool                  valid_                 = false;
    uint32_t              max_seqs_              = 0u;
    uint32_t              max_draft_k_           = 0u;
    uint32_t              slots_per_seq_         = 0u;
    uint64_t              recurrent_base_va_     = 0ULL;
    uint64_t              recurrent_slot_bytes_  = 0ULL;
    uint64_t              total_recurrent_bytes_ = 0ULL;
    uint64_t              conv_base_va_          = 0ULL;
    uint64_t              conv_slot_bytes_       = 0ULL;
    uint64_t              total_conv_bytes_      = 0ULL;
    uint64_t              total_commits_         = 0ULL;
    uint64_t              total_pointer_swaps_   = 0ULL;
    std::vector<SeqEntry> seqs_;
};

// ============================================================================
// Calibrated Per-Model MTP Concurrency Cutoff Policy
// (`O_WRIGHT_AUTHOR_REPLY2_1206`, `K_PLAN21_FACT_CHECK_1203`)
// ============================================================================
// Smoothly steps speculative draft width K = 3 -> 2 -> 1 -> 0 as `active_batch`
// approaches the compute ridge or `mean_accept_rate` drops below threshold
// (disables speculation cleanly when `active_batch >= 32` or `mean_accept_rate < 0.25f`).

struct MtpBatchCutoffEntry {
    uint32_t max_active_batch = 0u;    // Inclusive upper bound on active_batch
    uint32_t max_draft_k      = 0u;    // Maximum draft K allowed in this batch band
    float    min_accept_rate  = 0.25f; // Minimum mean accept rate required for this K
};

class MtpConcurrencyPolicy {
public:
    static constexpr float    kDefaultMinAcceptRate   = 0.25f;
    static constexpr uint32_t kDefaultHardDisableBatch = 32u;

    MtpConcurrencyPolicy() = default;
    MtpConcurrencyPolicy(std::string                      model_name,
                         std::vector<MtpBatchCutoffEntry> table,
                         float                            min_global_accept_rate = kDefaultMinAcceptRate,
                         uint32_t                         hard_disable_batch = kDefaultHardDisableBatch);

    // Calibrated draft width recommendation in [0, kMtpMaxDraftK].
    // Guaranteed monotonically non-increasing in `active_batch` and monotonically
    // non-decreasing in `mean_accept_rate` (returns 0 on batch==0, batch>=hard_disable_batch,
    // mean_accept_rate < min_global_accept_rate, or NaN).
    uint32_t recommended_draft_k(uint32_t active_batch,
                                 float    mean_accept_rate) const noexcept;

    bool should_speculate(uint32_t active_batch,
                          float    mean_accept_rate) const noexcept {
        return recommended_draft_k(active_batch, mean_accept_rate) > 0u;
    }

    const std::string& model_name() const noexcept { return model_name_; }
    const std::vector<MtpBatchCutoffEntry>& table() const noexcept { return table_; }
    float    min_global_accept_rate() const noexcept { return min_global_accept_rate_; }
    uint32_t hard_disable_batch() const noexcept { return hard_disable_batch_; }

    // Calibrated model presets.
    static MtpConcurrencyPolicy glm53_flash();
    static MtpConcurrencyPolicy qwen4_35b_a3b();

private:
    std::string                      model_name_;
    std::vector<MtpBatchCutoffEntry> table_;
    float                            min_global_accept_rate_ = kDefaultMinAcceptRate;
    uint32_t                         hard_disable_batch_     = kDefaultHardDisableBatch;
};

} // namespace banz
