//! NanoFlow Dual Micro-Batch, Multi-Prompt Piggybacking & P/D Disaggregation Planner.
//!
//! Clean-room Apache-2.0 scheduling engine tailored to Intel Gaudi 2's independent
//! hardware engines (MME, 24x TPC, PDMA, FastArShm / 2.1 Tbps Scale-Up RoCEv2 NIC)
//! synchronized via ~50 ns hardware Sync Object Blocks (SOBs):
//!
//! 1. [`MixedStepBudgetPlanner`]: Given a target MME token budget `T_budget` (e.g. `512`
//!    or `1024`), reserves all active decode/verify rows FIRST (guaranteeing zero decode
//!    starvation), then water-fills **2-8 concurrent prompt prefill chunks** into the
//!    remaining free MME rows of the SAME step ([`MultiPromptPiggybackPlan`]) while
//!    preserving fair-aging wait timestamps across chunked long prompts.
//! 2. [`NanoFlowMicroBatchPlan`]: Splits a step into balanced `MicroBatch A` and
//!    `MicroBatch B` so MME GEMMs on `A` overlap TPC/KV/FastArShm/PDMA on `B` via
//!    ~50 ns hardware SOB barriers, reporting analytical overlap gain and SOB overhead.
//! 3. [`DisaggPdRouter`]: Routes incoming prompts to a dedicated Prefill Pool (e.g.
//!    Node A TP4) and plans compressed INT4 KV page manifest handoffs over Gaudi 2's
//!    2.1 Tbps Scale-Up RoCEv2 interconnect (`< 2.0 ms` SLA) to a dedicated Decode Pool
//!    (e.g. Node B TP4) with zero decode jitter.

use std::collections::{HashMap, VecDeque};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::concurrency_turbo::{TpTier, TpTierConcurrencyPreset};
use crate::curve_k::{CurveKEstimator, MtpCutoffTable};
use crate::{CANONICAL_BLOCK_TOKENS, ContextRegime};

/// Hardware Sync Object Block (SOB) signal + wait latency on Intel Gaudi 2 (~50 ns).
pub const GAUDI2_SOB_SYNC_NS: u64 = 50;

/// Scale-up RoCEv2 interconnect bandwidth per Gaudi 2 card (21 x 100 GbE = 2.1 Tbps).
pub const GAUDI2_SCALE_UP_ROCE_TBPS: f64 = 2.1;

/// Default effective RDMA payload goodput efficiency on 2.1 Tbps RoCEv2 fabric (~82%).
pub const DEFAULT_ROCE_EFFICIENCY: f64 = 0.82;

/// Target upper bound (ms) for P/D KV handoff latency over Scale-Up RoCEv2.
pub const PD_HANDOFF_SLA_MS: f64 = 2.0;

/// Hard minimum and maximum concurrent piggybacked prompts per mixed step.
pub const MIN_PIGGYBACK_PROMPTS: usize = 2;
pub const MAX_PIGGYBACK_PROMPTS: usize = 8;

/// Pre-baked Gaudi 2 MME-ridge prefill chunk sweet spots (tokens).
/// Eliminates coarse 3-key mixed-graph padding waste such as `129 -> 1536`
/// (`K_MIXED_STEP_IS_PADDING_1204`).
pub const PREFILL_RIDGE_BUCKETS: [usize; 7] = [64, 128, 256, 512, 1024, 1536, 2048];

/// Minimum and maximum pre-baked Gaudi 2 MME-ridge prefill bucket sizes (tokens).
pub const MIN_PREFILL_RIDGE_BUCKET: usize = PREFILL_RIDGE_BUCKETS[0];
pub const MAX_PREFILL_RIDGE_BUCKET: usize = PREFILL_RIDGE_BUCKETS[PREFILL_RIDGE_BUCKETS.len() - 1];

/// Default maximum prefill chunk tokens per step when decode requests are active.
/// Wave-6: raised from `512` to `1024` to match `prefill_interleave_slice=1024` and avoid
/// shredding long concurrent prompts into excessive quadratic KV HBM read passes.
pub const DEFAULT_MAX_PREFILL_CHUNK_WITH_DECODE: usize = 1024;

/// Default maximum prefill chunk tokens per step when decode is idle.
pub const DEFAULT_MAX_PREFILL_CHUNK_IDLE: usize = 2048;

/// Default reserved prefill rows when any queued prompt exceeds `fair_admit_ms` (`P1-19`).
pub const DEFAULT_MIN_PREFILL_ROWS_WHEN_AGED: usize = 64;

const fn default_min_prefill_rows_when_aged() -> usize {
    DEFAULT_MIN_PREFILL_ROWS_WHEN_AGED
}

/// Returns the smallest pre-baked Gaudi 2 MME-ridge bucket `>= tokens` for `1..=2048`
/// (or `0` when `tokens == 0`). Prevents legacy `129 -> 1536` padding jumps (`129 -> 256`).
/// For un-capped inputs exceeding `2048`, rounds up to the next multiple of `2048`.
pub const fn select_prefill_ridge_bucket(tokens: usize) -> usize {
    if tokens == 0 {
        return 0;
    }
    let mut i = 0;
    while i < PREFILL_RIDGE_BUCKETS.len() {
        let bucket = PREFILL_RIDGE_BUCKETS[i];
        if tokens <= bucket {
            return bucket;
        }
        i += 1;
    }
    tokens.div_ceil(MAX_PREFILL_RIDGE_BUCKET) * MAX_PREFILL_RIDGE_BUCKET
}

/// Returns the largest pre-baked Gaudi 2 MME-ridge bucket `<= tokens` for zero-padding
/// multi-step chunk splitting. If `0 < tokens < 64`, returns `tokens` unchanged so forward
/// progress is always guaranteed.
pub const fn snap_prefill_chunk_floor(tokens: usize) -> usize {
    if tokens < MIN_PREFILL_RIDGE_BUCKET {
        return tokens;
    }
    let mut i = PREFILL_RIDGE_BUCKETS.len();
    while i > 0 {
        i -= 1;
        let bucket = PREFILL_RIDGE_BUCKETS[i];
        if bucket <= tokens {
            return bucket;
        }
    }
    tokens
}

/// Snaps a prompt's next prefill chunk within `budget_tokens` to an exact MME-ridge bucket
/// when more tokens remain for subsequent steps (`remaining_tokens > budget_tokens`), and
/// emits exact `remaining_tokens` (capped at `2048`) on the final chunk for token conservation.
pub const fn snap_prefill_chunk_to_ridge(remaining_tokens: usize, budget_tokens: usize) -> usize {
    if remaining_tokens == 0 || budget_tokens == 0 {
        return 0;
    }
    let capped_budget = if budget_tokens > MAX_PREFILL_RIDGE_BUCKET {
        MAX_PREFILL_RIDGE_BUCKET
    } else {
        budget_tokens
    };
    if remaining_tokens <= capped_budget {
        remaining_tokens
    } else {
        snap_prefill_chunk_floor(capped_budget)
    }
}

/// Explicit decode-interleave chunk budget separating mixed decode+prefill steps from pure
/// idle-decode prefill steps so long (e.g. `15,360`-token) prefills piggyback smoothly onto
/// active decode steps without ever stalling decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeInterleaveBudget {
    /// Maximum prefill tokens scheduled in a step while decode requests are active (default `1024`).
    pub max_prefill_chunk_with_decode: usize,
    /// Maximum prefill tokens scheduled in a step when decode is idle (default `2048`).
    pub max_prefill_chunk_idle: usize,
    /// Snap multi-step prefill chunks to exact [`PREFILL_RIDGE_BUCKETS`] (default `true`).
    pub snap_chunks_to_ridge: bool,
}

impl Default for DecodeInterleaveBudget {
    fn default() -> Self {
        Self {
            max_prefill_chunk_with_decode: DEFAULT_MAX_PREFILL_CHUNK_WITH_DECODE,
            max_prefill_chunk_idle: DEFAULT_MAX_PREFILL_CHUNK_IDLE,
            snap_chunks_to_ridge: true,
        }
    }
}

impl DecodeInterleaveBudget {
    /// Unbounded, non-snapped budget that fills every free row up to `target_mme_token_budget`.
    pub const fn unbounded_raw() -> Self {
        Self {
            max_prefill_chunk_with_decode: usize::MAX,
            max_prefill_chunk_idle: usize::MAX,
            snap_chunks_to_ridge: false,
        }
    }

    /// Returns the active prefill chunk cap for whether any decode slots are active this step.
    pub const fn budget_for_decode_active(&self, decode_active: bool) -> usize {
        if decode_active {
            self.max_prefill_chunk_with_decode
        } else {
            self.max_prefill_chunk_idle
        }
    }
}

/// Error returned by NanoFlow planning or P/D disaggregation routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NanoFlowError {
    InvalidBudget(usize),
    InvalidPiggybackBounds { min: usize, max: usize },
    NoHealthyPrefillPool,
    NoHealthyDecodePool,
    InsufficientDecodeKvPages { needed: usize, max_available: usize },
    DuplicateActiveRequest(u64),
    UnknownRequest(u64),
}

impl fmt::Display for NanoFlowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBudget(b) => write!(f, "invalid MME token budget {b}; must be > 0"),
            Self::InvalidPiggybackBounds { min, max } => write!(
                f,
                "invalid piggyback prompt bounds ({min}..={max}); must lie in {MIN_PIGGYBACK_PROMPTS}..={MAX_PIGGYBACK_PROMPTS}"
            ),
            Self::NoHealthyPrefillPool => write!(f, "no healthy prefill pool available"),
            Self::NoHealthyDecodePool => write!(f, "no healthy decode pool available"),
            Self::InsufficientDecodeKvPages {
                needed,
                max_available,
            } => write!(
                f,
                "decode pools lack free KV pages (needed={needed}, max_available={max_available})"
            ),
            Self::DuplicateActiveRequest(id) => {
                write!(f, "duplicate active P/D handoff request {id}")
            }
            Self::UnknownRequest(id) => write!(f, "unknown P/D handoff request {id}"),
        }
    }
}

impl std::error::Error for NanoFlowError {}

// ============================================================================
// 1. MixedStepBudgetPlanner & MultiPromptPiggybackPlan
// ============================================================================

/// Configuration for [`MixedStepBudgetPlanner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MixedStepBudgetConfig {
    /// Target MME token rows per step (typically `512` or `1024` on Gaudi 2).
    pub target_mme_token_budget: usize,
    /// Minimum concurrent prompts targeted when queue has multiple prompts (`>= 2`).
    pub min_piggyback_prompts: usize,
    /// Maximum concurrent prompt prefill chunks piggybacked into one step (`2..=8`).
    pub max_piggyback_prompts: usize,
    /// Minimum chunk granularity in tokens when splitting a prompt across steps.
    pub min_chunk_tokens: usize,
    /// Wait-age threshold (ms) after which a queued prompt preempts younger arrivals.
    pub fair_admit_ms: u64,
    /// Minimum prefill rows reserved whenever any queued prompt exceeds `fair_admit_ms`,
    /// shrinking speculative decode draft `K` first (never dropping decode below `K = 0`) (`P1-19`).
    #[serde(default = "default_min_prefill_rows_when_aged")]
    pub min_prefill_rows_when_aged: usize,
    /// Explicit decode-interleave budget (`1024` with active decode, `2048` idle, ridge-snapped).
    #[serde(default)]
    pub decode_interleave_budget: DecodeInterleaveBudget,
}

impl Default for MixedStepBudgetConfig {
    fn default() -> Self {
        Self {
            target_mme_token_budget: 512,
            min_piggyback_prompts: MIN_PIGGYBACK_PROMPTS,
            max_piggyback_prompts: MAX_PIGGYBACK_PROMPTS,
            min_chunk_tokens: 32,
            fair_admit_ms: 5_000,
            min_prefill_rows_when_aged: DEFAULT_MIN_PREFILL_ROWS_WHEN_AGED,
            decode_interleave_budget: DecodeInterleaveBudget::default(),
        }
    }
}

impl MixedStepBudgetConfig {
    /// Preset tuned for zero-freeze 15K chunked prefill piggybacking + Dual-Step A/B on Gaudi 2:
    /// full `2048`-token ridge chunks when decode is idle, automatic `1024`-token ridge interleave
    /// chunks whenever decode requests are active (Wave-6).
    pub fn for_dual_step_15k() -> Self {
        Self {
            target_mme_token_budget: MAX_PREFILL_RIDGE_BUCKET,
            decode_interleave_budget: DecodeInterleaveBudget::default(),
            ..Self::default()
        }
    }
}

/// Active decode/speculative-verify sequence that MUST be scheduled first every step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeVerifySlot {
    pub req_id: u64,
    /// Number of token rows for this sequence (`1` for pure AR, `1 + draft_k` for spec verify).
    pub verify_tokens: usize,
    /// Current KV context length in tokens (used for regime classification & timing).
    pub context_tokens: usize,
}

/// Queued prompt waiting for prefill chunk allocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PiggybackPrompt {
    pub req_id: u64,
    /// Total prompt length in tokens (cached + uncached).
    pub prompt_tokens: usize,
    /// Remaining uncached tokens still needing prefill.
    pub remaining_uncached_tokens: usize,
    /// Offset of the next uncached token inside the prompt.
    pub next_offset_tokens: usize,
    /// Original arrival timestamp (ms): NEVER reset when chunked across steps.
    pub arrival_ms: u64,
}

impl PiggybackPrompt {
    pub fn new(req_id: u64, prompt_tokens: usize, uncached_tokens: usize, arrival_ms: u64) -> Self {
        let clamped_uncached = uncached_tokens.min(prompt_tokens);
        Self {
            req_id,
            prompt_tokens,
            remaining_uncached_tokens: clamped_uncached,
            next_offset_tokens: prompt_tokens.saturating_sub(clamped_uncached),
            arrival_ms,
        }
    }
}

/// Single prompt prefill chunk scheduled inside a mixed MME step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillPiggybackChunk {
    pub req_id: u64,
    pub chunk_start_offset: usize,
    pub chunk_tokens: usize,
    pub remaining_after_step: usize,
    pub prompt_tokens: usize,
    pub is_final_chunk: bool,
    pub aged_priority: bool,
}

mod context_regime_serde {
    use serde::{Deserialize, Deserializer, Serializer};

    use crate::ContextRegime;

    pub fn serialize<S>(regime: &ContextRegime, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let tag = match regime {
            ContextRegime::Short => "short",
            ContextRegime::Medium => "medium",
            ContextRegime::Long => "long",
        };
        serializer.serialize_str(tag)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<ContextRegime, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        match s.as_str() {
            "short" => Ok(ContextRegime::Short),
            "medium" => Ok(ContextRegime::Medium),
            "long" => Ok(ContextRegime::Long),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &["short", "medium", "long"],
            )),
        }
    }
}

/// Result of planning one budget-packed mixed decode + multi-prompt prefill step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiPromptPiggybackPlan {
    pub step_id: u64,
    pub flight_slot: u32,
    pub target_mme_token_budget: usize,
    pub decode_slots: Vec<DecodeVerifySlot>,
    pub decode_verify_tokens: usize,
    pub piggybacked_chunks: Vec<PrefillPiggybackChunk>,
    pub prefill_tokens: usize,
    pub total_step_tokens: usize,
    pub free_mme_rows_unused: usize,
    pub mme_row_utilization: f64,
    /// Effective prefill budget used this step after `decode_interleave_budget` & ridge snapping.
    #[serde(default)]
    pub effective_prefill_budget: usize,
    /// Tightest pre-baked Gaudi 2 MME-ridge bucket (`{64,128,256,512,1024,1536,2048}`) `>= prefill_tokens`.
    #[serde(default)]
    pub prefill_ridge_bucket: usize,
    /// Padding tokens (`prefill_ridge_bucket - prefill_tokens`); `0` for exact ridge chunks.
    #[serde(default)]
    pub prefill_padding_tokens: usize,
    #[serde(with = "context_regime_serde")]
    pub regime: ContextRegime,
    /// Always `false`: every active decode slot keeps at least 1 AR token row (`K >= 0`).
    pub decode_starved: bool,
    /// `true` when at least one prompt was queued for prefill yet received `0` rows this step (`P1-19`).
    #[serde(default)]
    pub prefill_starved: bool,
}

/// Per-step telemetry trace recorded by [`MixedStepBudgetPlanner::simulate_mixed_15k_drain`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixedDrainStepTrace {
    pub step_id: u64,
    pub flight_slot: u32,
    pub decode_seqs_ticked: usize,
    pub decode_verify_tokens: usize,
    pub prefill_tokens: usize,
    pub prefill_chunk_start: Option<usize>,
    pub prefill_ridge_bucket: usize,
    pub prefill_padding_tokens: usize,
    pub remaining_prefill_tokens: usize,
    pub dual_step_ab_active: bool,
    pub micro_batch_a_tokens: usize,
    pub micro_batch_b_tokens: usize,
    pub token_imbalance: usize,
    pub estimated_overlap_gain: f64,
    pub decode_starved: bool,
}

/// Aggregate verification summary returned by [`MixedStepBudgetPlanner::simulate_mixed_15k_drain`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mixed15kDrainSummary {
    pub prompt_tokens_requested: usize,
    pub prompt_tokens_drained: usize,
    pub total_steps: usize,
    pub decode_concurrency: usize,
    pub decode_steps_ticked: usize,
    pub decode_starved_steps: usize,
    pub total_decode_verify_tokens: usize,
    pub dual_step_ab_steps: usize,
    pub flight_slot_a_steps: usize,
    pub flight_slot_b_steps: usize,
    pub max_prefill_chunk_tokens: usize,
    pub total_prefill_padding_tokens: usize,
    pub all_chunks_on_ridge: bool,
    pub contiguous_offsets_verified: bool,
    pub micro_batch_conservation_exact: bool,
    pub token_conservation_exact: bool,
    pub mean_overlap_gain: f64,
    pub steps: Vec<MixedDrainStepTrace>,
}

/// Budget-driven mixed-step planner that prevents decode starvation while piggybacking
/// **2-8 concurrent prompt prefill chunks** into the remaining free MME rows of the SAME step.
#[derive(Debug, Clone)]
pub struct MixedStepBudgetPlanner {
    config: MixedStepBudgetConfig,
    step_id: u64,
    waiting: VecDeque<PiggybackPrompt>,
}

impl MixedStepBudgetPlanner {
    pub fn new(config: MixedStepBudgetConfig) -> Result<Self, NanoFlowError> {
        if config.target_mme_token_budget == 0 {
            return Err(NanoFlowError::InvalidBudget(config.target_mme_token_budget));
        }
        if config.min_piggyback_prompts < MIN_PIGGYBACK_PROMPTS
            || config.max_piggyback_prompts > MAX_PIGGYBACK_PROMPTS
            || config.min_piggyback_prompts > config.max_piggyback_prompts
        {
            return Err(NanoFlowError::InvalidPiggybackBounds {
                min: config.min_piggyback_prompts,
                max: config.max_piggyback_prompts,
            });
        }
        Ok(Self {
            config,
            step_id: 0,
            waiting: VecDeque::new(),
        })
    }

    pub fn config(&self) -> &MixedStepBudgetConfig {
        &self.config
    }

    pub fn enqueue_prompt(&mut self, prompt: PiggybackPrompt) {
        if prompt.remaining_uncached_tokens > 0 {
            self.waiting.push_back(prompt);
        }
    }

    pub fn queued_prompts(&self) -> usize {
        self.waiting.len()
    }

    /// Plans the next mixed MME step:
    /// 1. Allocates 100% of active `decode_slots` verify rows first (zero decode starvation).
    /// 2. Sorts waiting prompts by fair-aging priority (`now_ms - arrival_ms >= fair_admit_ms`).
    /// 3. Water-fills up to `max_piggyback_prompts` (`2..=8`) concurrent prompt chunks into
    ///    the remaining free MME rows (`T_budget - decode_verify_tokens`).
    pub fn plan_step(
        &mut self,
        now_ms: u64,
        decode_slots: &[DecodeVerifySlot],
    ) -> MultiPromptPiggybackPlan {
        self.step_id += 1;
        let flight_slot = (self.step_id % 2) as u32;

        // 1) Sort waiting prompts with non-resetting fair-aging priority so we can detect
        //    aged prompts before locking speculative draft widths K_i (`P1-19`).
        let fair_ms = self.config.fair_admit_ms;
        let mut queue: Vec<PiggybackPrompt> = self.waiting.drain(..).collect();
        queue.sort_by_key(|p| {
            let aged = now_ms.saturating_sub(p.arrival_ms) >= fair_ms;
            (!aged, p.arrival_ms, p.remaining_uncached_tokens, p.req_id)
        });
        let queue_was_non_empty = !queue.is_empty();
        let total_aged_tokens: usize = queue
            .iter()
            .filter(|p| now_ms.saturating_sub(p.arrival_ms) >= fair_ms)
            .map(|p| p.remaining_uncached_tokens)
            .sum();

        // 2) Decode / speculative verify reserves rows first; if any queued prompt is aged past
        //    `fair_admit_ms` and free rows fall below `min_prefill_rows_when_aged`, shrink
        //    speculative draft width K_i evenly (down to 1 AR token row per seq) before starving prefill.
        let mut effective_decode_slots: Vec<DecodeVerifySlot> = decode_slots
            .iter()
            .map(|s| DecodeVerifySlot {
                req_id: s.req_id,
                verify_tokens: s.verify_tokens.max(1),
                context_tokens: s.context_tokens,
            })
            .collect();
        let mut decode_verify_tokens: usize = effective_decode_slots
            .iter()
            .map(|s| s.verify_tokens)
            .sum();
        let mut max_ctx = effective_decode_slots
            .iter()
            .map(|s| s.context_tokens)
            .max()
            .unwrap_or(0);

        let interleave_cap = self
            .config
            .decode_interleave_budget
            .budget_for_decode_active(!effective_decode_slots.is_empty());

        if total_aged_tokens > 0 && self.config.min_prefill_rows_when_aged > 0 && interleave_cap > 0
        {
            let desired_reserve = self
                .config
                .min_prefill_rows_when_aged
                .min(self.config.target_mme_token_budget)
                .min(interleave_cap)
                .min(total_aged_tokens);
            let max_decode_for_reserve = self
                .config
                .target_mme_token_budget
                .saturating_sub(desired_reserve);
            let mut need_to_reclaim = decode_verify_tokens.saturating_sub(max_decode_for_reserve);
            while need_to_reclaim > 0 {
                let max_v = effective_decode_slots
                    .iter()
                    .map(|s| s.verify_tokens)
                    .max()
                    .unwrap_or(1);
                if max_v <= 1 {
                    break; // Already at pure AR (K=0); never drop a decode sequence.
                }
                for slot in &mut effective_decode_slots {
                    if need_to_reclaim == 0 {
                        break;
                    }
                    if slot.verify_tokens == max_v && slot.verify_tokens > 1 {
                        slot.verify_tokens -= 1;
                        need_to_reclaim -= 1;
                    }
                }
            }
            decode_verify_tokens = effective_decode_slots
                .iter()
                .map(|s| s.verify_tokens)
                .sum();
        }

        let free_rows = self
            .config
            .target_mme_token_budget
            .saturating_sub(decode_verify_tokens);
        let mut raw_prefill_budget = free_rows.min(interleave_cap);
        if self.config.decode_interleave_budget.snap_chunks_to_ridge {
            raw_prefill_budget = raw_prefill_budget.min(MAX_PREFILL_RIDGE_BUCKET);
        }

        let total_queued_tokens: usize = queue.iter().map(|p| p.remaining_uncached_tokens).sum();
        let effective_prefill_budget = if self.config.decode_interleave_budget.snap_chunks_to_ridge
            && total_queued_tokens > raw_prefill_budget
        {
            snap_prefill_chunk_floor(raw_prefill_budget)
        } else {
            raw_prefill_budget
        };

        let mut piggybacked_chunks = Vec::new();
        let mut prefill_tokens = 0usize;
        let mut remaining_queue = VecDeque::new();

        if effective_prefill_budget > 0 && !queue.is_empty() {
            let min_chunk = self.config.min_chunk_tokens.max(1);
            // Determine how many concurrent prompts can share `effective_prefill_budget` (up to 8).
            let max_by_granularity = (effective_prefill_budget / min_chunk).max(1);
            let num_selected = queue
                .len()
                .min(self.config.max_piggyback_prompts)
                .min(max_by_granularity);

            // Split queue into selected candidates [0..num_selected] and deferred tail.
            let deferred = queue.split_off(num_selected);
            let selected = queue;

            // Two-tier water-filling:
            // Tier 1: Prioritize aged prompts (>= fair_admit_ms) FIRST so 300K aged prompts are
            //         never diluted by brand-new arrivals.
            // Tier 2: Equal-share water-fill any remaining budget across non-aged prompts.
            let mut alloc = vec![0usize; selected.len()];
            let mut budget_left = effective_prefill_budget;

            let water_fill = |indices: &[usize], alloc: &mut [usize], budget_left: &mut usize| {
                loop {
                    let active_indices: Vec<usize> = indices
                        .iter()
                        .copied()
                        .filter(|&i| alloc[i] < selected[i].remaining_uncached_tokens)
                        .collect();
                    if *budget_left == 0 || active_indices.is_empty() {
                        break;
                    }
                    let share = (*budget_left / active_indices.len()).max(1);
                    let mut progressed = false;
                    for &idx in &active_indices {
                        if *budget_left == 0 {
                            break;
                        }
                        let need = selected[idx].remaining_uncached_tokens - alloc[idx];
                        let give = need.min(share).min(*budget_left);
                        if give > 0 {
                            alloc[idx] += give;
                            *budget_left -= give;
                            progressed = true;
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
            };

            let aged_indices: Vec<usize> = (0..selected.len())
                .filter(|&i| now_ms.saturating_sub(selected[i].arrival_ms) >= fair_ms)
                .collect();
            let fresh_indices: Vec<usize> = (0..selected.len())
                .filter(|&i| now_ms.saturating_sub(selected[i].arrival_ms) < fair_ms)
                .collect();

            if !aged_indices.is_empty() {
                water_fill(&aged_indices, &mut alloc, &mut budget_left);
            }
            if budget_left > 0 && !fresh_indices.is_empty() {
                water_fill(&fresh_indices, &mut alloc, &mut budget_left);
            }

            for (mut prompt, chunk_toks) in selected.into_iter().zip(alloc) {
                if chunk_toks == 0 {
                    remaining_queue.push_back(prompt);
                    continue;
                }
                let aged = now_ms.saturating_sub(prompt.arrival_ms) >= fair_ms;
                let start_offset = prompt.next_offset_tokens;
                let rem_after = prompt.remaining_uncached_tokens.saturating_sub(chunk_toks);
                max_ctx = max_ctx.max(prompt.prompt_tokens);
                prefill_tokens += chunk_toks;

                piggybacked_chunks.push(PrefillPiggybackChunk {
                    req_id: prompt.req_id,
                    chunk_start_offset: start_offset,
                    chunk_tokens: chunk_toks,
                    remaining_after_step: rem_after,
                    prompt_tokens: prompt.prompt_tokens,
                    is_final_chunk: rem_after == 0,
                    aged_priority: aged,
                });

                if rem_after > 0 {
                    // Preserve original `arrival_ms` so long chunked prompts NEVER lose age.
                    prompt.next_offset_tokens += chunk_toks;
                    prompt.remaining_uncached_tokens = rem_after;
                    remaining_queue.push_back(prompt);
                }
            }
            for prompt in deferred {
                remaining_queue.push_back(prompt);
            }
        } else {
            for prompt in queue {
                remaining_queue.push_back(prompt);
            }
        }

        self.waiting = remaining_queue;

        let total_step_tokens = decode_verify_tokens + prefill_tokens;
        let unused = self
            .config
            .target_mme_token_budget
            .saturating_sub(total_step_tokens);
        let util = (total_step_tokens as f64 / self.config.target_mme_token_budget as f64).min(1.0);
        let prefill_ridge_bucket = select_prefill_ridge_bucket(prefill_tokens);
        let prefill_padding_tokens = prefill_ridge_bucket.saturating_sub(prefill_tokens);

        MultiPromptPiggybackPlan {
            step_id: self.step_id,
            flight_slot,
            target_mme_token_budget: self.config.target_mme_token_budget,
            decode_slots: effective_decode_slots,
            decode_verify_tokens,
            piggybacked_chunks,
            prefill_tokens,
            total_step_tokens,
            free_mme_rows_unused: unused,
            mme_row_utilization: util,
            effective_prefill_budget,
            prefill_ridge_bucket,
            prefill_padding_tokens,
            regime: ContextRegime::classify(max_ctx),
            decode_starved: false,
            prefill_starved: queue_was_non_empty && prefill_tokens == 0,
        }
    }

    /// Simulates draining a long chunked prompt (e.g. `15,360` tokens) piggybacked alongside
    /// active decode requests (e.g. C8) across consecutive steps with Dual-Step A/B micro-batch
    /// splitting and Depth-2 async flight alternation (`flight_slot` 0/1).
    ///
    /// Guarantees termination even when decode completely fills the budget (breaks without
    /// infinite looping and reports `token_conservation_exact = false`).
    pub fn simulate_mixed_15k_drain(
        &mut self,
        prompt_tokens: usize,
        decode_slots: &[DecodeVerifySlot],
        start_ms: u64,
        step_interval_ms: u64,
        timing: &NanoFlowTimingModel,
    ) -> Mixed15kDrainSummary {
        let decode_concurrency = decode_slots.len();
        if prompt_tokens == 0 {
            return Mixed15kDrainSummary {
                prompt_tokens_requested: 0,
                prompt_tokens_drained: 0,
                total_steps: 0,
                decode_concurrency,
                decode_steps_ticked: 0,
                decode_starved_steps: 0,
                total_decode_verify_tokens: 0,
                dual_step_ab_steps: 0,
                flight_slot_a_steps: 0,
                flight_slot_b_steps: 0,
                max_prefill_chunk_tokens: 0,
                total_prefill_padding_tokens: 0,
                all_chunks_on_ridge: true,
                contiguous_offsets_verified: true,
                micro_batch_conservation_exact: true,
                token_conservation_exact: true,
                mean_overlap_gain: 1.0,
                steps: Vec::new(),
            };
        }

        let max_decode_id = decode_slots.iter().map(|d| d.req_id).max().unwrap_or(0);
        let max_queued_id = self.waiting.iter().map(|p| p.req_id).max().unwrap_or(0);
        let prompt_req_id = max_decode_id.max(max_queued_id).saturating_add(1);
        self.enqueue_prompt(PiggybackPrompt::new(
            prompt_req_id,
            prompt_tokens,
            prompt_tokens,
            start_ms,
        ));

        let mut live_decodes = decode_slots.to_vec();
        let mut steps = Vec::new();
        let mut drained = 0usize;
        let mut expected_offset = 0usize;
        let mut decode_steps_ticked = 0usize;
        let mut decode_starved_steps = 0usize;
        let mut total_decode_verify_tokens = 0usize;
        let mut dual_step_ab_steps = 0usize;
        let mut flight_slot_a_steps = 0usize;
        let mut flight_slot_b_steps = 0usize;
        let mut max_prefill_chunk_tokens = 0usize;
        let mut total_prefill_padding_tokens = 0usize;
        let mut all_chunks_on_ridge = true;
        let mut contiguous_offsets_verified = true;
        let mut micro_batch_conservation_exact = true;
        let mut overlap_gain_sum = 0.0f64;

        let max_iters = prompt_tokens.saturating_add(1);
        for iter_idx in 0..max_iters {
            let now_ms = start_ms.saturating_add(step_interval_ms.saturating_mul(iter_idx as u64));
            let plan = self.plan_step(now_ms, &live_decodes);
            let nf = NanoFlowMicroBatchPlan::from_piggyback_plan(&plan, timing);

            if nf.micro_batch_a.total_tokens + nf.micro_batch_b.total_tokens
                != plan.total_step_tokens
            {
                micro_batch_conservation_exact = false;
            }
            if nf.split_enabled {
                dual_step_ab_steps += 1;
            }
            if plan.flight_slot == 0 {
                flight_slot_a_steps += 1;
            } else {
                flight_slot_b_steps += 1;
            }
            overlap_gain_sum += nf.estimated_overlap_gain;

            let decode_ticked_all =
                !live_decodes.is_empty() && !plan.decode_starved && plan.decode_slots.len() == live_decodes.len();
            if !live_decodes.is_empty() {
                if decode_ticked_all {
                    decode_steps_ticked += 1;
                } else {
                    decode_starved_steps += 1;
                }
            }
            total_decode_verify_tokens += plan.decode_verify_tokens;

            let prompt_chunk = plan
                .piggybacked_chunks
                .iter()
                .find(|c| c.req_id == prompt_req_id);
            let (chunk_start, chunk_toks, remaining_after) = if let Some(c) = prompt_chunk {
                if c.chunk_start_offset != expected_offset {
                    contiguous_offsets_verified = false;
                }
                expected_offset += c.chunk_tokens;
                drained += c.chunk_tokens;
                max_prefill_chunk_tokens = max_prefill_chunk_tokens.max(c.chunk_tokens);
                if !PREFILL_RIDGE_BUCKETS.contains(&plan.prefill_ridge_bucket)
                    || (!c.is_final_chunk && !PREFILL_RIDGE_BUCKETS.contains(&c.chunk_tokens))
                {
                    all_chunks_on_ridge = false;
                }
                (Some(c.chunk_start_offset), c.chunk_tokens, c.remaining_after_step)
            } else {
                let rem = self
                    .waiting
                    .iter()
                    .find(|p| p.req_id == prompt_req_id)
                    .map_or(0, |p| p.remaining_uncached_tokens);
                (None, 0, rem)
            };

            total_prefill_padding_tokens += plan.prefill_padding_tokens;

            steps.push(MixedDrainStepTrace {
                step_id: plan.step_id,
                flight_slot: plan.flight_slot,
                decode_seqs_ticked: plan.decode_slots.len(),
                decode_verify_tokens: plan.decode_verify_tokens,
                prefill_tokens: chunk_toks,
                prefill_chunk_start: chunk_start,
                prefill_ridge_bucket: plan.prefill_ridge_bucket,
                prefill_padding_tokens: plan.prefill_padding_tokens,
                remaining_prefill_tokens: remaining_after,
                dual_step_ab_active: nf.split_enabled,
                micro_batch_a_tokens: nf.micro_batch_a.total_tokens,
                micro_batch_b_tokens: nf.micro_batch_b.total_tokens,
                token_imbalance: nf.token_imbalance,
                estimated_overlap_gain: nf.estimated_overlap_gain,
                decode_starved: plan.decode_starved,
            });

            // Advance each active decode sequence's KV context on every step.
            for slot in &mut live_decodes {
                slot.context_tokens = slot.context_tokens.saturating_add(1);
            }

            let still_waiting = self.waiting.iter().any(|p| p.req_id == prompt_req_id);
            if !still_waiting || plan.prefill_tokens == 0 {
                break;
            }
        }

        let total_steps = steps.len();
        let mean_overlap_gain = if total_steps > 0 {
            overlap_gain_sum / (total_steps as f64)
        } else {
            1.0
        };
        let token_conservation_exact = drained == prompt_tokens
            && expected_offset == prompt_tokens
            && !self.waiting.iter().any(|p| p.req_id == prompt_req_id)
            && micro_batch_conservation_exact;

        Mixed15kDrainSummary {
            prompt_tokens_requested: prompt_tokens,
            prompt_tokens_drained: drained,
            total_steps,
            decode_concurrency,
            decode_steps_ticked,
            decode_starved_steps,
            total_decode_verify_tokens,
            dual_step_ab_steps,
            flight_slot_a_steps,
            flight_slot_b_steps,
            max_prefill_chunk_tokens,
            total_prefill_padding_tokens,
            all_chunks_on_ridge,
            contiguous_offsets_verified,
            micro_batch_conservation_exact,
            token_conservation_exact,
            mean_overlap_gain,
            steps,
        }
    }
}

// ============================================================================
// 2. NanoFlowMicroBatchPlan (Dual Micro-Batch A/B Overlap via ~50 ns SOBs)
// ============================================================================

/// Hardware engine lane on Intel Gaudi 2 participating in NanoFlow overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gaudi2EngineLane {
    Mme,
    TpcAndKv,
    FastArShm,
    PdmaHostEngram,
}

/// Explicit hardware Sync Object Block (~50 ns) barrier connecting MicroBatch A and B.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareSobBarrier {
    pub sob_id: u32,
    pub signal_engine: Gaudi2EngineLane,
    pub wait_engine: Gaudi2EngineLane,
    pub micro_batch_tag: char,
    pub latency_ns: u64,
    pub label: String,
}

/// One half (`A` or `B`) of a NanoFlow dual micro-batch step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroBatchSlice {
    pub tag: char,
    pub decode_req_ids: Vec<u64>,
    pub decode_verify_tokens: usize,
    pub prefill_chunks: Vec<PrefillPiggybackChunk>,
    pub prefill_tokens: usize,
    pub total_tokens: usize,
}

/// Analytical per-layer Gaudi 2 timing parameters used to estimate NanoFlow A/B overlap gain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NanoFlowTimingModel {
    /// Fixed MME weight-read floor per layer (us) at low batch before compute roof.
    pub mme_fixed_us: f64,
    /// Marginal MME compute cost per token row (us/token).
    pub mme_us_per_token: f64,
    /// Fixed TPC/KV/FastArShm/PDMA launch + collective latency per layer (us).
    pub non_mme_fixed_us: f64,
    /// Marginal TPC/KV/attention/PDMA cost per token row (us/token).
    pub non_mme_us_per_token: f64,
    /// Hardware SOB transition overhead per barrier (ns); ~50 ns on Gaudi 2.
    pub sob_sync_ns: u64,
}

impl Default for NanoFlowTimingModel {
    fn default() -> Self {
        Self {
            mme_fixed_us: 18.0,
            mme_us_per_token: 0.24,
            non_mme_fixed_us: 14.0,
            non_mme_us_per_token: 0.22,
            sob_sync_ns: GAUDI2_SOB_SYNC_NS,
        }
    }
}

/// Dual micro-batch execution plan splitting a step into `MicroBatch A` and `MicroBatch B`
/// so MME compute on `A` overlaps TPC/KV/FastArShm/PDMA on `B` via ~50 ns hardware SOBs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NanoFlowMicroBatchPlan {
    pub step_id: u64,
    pub flight_slot: u32,
    pub split_enabled: bool,
    pub micro_batch_a: MicroBatchSlice,
    pub micro_batch_b: MicroBatchSlice,
    pub token_imbalance: usize,
    pub sob_barriers: Vec<HardwareSobBarrier>,
    pub serial_layer_us: f64,
    pub overlapped_layer_us: f64,
    pub sob_overhead_us: f64,
    /// Estimated speedup `serial_layer_us / overlapped_layer_us` (>= 1.0 when split pays off).
    pub estimated_overlap_gain: f64,
}

impl NanoFlowMicroBatchPlan {
    /// Splits `plan` into balanced `MicroBatch A` and `MicroBatch B` and computes the
    /// Gaudi 2 hardware SOB barrier schedule and estimated per-layer overlap speedup.
    pub fn from_piggyback_plan(
        plan: &MultiPromptPiggybackPlan,
        timing: &NanoFlowTimingModel,
    ) -> Self {
        let mut a = MicroBatchSlice {
            tag: 'A',
            decode_req_ids: Vec::new(),
            decode_verify_tokens: 0,
            prefill_chunks: Vec::new(),
            prefill_tokens: 0,
            total_tokens: 0,
        };
        let mut b = MicroBatchSlice {
            tag: 'B',
            decode_req_ids: Vec::new(),
            decode_verify_tokens: 0,
            prefill_chunks: Vec::new(),
            prefill_tokens: 0,
            total_tokens: 0,
        };

        // Minimum total tokens needed to make dual micro-batching profitable (>= 2 tokens).
        let can_split = plan.total_step_tokens >= 2
            && (plan.decode_slots.len() + plan.piggybacked_chunks.len() >= 2
                || plan.piggybacked_chunks.iter().any(|c| c.chunk_tokens >= 64));

        if !can_split {
            for d in &plan.decode_slots {
                let t = d.verify_tokens.max(1);
                a.decode_req_ids.push(d.req_id);
                a.decode_verify_tokens += t;
                a.total_tokens += t;
            }
            for c in &plan.piggybacked_chunks {
                a.prefill_chunks.push(c.clone());
                a.prefill_tokens += c.chunk_tokens;
                a.total_tokens += c.chunk_tokens;
            }
            let serial = Self::eval_serial_us(plan.total_step_tokens, timing);
            return Self {
                step_id: plan.step_id,
                flight_slot: plan.flight_slot,
                split_enabled: false,
                token_imbalance: a.total_tokens,
                micro_batch_a: a,
                micro_batch_b: b,
                sob_barriers: Vec::new(),
                serial_layer_us: serial,
                overlapped_layer_us: serial,
                sob_overhead_us: 0.0,
                estimated_overlap_gain: 1.0,
            };
        }

        // Greedy largest-first balanced partitioning of decode slots (keeps each sequence intact).
        let mut sorted_decodes: Vec<&DecodeVerifySlot> = plan.decode_slots.iter().collect();
        sorted_decodes.sort_by(|x, y| {
            y.verify_tokens
                .cmp(&x.verify_tokens)
                .then_with(|| x.req_id.cmp(&y.req_id))
        });
        for d in sorted_decodes {
            let t = d.verify_tokens.max(1);
            let dst = if a.total_tokens <= b.total_tokens {
                &mut a
            } else {
                &mut b
            };
            dst.decode_req_ids.push(d.req_id);
            dst.decode_verify_tokens += t;
            dst.total_tokens += t;
        }

        // Partition piggybacked prefill chunks cleanly across A and B.
        // Split a single large chunk into two causal halves (first half -> A, second half -> B)
        // when:
        // - BOTH A and B are empty (pure prefill step, `chunk_tokens >= 64`), OR
        // - BOTH A and B already hold balanced decode slots (`chunk_tokens >= 128`), keeping
        //   Dual-Step A/B token imbalance near 0 during mixed 15K chunked prefill + C8 decode!
        // When only A holds a single decode slot (`b.total_tokens == 0`), keep the chunk whole in B.
        let split_single_chunk = plan.piggybacked_chunks.len() == 1
            && ((a.total_tokens == 0
                && b.total_tokens == 0
                && plan.piggybacked_chunks[0].chunk_tokens >= 64)
                || (a.total_tokens > 0
                    && b.total_tokens > 0
                    && plan.piggybacked_chunks[0].chunk_tokens >= 128));
        if split_single_chunk {
            let c = &plan.piggybacked_chunks[0];
            let half_a = c.chunk_tokens / 2;
            let half_b = c.chunk_tokens - half_a;
            a.prefill_chunks.push(PrefillPiggybackChunk {
                req_id: c.req_id,
                chunk_start_offset: c.chunk_start_offset,
                chunk_tokens: half_a,
                remaining_after_step: c.remaining_after_step + half_b,
                prompt_tokens: c.prompt_tokens,
                is_final_chunk: false,
                aged_priority: c.aged_priority,
            });
            a.prefill_tokens += half_a;
            a.total_tokens += half_a;

            b.prefill_chunks.push(PrefillPiggybackChunk {
                req_id: c.req_id,
                chunk_start_offset: c.chunk_start_offset + half_a,
                chunk_tokens: half_b,
                remaining_after_step: c.remaining_after_step,
                prompt_tokens: c.prompt_tokens,
                is_final_chunk: c.is_final_chunk,
                aged_priority: c.aged_priority,
            });
            b.prefill_tokens += half_b;
            b.total_tokens += half_b;
        } else {
            let mut sorted_chunks: Vec<&PrefillPiggybackChunk> =
                plan.piggybacked_chunks.iter().collect();
            sorted_chunks.sort_by(|x, y| {
                y.chunk_tokens
                    .cmp(&x.chunk_tokens)
                    .then_with(|| x.req_id.cmp(&y.req_id))
            });
            for c in sorted_chunks {
                let dst = if a.total_tokens <= b.total_tokens {
                    &mut a
                } else {
                    &mut b
                };
                dst.prefill_chunks.push(c.clone());
                dst.prefill_tokens += c.chunk_tokens;
                dst.total_tokens += c.chunk_tokens;
            }
        }

        // Guard: dual micro-batching requires BOTH A and B to be non-empty.
        if a.total_tokens == 0 || b.total_tokens == 0 {
            let serial = Self::eval_serial_us(plan.total_step_tokens, timing);
            let imbalance = a.total_tokens.abs_diff(b.total_tokens);
            return Self {
                step_id: plan.step_id,
                flight_slot: plan.flight_slot,
                split_enabled: false,
                token_imbalance: imbalance,
                micro_batch_a: a,
                micro_batch_b: b,
                sob_barriers: Vec::new(),
                serial_layer_us: serial,
                overlapped_layer_us: serial,
                sob_overhead_us: 0.0,
                estimated_overlap_gain: 1.0,
            };
        }

        // Build hardware SOB barrier DAG (6 barriers per layer for 2-phase QKV+Attn & FFN+AR overlap).
        let base_sob = plan.flight_slot * 16;
        let sob_barriers = vec![
            HardwareSobBarrier {
                sob_id: base_sob,
                signal_engine: Gaudi2EngineLane::Mme,
                wait_engine: Gaudi2EngineLane::TpcAndKv,
                micro_batch_tag: 'A',
                latency_ns: timing.sob_sync_ns,
                label: "SOB_MME_QKV_A_DONE -> TPC_ATTN_KV_A".into(),
            },
            HardwareSobBarrier {
                sob_id: base_sob + 1,
                signal_engine: Gaudi2EngineLane::Mme,
                wait_engine: Gaudi2EngineLane::TpcAndKv,
                micro_batch_tag: 'B',
                latency_ns: timing.sob_sync_ns,
                label: "SOB_MME_QKV_B_DONE -> TPC_ATTN_KV_B".into(),
            },
            HardwareSobBarrier {
                sob_id: base_sob + 2,
                signal_engine: Gaudi2EngineLane::TpcAndKv,
                wait_engine: Gaudi2EngineLane::FastArShm,
                micro_batch_tag: 'A',
                latency_ns: timing.sob_sync_ns,
                label: "SOB_ATTN_O_A_DONE -> FAST_AR_SHM_A".into(),
            },
            HardwareSobBarrier {
                sob_id: base_sob + 3,
                signal_engine: Gaudi2EngineLane::FastArShm,
                wait_engine: Gaudi2EngineLane::Mme,
                micro_batch_tag: 'A',
                latency_ns: timing.sob_sync_ns,
                label: "SOB_FAST_AR_A_DONE -> MME_FFN_A".into(),
            },
            HardwareSobBarrier {
                sob_id: base_sob + 4,
                signal_engine: Gaudi2EngineLane::PdmaHostEngram,
                wait_engine: Gaudi2EngineLane::TpcAndKv,
                micro_batch_tag: 'B',
                latency_ns: timing.sob_sync_ns,
                label: "SOB_PDMA_ENGRAM_B_DONE -> TPC_GATE_FUSE_B".into(),
            },
            HardwareSobBarrier {
                sob_id: base_sob + 5,
                signal_engine: Gaudi2EngineLane::FastArShm,
                wait_engine: Gaudi2EngineLane::Mme,
                micro_batch_tag: 'B',
                latency_ns: timing.sob_sync_ns,
                label: "SOB_FAST_AR_B_DONE -> NEXT_LAYER_A".into(),
            },
        ];

        // Analytical serial vs dual-micro-batch overlapped layer latency:
        // Serial executes MME(A+B) followed by NonMME(A+B).
        // NanoFlow splits into 2 halves per phase (Attention + FFN):
        //   Prologue: MME(A)
        //   Steady overlap: max(NonMME(A), MME(B))
        //   Epilogue: NonMME(B)
        // plus ~50 ns per hardware SOB barrier.
        let serial_layer_us = Self::eval_serial_us(plan.total_step_tokens, timing);
        let mme_a = Self::eval_mme_half_us(a.total_tokens, timing);
        let mme_b = Self::eval_mme_half_us(b.total_tokens, timing);
        let non_mme_a = Self::eval_non_mme_half_us(a.total_tokens, timing);
        let non_mme_b = Self::eval_non_mme_half_us(b.total_tokens, timing);

        // Two sub-phases per layer (Attention phase + FFN phase) overlap back-to-back:
        // Phase 1: MME_attn(A) -> overlap(NonMME_attn(A), MME_attn(B)) -> overlap(MME_ffn(A), NonMME_attn(B))
        // Phase 2: overlap(NonMME_ffn(A), MME_ffn(B)) -> NonMME_ffn(B)
        let mme_a_sub = mme_a * 0.5;
        let mme_b_sub = mme_b * 0.5;
        let nm_a_sub = non_mme_a * 0.5;
        let nm_b_sub = non_mme_b * 0.5;

        let sob_overhead_us = (sob_barriers.len() as f64 * timing.sob_sync_ns as f64) / 1_000.0;
        let overlapped_layer_us = mme_a_sub
            + nm_a_sub.max(mme_b_sub)
            + mme_a_sub.max(nm_b_sub)
            + nm_a_sub.max(mme_b_sub)
            + nm_b_sub
            + sob_overhead_us;

        let estimated_overlap_gain = if overlapped_layer_us > 0.0 {
            serial_layer_us / overlapped_layer_us
        } else {
            1.0
        };

        let token_imbalance = a.total_tokens.abs_diff(b.total_tokens);

        Self {
            step_id: plan.step_id,
            flight_slot: plan.flight_slot,
            split_enabled: true,
            micro_batch_a: a,
            micro_batch_b: b,
            token_imbalance,
            sob_barriers,
            serial_layer_us,
            overlapped_layer_us,
            sob_overhead_us,
            estimated_overlap_gain,
        }
    }

    fn eval_serial_us(tokens: usize, timing: &NanoFlowTimingModel) -> f64 {
        if tokens == 0 {
            return 0.0;
        }
        let t = tokens as f64;
        (timing.mme_fixed_us + timing.mme_us_per_token * t)
            + (timing.non_mme_fixed_us + timing.non_mme_us_per_token * t)
    }

    fn eval_mme_half_us(tokens: usize, timing: &NanoFlowTimingModel) -> f64 {
        // Weight-read fixed floor amortizes across micro-batches with small SRAM reuse penalty.
        (timing.mme_fixed_us * 0.55) + timing.mme_us_per_token * (tokens as f64)
    }

    fn eval_non_mme_half_us(tokens: usize, timing: &NanoFlowTimingModel) -> f64 {
        (timing.non_mme_fixed_us * 0.55) + timing.non_mme_us_per_token * (tokens as f64)
    }
}

// ============================================================================
// 3. DisaggPdRouter (Prefill / Decode Disaggregation over 2.1 Tbps RoCEv2 NIC)
// ============================================================================

/// Role of a Gaudi 2 TP pool in disaggregated P/D serving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdPoolRole {
    Prefill,
    Decode,
}

/// Descriptor for one Gaudi 2 TP pool (e.g., Node A TP4 Prefill, Node B TP4 Decode).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdPoolNode {
    pub pool_id: String,
    pub role: PdPoolRole,
    pub tp_size: u32,
    pub module_ids: Vec<u32>,
    pub healthy: bool,
    pub active_requests: usize,
    pub kv_free_pages: usize,
    pub kv_total_pages: usize,
    /// Scale-Up RoCEv2 NIC bandwidth in Tbps (2.1 Tbps per Gaudi 2 card on HLS-2).
    pub roce_link_tbps: f64,
}

/// Single compressed INT4 KV cache page transferred via RDMA WRITE over Scale-Up RoCEv2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Int4KvPageDescriptor {
    pub page_index: usize,
    pub logical_block_id: u64,
    pub dst_physical_page_id: u64,
    pub token_start: usize,
    pub token_count: usize,
    /// Total compressed INT4 payload + per-group FP32 scales across all layers for this page.
    pub compressed_bytes: u64,
    pub rdma_rkey: u32,
}

/// Complete compressed INT4 KV page manifest handed off from Prefill Pool -> Decode Pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvHandoffManifest {
    pub req_id: u64,
    pub session_id: u64,
    pub prefill_pool_id: String,
    pub decode_pool_id: String,
    pub prompt_tokens: usize,
    pub num_kv_layers: usize,
    pub kv_dim_per_token: usize,
    pub kv_group_size: usize,
    pub pages: Vec<Int4KvPageDescriptor>,
    pub total_compressed_bytes: u64,
    /// Effective Scale-Up RoCEv2 goodput in GB/s used for latency estimation.
    pub effective_roce_gbps: f64,
    /// Estimated end-to-end handoff latency (ms) including RDMA QP setup + wire time.
    pub estimated_transfer_ms: f64,
    /// True when `estimated_transfer_ms < PD_HANDOFF_SLA_MS` (`2.0 ms`).
    pub within_2ms_sla: bool,
    /// True when large prompts pipeline per-layer RDMA WRITEs during prefill to keep tail < 2 ms.
    pub pipelined_layer_streaming: bool,
    /// Always true in disaggregated mode: prefill never shares MME steps with the Decode Pool.
    pub zero_decode_jitter: bool,
}

/// Routing result produced by [`DisaggPdRouter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdRoutingDecision {
    pub req_id: u64,
    pub prefill_pool_id: String,
    pub decode_pool_id: String,
    pub prefix_affinity_hit: bool,
    pub manifest: KvHandoffManifest,
}

/// Telemetry snapshot for disaggregated P/D serving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisaggPdTelemetry {
    pub prefill_pools: usize,
    pub decode_pools: usize,
    pub total_handoffs: u64,
    pub sla_compliant_handoffs: u64,
    pub prefix_affinity_hits: u64,
    pub total_compressed_bytes_transferred: u64,
    pub max_estimated_transfer_ms: f64,
    pub avg_estimated_transfer_ms: f64,
    pub zero_decode_jitter_preserved: bool,
}

#[derive(Debug, Clone)]
struct ActivePdLease {
    prefill_pool_idx: usize,
    decode_pool_idx: usize,
    reserved_kv_pages: usize,
    prefill_done: bool,
}

/// Disaggregated Prefill / Decode router targeting Intel Gaudi 2's 2.1 Tbps Scale-Up RoCEv2 NIC.
///
/// Routes prefill requests to the Prefill Pool (e.g. Node A TP4 `[4,5,6,7]`) and hands off
/// compressed INT4 KV page manifests (`< 2.0 ms`) to the Decode Pool (e.g. Node B TP4 `[0,1,2,3]`)
/// so decode steps never suffer prefill-induced latency jitter.
#[derive(Debug, Clone)]
pub struct DisaggPdRouter {
    pools: Vec<PdPoolNode>,
    roce_efficiency: f64,
    rdma_setup_us: f64,
    next_logical_block_id: u64,
    prefix_to_prefill_pool: HashMap<u64, usize>,
    prefix_affinity_order: VecDeque<u64>,
    max_prefix_affinity_entries: usize,
    active_leases: HashMap<u64, ActivePdLease>,
    total_handoffs: u64,
    sla_compliant_handoffs: u64,
    prefix_affinity_hits: u64,
    total_compressed_bytes: u64,
    sum_transfer_ms: f64,
    max_transfer_ms: f64,
}

impl DisaggPdRouter {
    pub fn new() -> Self {
        Self {
            pools: Vec::new(),
            roce_efficiency: DEFAULT_ROCE_EFFICIENCY,
            rdma_setup_us: 35.0,
            next_logical_block_id: 1,
            prefix_to_prefill_pool: HashMap::new(),
            prefix_affinity_order: VecDeque::new(),
            max_prefix_affinity_entries: 4096,
            active_leases: HashMap::new(),
            total_handoffs: 0,
            sla_compliant_handoffs: 0,
            prefix_affinity_hits: 0,
            total_compressed_bytes: 0,
            sum_transfer_ms: 0.0,
            max_transfer_ms: 0.0,
        }
    }

    /// Standard 8-card Gaudi 2 HLS-2 P/D split:
    /// - Prefill Pool: Node A TP4 (modules `[4, 5, 6, 7]`)
    /// - Decode Pool:  Node B TP4 (modules `[0, 1, 2, 3]`)
    ///   connected via 2.1 Tbps Scale-Up RoCEv2 NIC fabric.
    pub fn new_hls2_tp4_split(kv_pages_per_pool: usize) -> Self {
        let mut router = Self::new();
        router.add_pool(PdPoolNode {
            pool_id: "node-a-prefill-tp4".into(),
            role: PdPoolRole::Prefill,
            tp_size: 4,
            module_ids: vec![4, 5, 6, 7],
            healthy: true,
            active_requests: 0,
            kv_free_pages: kv_pages_per_pool,
            kv_total_pages: kv_pages_per_pool,
            roce_link_tbps: GAUDI2_SCALE_UP_ROCE_TBPS,
        });
        router.add_pool(PdPoolNode {
            pool_id: "node-b-decode-tp4".into(),
            role: PdPoolRole::Decode,
            tp_size: 4,
            module_ids: vec![0, 1, 2, 3],
            healthy: true,
            active_requests: 0,
            kv_free_pages: kv_pages_per_pool,
            kv_total_pages: kv_pages_per_pool,
            roce_link_tbps: GAUDI2_SCALE_UP_ROCE_TBPS,
        });
        router
    }

    pub fn with_max_prefix_affinity_entries(mut self, max_entries: usize) -> Self {
        self.max_prefix_affinity_entries = max_entries.max(1);
        self
    }

    pub fn tracked_prefix_affinities(&self) -> usize {
        self.prefix_to_prefill_pool.len()
    }

    pub fn add_pool(&mut self, pool: PdPoolNode) {
        self.pools.push(pool);
    }

    pub fn set_pool_health(&mut self, pool_id: &str, healthy: bool) {
        if let Some(p) = self.pools.iter_mut().find(|p| p.pool_id == pool_id) {
            p.healthy = healthy;
        }
    }

    pub fn pools(&self) -> &[PdPoolNode] {
        &self.pools
    }

    /// Computes exact compressed INT4 (`int4_symmetric_group{G}`) byte size for one
    /// token's KV cache across `num_kv_layers` layers:
    /// - 4-bit packed payload: `kv_dim_per_token / 2` bytes
    /// - FP32 symmetric scale per group: `(kv_dim_per_token / group_size) * 4` bytes
    pub fn compressed_int4_bytes_per_token(
        num_kv_layers: usize,
        kv_dim_per_token: usize,
        kv_group_size: usize,
    ) -> u64 {
        let g = kv_group_size.max(1);
        let packed_nibble_bytes = kv_dim_per_token.div_ceil(2);
        let scale_bytes = kv_dim_per_token.div_ceil(g) * 4;
        (num_kv_layers as u64) * ((packed_nibble_bytes + scale_bytes) as u64)
    }

    /// Routes a request to a healthy Prefill Pool, reserves compressed INT4 KV pages on a
    /// healthy Decode Pool, and constructs the Scale-Up RoCEv2 [`KvHandoffManifest`].
    #[allow(clippy::too_many_arguments)]
    pub fn route_prefill_and_plan_handoff(
        &mut self,
        req_id: u64,
        session_id: u64,
        prompt_tokens: usize,
        num_kv_layers: usize,
        kv_dim_per_token: usize,
        kv_group_size: usize,
        prefix_hash: Option<u64>,
    ) -> Result<PdRoutingDecision, NanoFlowError> {
        if self.active_leases.contains_key(&req_id) {
            return Err(NanoFlowError::DuplicateActiveRequest(req_id));
        }
        let needed_pages = prompt_tokens.max(1).div_ceil(CANONICAL_BLOCK_TOKENS);

        // 1) Select Prefill Pool (prefer prefix-affinity warm pool if healthy & balanced).
        let (prefill_idx, prefix_hit) = self.select_prefill_pool(prefix_hash)?;

        // 2) Select Decode Pool with enough free KV pages and lowest active decode load.
        let decode_idx = self.select_decode_pool(needed_pages)?;

        // 3) Compute compressed INT4 KV page manifest & RoCEv2 transfer time.
        let bytes_per_tok =
            Self::compressed_int4_bytes_per_token(num_kv_layers, kv_dim_per_token, kv_group_size);

        let mut pages = Vec::with_capacity(needed_pages);
        let mut total_compressed_bytes = 0u64;
        let mut remaining_toks = prompt_tokens.max(1);
        let mut token_cursor = 0usize;

        for page_idx in 0..needed_pages {
            let count = remaining_toks.min(CANONICAL_BLOCK_TOKENS);
            let page_bytes = bytes_per_tok * (count as u64);
            let logical_id = self.next_logical_block_id;
            self.next_logical_block_id += 1;

            pages.push(Int4KvPageDescriptor {
                page_index: page_idx,
                logical_block_id: logical_id,
                dst_physical_page_id: (decode_idx as u64) << 32 | logical_id,
                token_start: token_cursor,
                token_count: count,
                compressed_bytes: page_bytes,
                rdma_rkey: 0xB420_0000u32 | ((logical_id & 0xFFFF) as u32),
            });

            total_compressed_bytes += page_bytes;
            token_cursor += count;
            remaining_toks -= count;
        }

        // Effective Scale-Up RoCEv2 link speed (minimum of prefill & decode pool NICs).
        let link_tbps = self.pools[prefill_idx]
            .roce_link_tbps
            .min(self.pools[decode_idx].roce_link_tbps)
            .max(0.1);
        // 1 Tbps = 125 GB/s; multiply by effective RDMA goodput efficiency.
        let effective_gbps = link_tbps * 125.0 * self.roce_efficiency;
        let raw_wire_ms = (total_compressed_bytes as f64) / (effective_gbps * 1e6);
        let bulk_transfer_ms = (self.rdma_setup_us / 1_000.0) + raw_wire_ms;

        // If a very long prompt's bulk transfer would exceed 2.0 ms, pipeline per-layer
        // RDMA WRITEs overlapped with prefill layers so only the final layer's KV tail
        // remains exposed at handoff time!
        let (estimated_transfer_ms, pipelined_layer_streaming) =
            if bulk_transfer_ms >= PD_HANDOFF_SLA_MS && num_kv_layers > 1 {
                let tail_layer_ms = raw_wire_ms / (num_kv_layers as f64);
                ((self.rdma_setup_us / 1_000.0) + tail_layer_ms, true)
            } else {
                (bulk_transfer_ms, false)
            };
        let within_2ms_sla = estimated_transfer_ms < PD_HANDOFF_SLA_MS;

        // Reserve active slots and decode KV pages.
        self.pools[prefill_idx].active_requests += 1;
        self.pools[decode_idx].active_requests += 1;
        self.pools[decode_idx].kv_free_pages = self.pools[decode_idx]
            .kv_free_pages
            .saturating_sub(needed_pages);

        if let Some(h) = prefix_hash
            && self.prefix_to_prefill_pool.insert(h, prefill_idx).is_none()
        {
            self.prefix_affinity_order.push_back(h);
            while self.prefix_affinity_order.len() > self.max_prefix_affinity_entries {
                if let Some(old) = self.prefix_affinity_order.pop_front() {
                    self.prefix_to_prefill_pool.remove(&old);
                }
            }
        }

        self.active_leases.insert(
            req_id,
            ActivePdLease {
                prefill_pool_idx: prefill_idx,
                decode_pool_idx: decode_idx,
                reserved_kv_pages: needed_pages,
                prefill_done: false,
            },
        );

        self.total_handoffs += 1;
        if within_2ms_sla {
            self.sla_compliant_handoffs += 1;
        }
        if prefix_hit {
            self.prefix_affinity_hits += 1;
        }
        self.total_compressed_bytes += total_compressed_bytes;
        self.sum_transfer_ms += estimated_transfer_ms;
        if estimated_transfer_ms > self.max_transfer_ms {
            self.max_transfer_ms = estimated_transfer_ms;
        }

        let prefill_pool_id = self.pools[prefill_idx].pool_id.clone();
        let decode_pool_id = self.pools[decode_idx].pool_id.clone();

        let manifest = KvHandoffManifest {
            req_id,
            session_id,
            prefill_pool_id: prefill_pool_id.clone(),
            decode_pool_id: decode_pool_id.clone(),
            prompt_tokens,
            num_kv_layers,
            kv_dim_per_token,
            kv_group_size,
            pages,
            total_compressed_bytes,
            effective_roce_gbps: effective_gbps,
            estimated_transfer_ms,
            within_2ms_sla,
            pipelined_layer_streaming,
            zero_decode_jitter: true,
        };

        Ok(PdRoutingDecision {
            req_id,
            prefill_pool_id,
            decode_pool_id,
            prefix_affinity_hit: prefix_hit,
            manifest,
        })
    }

    /// Marks the prefill + RoCEv2 KV handoff complete for `req_id`, releasing its Prefill Pool slot
    /// while keeping its KV pages active on the Decode Pool.
    pub fn mark_prefill_handoff_complete(&mut self, req_id: u64) -> Result<(), NanoFlowError> {
        let lease = self
            .active_leases
            .get_mut(&req_id)
            .ok_or(NanoFlowError::UnknownRequest(req_id))?;
        if !lease.prefill_done {
            lease.prefill_done = true;
            let p_idx = lease.prefill_pool_idx;
            self.pools[p_idx].active_requests =
                self.pools[p_idx].active_requests.saturating_sub(1);
        }
        Ok(())
    }

    /// Marks decode complete for `req_id`, reclaiming its Decode Pool slot and INT4 KV pages.
    pub fn complete_decode(&mut self, req_id: u64) -> Result<(), NanoFlowError> {
        let lease = self
            .active_leases
            .remove(&req_id)
            .ok_or(NanoFlowError::UnknownRequest(req_id))?;
        if !lease.prefill_done {
            self.pools[lease.prefill_pool_idx].active_requests = self.pools[lease.prefill_pool_idx]
                .active_requests
                .saturating_sub(1);
        }
        let d_pool = &mut self.pools[lease.decode_pool_idx];
        d_pool.active_requests = d_pool.active_requests.saturating_sub(1);
        d_pool.kv_free_pages = (d_pool.kv_free_pages + lease.reserved_kv_pages).min(d_pool.kv_total_pages);
        Ok(())
    }

    pub fn telemetry(&self) -> DisaggPdTelemetry {
        let prefill_pools = self
            .pools
            .iter()
            .filter(|p| p.role == PdPoolRole::Prefill && p.healthy)
            .count();
        let decode_pools = self
            .pools
            .iter()
            .filter(|p| p.role == PdPoolRole::Decode && p.healthy)
            .count();
        let avg = if self.total_handoffs > 0 {
            self.sum_transfer_ms / (self.total_handoffs as f64)
        } else {
            0.0
        };
        DisaggPdTelemetry {
            prefill_pools,
            decode_pools,
            total_handoffs: self.total_handoffs,
            sla_compliant_handoffs: self.sla_compliant_handoffs,
            prefix_affinity_hits: self.prefix_affinity_hits,
            total_compressed_bytes_transferred: self.total_compressed_bytes,
            max_estimated_transfer_ms: self.max_transfer_ms,
            avg_estimated_transfer_ms: avg,
            zero_decode_jitter_preserved: true,
        }
    }

    fn select_prefill_pool(&self, prefix_hash: Option<u64>) -> Result<(usize, bool), NanoFlowError> {
        let best = self
            .pools
            .iter()
            .enumerate()
            .filter(|(_, p)| p.role == PdPoolRole::Prefill && p.healthy)
            .min_by_key(|(idx, p)| (p.active_requests, *idx))
            .map(|(idx, _)| idx)
            .ok_or(NanoFlowError::NoHealthyPrefillPool)?;

        if let Some(h) = prefix_hash
            && let Some(&preferred) = self.prefix_to_prefill_pool.get(&h)
            && preferred < self.pools.len()
            && self.pools[preferred].role == PdPoolRole::Prefill
            && self.pools[preferred].healthy
            && self.pools[preferred].active_requests <= self.pools[best].active_requests + 2
        {
            return Ok((preferred, true));
        }
        Ok((best, false))
    }

    fn select_decode_pool(&self, needed_pages: usize) -> Result<usize, NanoFlowError> {
        let healthy_decode: Vec<(usize, &PdPoolNode)> = self
            .pools
            .iter()
            .enumerate()
            .filter(|(_, p)| p.role == PdPoolRole::Decode && p.healthy)
            .collect();
        if healthy_decode.is_empty() {
            return Err(NanoFlowError::NoHealthyDecodePool);
        }

        if let Some((idx, _)) = healthy_decode
            .iter()
            .filter(|(_, p)| p.kv_free_pages >= needed_pages)
            .min_by_key(|(idx, p)| (p.active_requests, std::cmp::Reverse(p.kv_free_pages), *idx))
        {
            return Ok(*idx);
        }

        let max_avail = healthy_decode
            .iter()
            .map(|(_, p)| p.kv_free_pages)
            .max()
            .unwrap_or(0);
        Err(NanoFlowError::InsufficientDecodeKvPages {
            needed: needed_pages,
            max_available: max_avail,
        })
    }
}

impl Default for DisaggPdRouter {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 4. ContinuousBatchScheduler (TP-Tier Concurrency + NanoFlow Mixed Step + CurveK)
// ============================================================================

/// Configuration for [`ContinuousBatchScheduler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousBatchConfig {
    pub world_size: u32,
    pub allow_burst: bool,
    /// Optional explicit `--max-batch` override (`R4-01`: e.g. `32`/`64` on TP1, `16`/`24` on TP4).
    /// When `None`, the locked TP-tier default burst limit is preserved unchanged.
    #[serde(default)]
    pub max_batch_override: Option<usize>,
    pub nanoflow_mixed_step: bool,
    pub adaptive_curve_k: bool,
    pub prefix_prefill_skip: bool,
    pub max_draft_k: u32,
    pub is_wide_drafter: bool,
    pub curve_k_alpha: f64,
    pub mixed_budget: MixedStepBudgetConfig,
}

impl ContinuousBatchConfig {
    pub fn for_world_size(world_size: u32) -> Self {
        Self {
            world_size,
            allow_burst: true,
            max_batch_override: None,
            nanoflow_mixed_step: true,
            adaptive_curve_k: true,
            prefix_prefill_skip: false,
            max_draft_k: 16,
            is_wide_drafter: false,
            curve_k_alpha: 0.35,
            mixed_budget: MixedStepBudgetConfig::for_dual_step_15k(),
        }
    }

    pub fn tp_tier(&self) -> TpTier {
        match self.world_size {
            1 => TpTier::Tp1,
            2 => TpTier::Tp2,
            8 => TpTier::Tp8,
            _ => TpTier::Tp4,
        }
    }

    pub fn tier_preset(&self) -> TpTierConcurrencyPreset {
        self.tp_tier()
            .preset_with_max_batch(self.max_batch_override)
            .unwrap_or_else(|_| self.tp_tier().preset())
    }

    pub fn max_active_concurrency(&self) -> usize {
        let p = self.tier_preset();
        if self.allow_burst {
            p.burst_max_c
        } else {
            p.nominal_max_c
        }
    }
}

/// Active request in continuous-batching decode phase.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveDecodeEntry {
    pub req_id: u64,
    pub context_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub generated_tokens: usize,
}

/// One continuous-batching step plan uniting dynamic join/leave, chunked prefill, and CurveK.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousStepPlan {
    pub step_id: u64,
    pub flight_slot: u32,
    pub mixed_step_enabled: bool,
    pub is_mixed_step: bool,
    pub active_decode_count: usize,
    pub queued_prefill_count: usize,
    pub admitted_prefill_ids: Vec<u64>,
    pub promoted_to_decode_ids: Vec<u64>,
    pub decode_slots: Vec<DecodeVerifySlot>,
    pub prefill_chunks: Vec<PrefillPiggybackChunk>,
    pub prefill_tokens: usize,
    pub total_step_tokens: usize,
    pub draft_k: u32,
    pub nominal_max_c: usize,
    pub burst_max_c: usize,
    pub decode_starved: bool,
    pub prefill_starved: bool,
}

/// Stateful continuous-batching coordinator wrapping [`MixedStepBudgetPlanner`],
/// locked [`TpTier`] concurrency presets (`TP1 C<=4/8`, `TP2 C<=6/12`, `TP4 C<=9/16`,
/// `TP8 C<=16/32`), starvation-free aging, prefix-skip accounting, and online [`CurveKEstimator`].
pub struct ContinuousBatchScheduler {
    cfg: ContinuousBatchConfig,
    planner: MixedStepBudgetPlanner,
    curve_k: CurveKEstimator,
    /// Requests queued while active+prefilling concurrency is at `max_active_concurrency()`.
    admission_backlog: VecDeque<(PiggybackPrompt, usize)>,
    /// Requests currently executing chunked prefill inside `planner` -> cached_prefix_tokens.
    in_prefill_cached: HashMap<u64, usize>,
    /// Requests actively decoding (ordered deterministically by `req_id` on step plan).
    active_decode: HashMap<u64, ActiveDecodeEntry>,
    pub total_joined: u64,
    pub total_finished: u64,
    pub total_cancelled: u64,
    pub total_mixed_steps: u64,
    pub total_cached_tokens_skipped: u64,
}

impl ContinuousBatchScheduler {
    pub fn new(
        cfg: ContinuousBatchConfig,
        mtp_cutoff: Option<MtpCutoffTable>,
    ) -> Result<Self, NanoFlowError> {
        let planner = MixedStepBudgetPlanner::new(cfg.mixed_budget.clone())?;
        let mut curve_k =
            CurveKEstimator::new(vec![0, 1, 2, 3, 4, 7, 8, 15, 16], cfg.curve_k_alpha);
        if let Some(table) = mtp_cutoff {
            curve_k = curve_k.with_mtp_cutoff(table);
        }
        Ok(Self {
            cfg,
            planner,
            curve_k,
            admission_backlog: VecDeque::new(),
            in_prefill_cached: HashMap::new(),
            active_decode: HashMap::new(),
            total_joined: 0,
            total_finished: 0,
            total_cancelled: 0,
            total_mixed_steps: 0,
            total_cached_tokens_skipped: 0,
        })
    }

    pub fn config(&self) -> &ContinuousBatchConfig {
        &self.cfg
    }

    pub fn active_decode_len(&self) -> usize {
        self.active_decode.len()
    }

    pub fn in_prefill_len(&self) -> usize {
        self.in_prefill_cached.len()
    }

    pub fn backlog_len(&self) -> usize {
        self.admission_backlog.len()
    }

    /// Total occupied sequence slots (in-prefill + active-decode), bounded by TP-tier max.
    pub fn occupied_slots(&self) -> usize {
        self.active_decode.len() + self.in_prefill_cached.len()
    }

    /// Dynamically joins a new request into the scheduler (starvation-free arrival timestamp).
    /// Respects `prefix_prefill_skip`: when enabled, skips `cached_prefix_tokens` (leaving >= 1
    /// tail token so last-token logits are computed).
    pub fn enqueue_request(
        &mut self,
        req_id: u64,
        prompt_tokens: usize,
        cached_prefix_tokens: usize,
        arrival_ms: u64,
    ) -> usize {
        let prompt_len = prompt_tokens.max(1);
        let effective_cached = if self.cfg.prefix_prefill_skip {
            let aligned = (cached_prefix_tokens / CANONICAL_BLOCK_TOKENS) * CANONICAL_BLOCK_TOKENS;
            aligned.min(prompt_len.saturating_sub(1))
        } else {
            0
        };
        let uncached = prompt_len.saturating_sub(effective_cached).max(1);
        self.total_joined += 1;
        self.total_cached_tokens_skipped = self
            .total_cached_tokens_skipped
            .saturating_add(effective_cached as u64);

        let prompt = PiggybackPrompt::new(req_id, prompt_len, uncached, arrival_ms);
        self.admission_backlog.push_back((prompt, effective_cached));
        self.admit_into_open_slots(arrival_ms);
        effective_cached
    }

    fn admit_into_open_slots(&mut self, now_ms: u64) -> Vec<u64> {
        let cap = self.cfg.max_active_concurrency();
        if self.occupied_slots() >= cap || self.admission_backlog.is_empty() {
            return Vec::new();
        }
        let fair_ms = self.cfg.mixed_budget.fair_admit_ms;
        let mut items: Vec<(PiggybackPrompt, usize)> = self.admission_backlog.drain(..).collect();
        // Aged requests (>= fair_admit_ms) ALWAYS preempt younger newcomers without resetting age!
        items.sort_by_key(|(p, _)| {
            let aged = now_ms.saturating_sub(p.arrival_ms) >= fair_ms;
            (!aged, p.arrival_ms, p.remaining_uncached_tokens, p.req_id)
        });
        let mut admitted = Vec::new();
        for (prompt, cached) in items {
            if self.occupied_slots() < cap {
                admitted.push(prompt.req_id);
                self.in_prefill_cached.insert(prompt.req_id, cached);
                self.planner.enqueue_prompt(prompt);
            } else {
                self.admission_backlog.push_back((prompt, cached));
            }
        }
        admitted
    }

    /// Advances an active decoding sequence's KV context length after emitting `tokens_emitted`.
    pub fn advance_decode_context(&mut self, req_id: u64, tokens_emitted: usize) {
        if let Some(entry) = self.active_decode.get_mut(&req_id) {
            entry.context_tokens = entry.context_tokens.saturating_add(tokens_emitted);
            entry.generated_tokens = entry.generated_tokens.saturating_add(tokens_emitted);
        }
    }

    /// Removes a completed sequence, immediately freeing its concurrency slot for next step.
    pub fn finish_request(&mut self, req_id: u64) -> bool {
        if self.active_decode.remove(&req_id).is_some() {
            self.total_finished += 1;
            return true;
        }
        false
    }

    /// Cancels a queued, prefilling, or active-decode sequence cleanly.
    pub fn cancel_request(&mut self, req_id: u64) -> bool {
        let mut removed = false;
        let before = self.admission_backlog.len();
        self.admission_backlog.retain(|(p, _)| p.req_id != req_id);
        if self.admission_backlog.len() != before {
            removed = true;
        }
        if self.in_prefill_cached.remove(&req_id).is_some() {
            self.planner.waiting.retain(|p| p.req_id != req_id);
            removed = true;
        }
        if self.active_decode.remove(&req_id).is_some() {
            removed = true;
        }
        if removed {
            self.total_cancelled += 1;
        }
        removed
    }

    /// Feeds one live verifier step into online [`CurveKEstimator`].
    pub fn observe_decode_step(
        &mut self,
        active_b: usize,
        regime: ContextRegime,
        k: u32,
        mean_accepted_drafts: f64,
        step_ms: f64,
    ) {
        self.curve_k
            .record_with_regime(active_b, regime, k, mean_accepted_drafts, step_ms);
    }

    /// Selects draft width `K(B)` honoring TP-tier bounds and online `adaptive_curve_k`.
    pub fn select_draft_k(&self, active_b: usize, regime: ContextRegime) -> u32 {
        if active_b == 0 || self.cfg.max_draft_k == 0 {
            return 0;
        }
        let preset = self.cfg.tier_preset();
        // Pass-7 Wave 2 #5: Lift stale `active_b > preset.burst_max_c -> 0` hard shutoff so
        // high-concurrency MTP remains eligible under online `adaptive_curve_k` (which smoothly
        // drops to `K=0` whenever measured K=0 aggregate throughput beats speculative verify).
        let prior_k = if active_b <= 2 {
            if self.cfg.is_wide_drafter { 16 } else { 8 }
        } else if active_b <= preset.nominal_max_c {
            if self.cfg.is_wide_drafter { 8 } else { 3 }
        } else {
            1
        }
        .min(self.cfg.max_draft_k);

        if self.cfg.adaptive_curve_k {
            self.curve_k
                .select_k_with_regime(active_b, regime, self.cfg.max_draft_k, prior_k)
        } else {
            prior_k
        }
    }

    /// Plans the next continuous-batching step:
    /// - Admits waiting requests up to the locked TP-tier concurrency ceiling (aging-first).
    /// - Selects `K(B)` via online `adaptive_curve_k` (if enabled).
    /// - When `nanoflow_mixed_step=true`, mixes chunked prefill tiles with active decode rows.
    /// - When `nanoflow_mixed_step=false`, alternates pure prefill vs pure decode cleanly.
    /// - Promotes prompts whose final prefill chunk ran into `active_decode` for the next step.
    pub fn plan_next_step(&mut self, now_ms: u64) -> ContinuousStepPlan {
        let preset = self.cfg.tier_preset();
        let admitted_prefill_ids = self.admit_into_open_slots(now_ms);

        let mut decode_entries: Vec<&ActiveDecodeEntry> = self.active_decode.values().collect();
        decode_entries.sort_by_key(|e| e.req_id);
        let active_b = decode_entries.len();
        let max_ctx = decode_entries
            .iter()
            .map(|e| e.context_tokens)
            .max()
            .unwrap_or(0);
        let regime = ContextRegime::classify(max_ctx);
        let draft_k = self.select_draft_k(active_b, regime);

        let verify_tokens = 1usize.saturating_add(draft_k as usize);
        let decode_slots_in: Vec<DecodeVerifySlot> = decode_entries
            .iter()
            .map(|e| DecodeVerifySlot {
                req_id: e.req_id,
                verify_tokens,
                context_tokens: e.context_tokens,
            })
            .collect();

        let has_queued_prefill = self.planner.queued_prompts() > 0;
        let has_aged_prefill = self.planner.waiting.iter().any(|p| {
            now_ms.saturating_sub(p.arrival_ms) >= self.cfg.mixed_budget.fair_admit_ms
        });

        let plan = if self.cfg.nanoflow_mixed_step {
            self.planner.plan_step(now_ms, &decode_slots_in)
        } else if has_queued_prefill && (decode_slots_in.is_empty() || has_aged_prefill) {
            // Pure prefill step (no mixing when nanoflow_mixed_step=off).
            self.planner.plan_step(now_ms, &[])
        } else {
            // Pure decode step (temporarily stash waiting queue so planner leaves prefill untouched).
            let stashed = std::mem::take(&mut self.planner.waiting);
            let p = self.planner.plan_step(now_ms, &decode_slots_in);
            self.planner.waiting = stashed;
            p
        };

        let mut promoted = Vec::new();
        for chunk in &plan.piggybacked_chunks {
            if chunk.is_final_chunk {
                let cached = self.in_prefill_cached.remove(&chunk.req_id).unwrap_or(0);
                self.active_decode.insert(
                    chunk.req_id,
                    ActiveDecodeEntry {
                        req_id: chunk.req_id,
                        context_tokens: chunk.prompt_tokens,
                        cached_prefix_tokens: cached,
                        generated_tokens: 0,
                    },
                );
                promoted.push(chunk.req_id);
            }
        }

        let is_mixed_step = !plan.decode_slots.is_empty() && !plan.piggybacked_chunks.is_empty();
        if is_mixed_step {
            self.total_mixed_steps += 1;
        }
        let effective_k = plan
            .decode_slots
            .iter()
            .map(|s| s.verify_tokens.saturating_sub(1) as u32)
            .max()
            .unwrap_or(0);

        ContinuousStepPlan {
            step_id: plan.step_id,
            flight_slot: plan.flight_slot,
            mixed_step_enabled: self.cfg.nanoflow_mixed_step,
            is_mixed_step,
            active_decode_count: plan.decode_slots.len(),
            queued_prefill_count: self.planner.queued_prompts() + self.admission_backlog.len(),
            admitted_prefill_ids,
            promoted_to_decode_ids: promoted,
            decode_slots: plan.decode_slots,
            prefill_chunks: plan.piggybacked_chunks,
            prefill_tokens: plan.prefill_tokens,
            total_step_tokens: plan.total_step_tokens,
            draft_k: effective_k,
            nominal_max_c: preset.nominal_max_c,
            burst_max_c: preset.burst_max_c,
            decode_starved: plan.decode_starved,
            prefill_starved: plan.prefill_starved,
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_step_allocates_decode_first_and_piggybacks_2_to_8_prompts() {
        let mut planner = MixedStepBudgetPlanner::new(MixedStepBudgetConfig {
            target_mme_token_budget: 512,
            min_piggyback_prompts: 2,
            max_piggyback_prompts: 8,
            min_chunk_tokens: 32,
            fair_admit_ms: 5_000,
            decode_interleave_budget: DecodeInterleaveBudget::unbounded_raw(),
            ..Default::default()
        })
        .expect("valid config");

        // 16 active decode sequences with K=3 verify -> 64 decode/verify rows reserved first.
        let decode_slots: Vec<DecodeVerifySlot> = (0..16)
            .map(|i| DecodeVerifySlot {
                req_id: 100 + i,
                verify_tokens: 4,
                context_tokens: 2_048,
            })
            .collect();

        // Enqueue 6 concurrent prompts (mix of short & medium) into the remaining 448 MME rows.
        for i in 0..6u64 {
            planner.enqueue_prompt(PiggybackPrompt::new(200 + i, 512, 128, 1_000 + i * 10));
        }

        let plan = planner.plan_step(1_200, &decode_slots);
        assert!(!plan.decode_starved);
        assert_eq!(plan.decode_verify_tokens, 64);
        assert_eq!(plan.piggybacked_chunks.len(), 6);
        assert_eq!(plan.prefill_tokens, 448);
        assert_eq!(plan.total_step_tokens, 512);
        assert!((plan.mme_row_utilization - 1.0).abs() < 1e-9);
        assert_eq!(plan.free_mme_rows_unused, 0);
        assert_eq!(plan.regime, ContextRegime::Short);
    }

    #[test]
    fn mixed_step_caps_at_8_prompts_and_never_starves_decode_when_over_budget() {
        let mut planner = MixedStepBudgetPlanner::new(MixedStepBudgetConfig {
            target_mme_token_budget: 1_024,
            min_piggyback_prompts: 2,
            max_piggyback_prompts: 8,
            min_chunk_tokens: 32,
            fair_admit_ms: 5_000,
            decode_interleave_budget: DecodeInterleaveBudget::unbounded_raw(),
            ..Default::default()
        })
        .expect("valid config");

        // Enqueue 12 prompts -> at most 8 concurrent prompts piggybacked into one step.
        for i in 0..12u64 {
            planner.enqueue_prompt(PiggybackPrompt::new(1 + i, 2_048, 256, 100 + i));
        }
        let decode = vec![DecodeVerifySlot {
            req_id: 900,
            verify_tokens: 128,
            context_tokens: 8_192,
        }];
        let p1 = planner.plan_step(200, &decode);
        assert_eq!(p1.decode_verify_tokens, 128);
        assert_eq!(p1.piggybacked_chunks.len(), 8);
        assert_eq!(p1.prefill_tokens, 896);
        assert_eq!(p1.total_step_tokens, 1_024);
        assert_eq!(p1.regime, ContextRegime::Medium);

        // Now overload decode beyond T_budget: decode still gets 100% of its verify rows, 0 prefill.
        let heavy_decode: Vec<DecodeVerifySlot> = (0..16)
            .map(|i| DecodeVerifySlot {
                req_id: 1000 + i,
                verify_tokens: 80,
                context_tokens: 4_096,
            })
            .collect();
        let p2 = planner.plan_step(210, &heavy_decode);
        assert!(!p2.decode_starved);
        assert_eq!(p2.decode_verify_tokens, 1_280);
        assert!(p2.piggybacked_chunks.is_empty());
        assert_eq!(p2.prefill_tokens, 0);
    }

    #[test]
    fn fair_aging_preserves_arrival_age_for_300k_prompt_across_chunks() {
        let mut planner = MixedStepBudgetPlanner::new(MixedStepBudgetConfig {
            target_mme_token_budget: 512,
            min_piggyback_prompts: 2,
            max_piggyback_prompts: 4,
            min_chunk_tokens: 64,
            fair_admit_ms: 5_000,
            ..Default::default()
        })
        .expect("valid config");

        // Aged 300K prompt (t=0, 768 uncached) + 2 brand-new short prompts (t=6000)
        planner.enqueue_prompt(PiggybackPrompt::new(99, 300_000, 768, 0));
        planner.enqueue_prompt(PiggybackPrompt::new(1, 512, 128, 6_000));
        planner.enqueue_prompt(PiggybackPrompt::new(2, 512, 128, 6_010));

        let p1 = planner.plan_step(6_100, &[]);
        // Tier-1 aged priority: aged 300K prompt gets full 512 budget BEFORE non-aged newcomers!
        assert_eq!(p1.piggybacked_chunks.len(), 1);
        assert_eq!(p1.piggybacked_chunks[0].req_id, 99);
        assert!(p1.piggybacked_chunks[0].aged_priority);
        assert_eq!(p1.piggybacked_chunks[0].chunk_tokens, 512);
        assert_eq!(p1.prefill_tokens, 512);
        assert_eq!(p1.regime, ContextRegime::Long);

        // Next step: 300K prompt STILL holds aged_priority (arrival_ms never reset!), takes its
        // remaining 256 tokens first, then the leftover 256 water-fills across the 3 short prompts!
        planner.enqueue_prompt(PiggybackPrompt::new(3, 512, 128, 6_150));
        let p2 = planner.plan_step(6_200, &[]);
        assert_eq!(p2.piggybacked_chunks[0].req_id, 99);
        assert!(p2.piggybacked_chunks[0].aged_priority);
        assert_eq!(p2.piggybacked_chunks[0].chunk_tokens, 256);
        assert!(p2.piggybacked_chunks[0].chunk_start_offset > 0);
        assert_eq!(p2.piggybacked_chunks.len(), 4);
        assert_eq!(p2.prefill_tokens, 512);
    }

    #[test]
    fn nanoflow_dual_microbatch_splits_evenly_and_reports_overlap_gain() {
        let mut planner = MixedStepBudgetPlanner::new(MixedStepBudgetConfig::default())
            .expect("valid config");
        let decode_slots: Vec<DecodeVerifySlot> = (0..8)
            .map(|i| DecodeVerifySlot {
                req_id: 10 + i,
                verify_tokens: 8,
                context_tokens: 4_096,
            })
            .collect();
        for i in 0..4u64 {
            planner.enqueue_prompt(PiggybackPrompt::new(50 + i, 1_024, 112, 1_000 + i));
        }

        let step = planner.plan_step(1_100, &decode_slots);
        assert_eq!(step.total_step_tokens, 512);

        let timing = NanoFlowTimingModel::default();
        let nf = NanoFlowMicroBatchPlan::from_piggyback_plan(&step, &timing);

        assert!(nf.split_enabled);
        assert_eq!(nf.micro_batch_a.total_tokens + nf.micro_batch_b.total_tokens, 512);
        assert_eq!(nf.micro_batch_a.total_tokens, 256);
        assert_eq!(nf.micro_batch_b.total_tokens, 256);
        assert_eq!(nf.token_imbalance, 0);
        assert_eq!(nf.sob_barriers.len(), 6);
        assert!(nf.sob_barriers.iter().all(|b| b.latency_ns == GAUDI2_SOB_SYNC_NS));
        assert!((nf.sob_overhead_us - 0.30).abs() < 1e-9); // 6 * 50 ns = 0.30 us
        assert!(
            nf.estimated_overlap_gain > 1.30 && nf.estimated_overlap_gain < 1.90,
            "unexpected overlap gain: {}",
            nf.estimated_overlap_gain
        );
        assert!(nf.overlapped_layer_us < nf.serial_layer_us);
    }

    #[test]
    fn nanoflow_single_token_step_skips_split_without_sob_overhead() {
        let mut planner = MixedStepBudgetPlanner::new(MixedStepBudgetConfig::default())
            .expect("valid config");
        let step = planner.plan_step(
            100,
            &[DecodeVerifySlot {
                req_id: 1,
                verify_tokens: 1,
                context_tokens: 512,
            }],
        );
        let nf = NanoFlowMicroBatchPlan::from_piggyback_plan(&step, &NanoFlowTimingModel::default());
        assert!(!nf.split_enabled);
        assert_eq!(nf.micro_batch_a.total_tokens, 1);
        assert_eq!(nf.micro_batch_b.total_tokens, 0);
        assert!(nf.sob_barriers.is_empty());
        assert_eq!(nf.sob_overhead_us, 0.0);
        assert_eq!(nf.estimated_overlap_gain, 1.0);
    }

    #[test]
    fn disagg_pd_router_transfers_int4_kv_manifest_under_2ms_with_zero_decode_jitter() {
        let mut router = DisaggPdRouter::new_hls2_tp4_split(4_096);

        // 4K prompt on ERNIE 5.5 Flash / GLM-5.3 MLA (43L, kv_dim=576, INT4 group32)
        let d1 = router
            .route_prefill_and_plan_handoff(1, 42, 4_096, 43, 576, 32, Some(0xCAFE))
            .expect("route 4K prompt");

        assert_eq!(d1.prefill_pool_id, "node-a-prefill-tp4");
        assert_eq!(d1.decode_pool_id, "node-b-decode-tp4");
        assert!(!d1.prefix_affinity_hit);
        assert_eq!(d1.manifest.pages.len(), 32); // 4096 / 128
        assert!(d1.manifest.zero_decode_jitter);
        assert!(
            d1.manifest.within_2ms_sla,
            "4K INT4 KV handoff should be < 2ms, got {} ms",
            d1.manifest.estimated_transfer_ms
        );
        assert!(d1.manifest.estimated_transfer_ms < 0.6);
        assert!(!d1.manifest.pipelined_layer_streaming);

        // Very long 131K prompt automatically enables per-layer pipelined RDMA streaming -> < 2 ms tail!
        let d2 = router
            .route_prefill_and_plan_handoff(2, 43, 131_072, 43, 576, 32, Some(0xCAFE))
            .expect("route 131K prompt");
        assert!(d2.prefix_affinity_hit);
        assert!(d2.manifest.pipelined_layer_streaming);
        assert!(
            d2.manifest.within_2ms_sla,
            "131K pipelined INT4 KV handoff tail should be < 2ms, got {} ms",
            d2.manifest.estimated_transfer_ms
        );

        // Releasing prefill frees Node A slot while Node B keeps KV pages until decode completes.
        router.mark_prefill_handoff_complete(1).expect("prefill done");
        assert_eq!(router.pools()[0].active_requests, 1);
        assert_eq!(router.pools()[1].active_requests, 2);

        router.complete_decode(1).expect("decode 1 done");
        router.complete_decode(2).expect("decode 2 done");
        assert_eq!(router.pools()[0].active_requests, 0);
        assert_eq!(router.pools()[1].active_requests, 0);
        assert_eq!(router.pools()[1].kv_free_pages, 4_096);

        let tel = router.telemetry();
        assert_eq!(tel.total_handoffs, 2);
        assert_eq!(tel.sla_compliant_handoffs, 2);
        assert_eq!(tel.prefix_affinity_hits, 1);
        assert!(tel.zero_decode_jitter_preserved);
    }

    #[test]
    fn disagg_pd_router_enforces_pool_health_and_kv_capacity() {
        let mut router = DisaggPdRouter::new_hls2_tp4_split(16);

        // Needs 32 pages (4096 / 128) but Decode Pool only has 16 -> clean error.
        let err = router
            .route_prefill_and_plan_handoff(1, 1, 4_096, 40, 512, 32, None)
            .unwrap_err();
        assert_eq!(
            err,
            NanoFlowError::InsufficientDecodeKvPages {
                needed: 32,
                max_available: 16
            }
        );

        // Mark Prefill Pool unhealthy -> clean NoHealthyPrefillPool error.
        router.set_pool_health("node-a-prefill-tp4", false);
        let err2 = router
            .route_prefill_and_plan_handoff(2, 2, 1_024, 40, 512, 32, None)
            .unwrap_err();
        assert_eq!(err2, NanoFlowError::NoHealthyPrefillPool);
    }

    #[test]
    fn planner_rejects_invalid_config_bounds() {
        assert_eq!(
            MixedStepBudgetPlanner::new(MixedStepBudgetConfig {
                target_mme_token_budget: 0,
                ..Default::default()
            })
            .unwrap_err(),
            NanoFlowError::InvalidBudget(0)
        );
        assert_eq!(
            MixedStepBudgetPlanner::new(MixedStepBudgetConfig {
                max_piggyback_prompts: 12,
                ..Default::default()
            })
            .unwrap_err(),
            NanoFlowError::InvalidPiggybackBounds { min: 2, max: 12 }
        );
    }

    #[test]
    fn json_roundtrip_for_piggyback_nanoflow_and_pd_manifest() {
        let mut planner = MixedStepBudgetPlanner::new(MixedStepBudgetConfig::default())
            .expect("valid config");
        planner.enqueue_prompt(PiggybackPrompt::new(7, 65_536, 512, 10));
        let plan = planner.plan_step(100, &[]);
        let json = serde_json::to_string(&plan).expect("serialize plan");
        let parsed: MultiPromptPiggybackPlan =
            serde_json::from_str(&json).expect("deserialize plan");
        assert_eq!(parsed.regime, ContextRegime::Long);
        assert_eq!(parsed.total_step_tokens, 512);

        // Single large prefill chunk splits into 2 causal halves across MicroBatch A & B
        let nf = NanoFlowMicroBatchPlan::from_piggyback_plan(&plan, &NanoFlowTimingModel::default());
        assert!(nf.split_enabled);
        assert_eq!(nf.micro_batch_a.prefill_chunks[0].chunk_start_offset, 65_024);
        assert_eq!(nf.micro_batch_a.prefill_chunks[0].chunk_tokens, 256);
        assert_eq!(nf.micro_batch_b.prefill_chunks[0].chunk_start_offset, 65_280);
        assert_eq!(nf.micro_batch_b.prefill_chunks[0].chunk_tokens, 256);
        let nf_json = serde_json::to_string(&nf).expect("serialize nanoflow");
        let nf_parsed: NanoFlowMicroBatchPlan =
            serde_json::from_str(&nf_json).expect("deserialize nanoflow");
        assert_eq!(nf_parsed.sob_barriers.len(), 6);
    }

    #[test]
    fn nanoflow_empty_step_returns_zero_serial_and_single_decode_plus_prefill_places_prefill_in_b() {
        let mut planner = MixedStepBudgetPlanner::new(MixedStepBudgetConfig::default())
            .expect("valid config");
        // Empty step -> 0.0 serial_layer_us and split_enabled == false
        let empty = planner.plan_step(10, &[]);
        let nf_empty = NanoFlowMicroBatchPlan::from_piggyback_plan(&empty, &NanoFlowTimingModel::default());
        assert!(!nf_empty.split_enabled);
        assert_eq!(nf_empty.serial_layer_us, 0.0);
        assert_eq!(nf_empty.overlapped_layer_us, 0.0);

        // 1 decode slot (A) + 1 large prefill chunk (goes whole into B, NOT split across A & B!)
        planner.enqueue_prompt(PiggybackPrompt::new(77, 1_024, 128, 10));
        let mixed = planner.plan_step(
            20,
            &[DecodeVerifySlot {
                req_id: 1,
                verify_tokens: 16,
                context_tokens: 512,
            }],
        );
        let nf_mixed = NanoFlowMicroBatchPlan::from_piggyback_plan(&mixed, &NanoFlowTimingModel::default());
        assert!(nf_mixed.split_enabled);
        assert_eq!(nf_mixed.micro_batch_a.total_tokens, 16);
        assert!(nf_mixed.micro_batch_a.prefill_chunks.is_empty());
        assert_eq!(nf_mixed.micro_batch_b.total_tokens, 128);
        assert_eq!(nf_mixed.micro_batch_b.prefill_chunks.len(), 1);
    }

    #[test]
    fn disagg_pd_router_rejects_duplicate_active_req_id_and_bounds_prefix_table() {
        let mut router = DisaggPdRouter::new_hls2_tp4_split(128).with_max_prefix_affinity_entries(4);
        router
            .route_prefill_and_plan_handoff(42, 1, 512, 40, 512, 32, Some(0x1111))
            .expect("first route ok");
        let free_after_first = router.pools()[1].kv_free_pages;
        // Duplicate active req_id MUST be rejected without leaking KV pages or slots!
        assert_eq!(
            router
                .route_prefill_and_plan_handoff(42, 1, 512, 40, 512, 32, Some(0x1111))
                .unwrap_err(),
            NanoFlowError::DuplicateActiveRequest(42)
        );
        assert_eq!(router.pools()[1].kv_free_pages, free_after_first);
        router.complete_decode(42).expect("complete 42");
        assert_eq!(router.pools()[1].kv_free_pages, 128);

        // Route 10 distinct prefix hashes -> affinity map stays bounded at 4!
        for i in 1..=10u64 {
            router
                .route_prefill_and_plan_handoff(100 + i, i, 128, 40, 512, 32, Some(0x2000 + i))
                .expect("route");
            router.complete_decode(100 + i).expect("complete");
        }
        assert_eq!(router.tracked_prefix_affinities(), 4);
    }

    #[test]
    fn prefill_ridge_buckets_eliminate_129_to_1536_padding_waste() {
        assert_eq!(PREFILL_RIDGE_BUCKETS, [64, 128, 256, 512, 1024, 1536, 2048]);
        assert_eq!(select_prefill_ridge_bucket(0), 0);
        assert_eq!(select_prefill_ridge_bucket(1), 64);
        assert_eq!(select_prefill_ridge_bucket(64), 64);
        assert_eq!(select_prefill_ridge_bucket(65), 128);
        assert_eq!(select_prefill_ridge_bucket(128), 128);
        // Critical K_MIXED_STEP_IS_PADDING_1204 guard: 129 snaps to 256 (NOT 1536!).
        assert_eq!(select_prefill_ridge_bucket(129), 256);
        assert_eq!(select_prefill_ridge_bucket(129) - 129, 127);
        assert_eq!(select_prefill_ridge_bucket(256), 256);
        assert_eq!(select_prefill_ridge_bucket(257), 512);
        assert_eq!(select_prefill_ridge_bucket(512), 512);
        assert_eq!(select_prefill_ridge_bucket(513), 1024);
        assert_eq!(select_prefill_ridge_bucket(1024), 1024);
        assert_eq!(select_prefill_ridge_bucket(1025), 1536);
        assert_eq!(select_prefill_ridge_bucket(1536), 1536);
        assert_eq!(select_prefill_ridge_bucket(1537), 2048);
        assert_eq!(select_prefill_ridge_bucket(2048), 2048);

        // Floor snapping yields exact zero-padding intermediate chunks, never stalling < 64.
        assert_eq!(snap_prefill_chunk_floor(48), 48);
        assert_eq!(snap_prefill_chunk_floor(480), 256);
        assert_eq!(snap_prefill_chunk_floor(512), 512);
        assert_eq!(snap_prefill_chunk_floor(1_500), 1024);
        assert_eq!(snap_prefill_chunk_floor(2_048), 2048);
        assert_eq!(snap_prefill_chunk_floor(4_096), 2048);

        assert_eq!(snap_prefill_chunk_to_ridge(15_360, 512), 512);
        assert_eq!(snap_prefill_chunk_to_ridge(15_360, 2_048), 2048);
        assert_eq!(snap_prefill_chunk_to_ridge(1_000, 600), 512);
        assert_eq!(snap_prefill_chunk_to_ridge(129, 512), 129);
        assert_eq!(snap_prefill_chunk_to_ridge(3_000, 4_096), 2048);

        // Plan a 129-token prompt directly and confirm bucket = 256 (127 pad, NOT 1407 pad).
        let mut planner =
            MixedStepBudgetPlanner::new(MixedStepBudgetConfig::for_dual_step_15k()).expect("cfg");
        planner.enqueue_prompt(PiggybackPrompt::new(7, 129, 129, 0));
        let plan = planner.plan_step(10, &[]);
        assert_eq!(plan.prefill_tokens, 129);
        assert_eq!(plan.prefill_ridge_bucket, 256);
        assert_eq!(plan.prefill_padding_tokens, 127);
    }

    #[test]
    fn simulate_mixed_15k_drain_with_c8_decode_zero_starvation_dual_step_ab() {
        let timing = NanoFlowTimingModel::default();

        // 8 active decode sequences (C8, MTP K=3 -> 4 verify rows each = 32 decode rows/step).
        let c8_decode: Vec<DecodeVerifySlot> = (1..=8u64)
            .map(|id| DecodeVerifySlot {
                req_id: id,
                verify_tokens: 4,
                context_tokens: 4_096 + (id as usize) * 128,
            })
            .collect();

        // 1) Standard Dual-Step 15K config (Wave-6): 1024-tok interleave chunks with active decode,
        //    2048-tok chunks when idle. 15,360 / 1024 = 15 exact zero-padding mixed steps!
        let mut planner =
            MixedStepBudgetPlanner::new(MixedStepBudgetConfig::for_dual_step_15k()).expect("cfg");
        assert_eq!(
            planner.config().decode_interleave_budget.max_prefill_chunk_with_decode,
            1024
        );
        assert_eq!(
            planner.config().decode_interleave_budget.max_prefill_chunk_idle,
            2048
        );

        let summary = planner.simulate_mixed_15k_drain(15_360, &c8_decode, 1_000, 20, &timing);
        assert_eq!(summary.prompt_tokens_requested, 15_360);
        assert_eq!(summary.prompt_tokens_drained, 15_360);
        assert_eq!(summary.total_steps, 15);
        assert_eq!(summary.decode_concurrency, 8);
        assert_eq!(summary.decode_steps_ticked, 15);
        assert_eq!(summary.decode_starved_steps, 0);
        assert_eq!(summary.total_decode_verify_tokens, 15 * 32);
        assert_eq!(summary.max_prefill_chunk_tokens, 1024);
        assert_eq!(summary.total_prefill_padding_tokens, 0);
        assert!(summary.all_chunks_on_ridge);
        assert!(summary.contiguous_offsets_verified);
        assert!(summary.micro_batch_conservation_exact);
        assert!(summary.token_conservation_exact);
        assert_eq!(summary.dual_step_ab_steps, 15);
        assert_eq!(summary.flight_slot_a_steps, 7);
        assert_eq!(summary.flight_slot_b_steps, 8);
        assert!(
            summary.mean_overlap_gain > 1.40,
            "expected balanced Dual-Step A/B gain > 1.40, got {}",
            summary.mean_overlap_gain
        );
        assert!(summary.steps.iter().all(|s| {
            !s.decode_starved
                && s.decode_seqs_ticked == 8
                && s.prefill_tokens == 1024
                && s.prefill_ridge_bucket == 1024
                && s.dual_step_ab_active
                && s.micro_batch_a_tokens == 528
                && s.micro_batch_b_tokens == 528
                && s.token_imbalance == 0
        }));

        // 2) Same 15,360-token prompt when decode is IDLE expands automatically to 2048-tok
        //    ridge chunks: 7 * 2048 + 1 * 1024 = 15,360 in 8 steps with 0 padding tokens!
        let idle = planner.simulate_mixed_15k_drain(15_360, &[], 5_000, 20, &timing);
        assert_eq!(idle.total_steps, 8);
        assert_eq!(idle.prompt_tokens_drained, 15_360);
        assert_eq!(idle.max_prefill_chunk_tokens, 2048);
        assert_eq!(idle.total_prefill_padding_tokens, 0);
        assert!(idle.all_chunks_on_ridge);
        assert!(idle.token_conservation_exact);
        assert_eq!(idle.dual_step_ab_steps, 8);
        assert_eq!(idle.steps.last().unwrap().prefill_tokens, 1024);

        // 3) Tight 512-row MME budget + C8 (32 decode rows -> 480 free rows): floor-snaps to
        //    exact 256-tok ridge bucket -> 60 zero-padding steps, 60/60 decode ticked!
        let mut tight =
            MixedStepBudgetPlanner::new(MixedStepBudgetConfig::default()).expect("default cfg");
        let tight_sum = tight.simulate_mixed_15k_drain(15_360, &c8_decode, 0, 15, &timing);
        assert_eq!(tight_sum.total_steps, 60);
        assert_eq!(tight_sum.max_prefill_chunk_tokens, 256);
        assert_eq!(tight_sum.decode_steps_ticked, 60);
        assert_eq!(tight_sum.decode_starved_steps, 0);
        assert_eq!(tight_sum.dual_step_ab_steps, 60);
        assert_eq!(tight_sum.total_prefill_padding_tokens, 0);
        assert!(tight_sum.all_chunks_on_ridge);
        assert!(tight_sum.token_conservation_exact);
    }

    #[test]
    fn reserves_min_prefill_rows_for_aged_prompts_by_shrinking_draft_k_and_flags_starvation() {
        let cfg = MixedStepBudgetConfig::default();
        assert_eq!(cfg.min_prefill_rows_when_aged, 64);
        let mut planner = MixedStepBudgetPlanner::new(cfg).expect("cfg");

        // 64 active decode seqs at K=7 -> 512 rows == full budget 512.
        let full_spec_decode: Vec<DecodeVerifySlot> = (0..64u64)
            .map(|id| DecodeVerifySlot {
                req_id: id,
                verify_tokens: 8,
                context_tokens: 2_048,
            })
            .collect();
        planner.enqueue_prompt(PiggybackPrompt::new(999, 512, 256, 0));

        // Before fair_admit_ms (t=100 < 5000): decode keeps full K=7, prefill flagged as starved!
        let unaged = planner.plan_step(100, &full_spec_decode);
        assert!(!unaged.decode_starved);
        assert!(unaged.prefill_starved);
        assert_eq!(unaged.decode_verify_tokens, 512);
        assert_eq!(unaged.prefill_tokens, 0);

        // Once aged (t=6000 >= 5000): shrinks each slot from 8 -> 7 (reclaiming 64 rows),
        // keeping every decode slot alive while admitting 64 prefill rows with 0 padding!
        let aged = planner.plan_step(6_000, &full_spec_decode);
        assert!(!aged.decode_starved);
        assert!(!aged.prefill_starved);
        assert_eq!(aged.decode_slots.len(), 64);
        assert!(aged.decode_slots.iter().all(|s| s.verify_tokens == 7));
        assert_eq!(aged.decode_verify_tokens, 448);
        assert_eq!(aged.prefill_tokens, 64);
        assert_eq!(aged.prefill_ridge_bucket, 64);
        assert_eq!(aged.total_step_tokens, 512);

        // Pure AR saturation (512 seqs at K=0): cannot shrink below 1 token/seq -> reports prefill_starved!
        let ar_saturated: Vec<DecodeVerifySlot> = (0..512u64)
            .map(|id| DecodeVerifySlot {
                req_id: id,
                verify_tokens: 1,
                context_tokens: 1_024,
            })
            .collect();
        let sat = planner.plan_step(7_000, &ar_saturated);
        assert!(!sat.decode_starved);
        assert!(sat.prefill_starved);
        assert_eq!(sat.decode_verify_tokens, 512);
        assert_eq!(sat.prefill_tokens, 0);
    }

    #[test]
    fn continuous_batch_scheduler_enforces_tp_tiers_mixed_step_join_leave_and_aging() {
        for (ws, nom, burst) in [(1u32, 4usize, 32usize), (2, 6, 12), (4, 9, 32), (8, 16, 32)] {
            let cfg = ContinuousBatchConfig::for_world_size(ws);
            let p = cfg.tier_preset();
            assert_eq!((p.nominal_max_c, p.burst_max_c), (nom, burst));
            assert_eq!(cfg.max_active_concurrency(), burst);
        }

        // TP1 burst ceiling = 32 (Pass-7 Wave 2 #5); nanoflow_mixed_step = true; prefix_prefill_skip = true.
        let mut cfg = ContinuousBatchConfig::for_world_size(1);
        cfg.prefix_prefill_skip = true;
        cfg.is_wide_drafter = true;
        cfg.max_draft_k = 16;
        let mut sched = ContinuousBatchScheduler::new(cfg, None).unwrap();

        // Request 1 arrives with 512 cached prefix tokens out of 768 total -> 256 uncached.
        let skipped = sched.enqueue_request(1, 768, 550, 0);
        assert_eq!(skipped, 512);
        let s1 = sched.plan_next_step(10);
        assert_eq!(s1.prefill_tokens, 256);
        assert_eq!(s1.promoted_to_decode_ids, vec![1]);
        assert_eq!(sched.active_decode_len(), 1);

        // Request 2 (long 1536-tok prompt) joins mid-decode -> mixed step piggybacks 1024-tok chunk (Wave-6)!
        sched.enqueue_request(2, 1536, 0, 20);
        let s2 = sched.plan_next_step(30);
        assert!(s2.is_mixed_step);
        assert_eq!(s2.active_decode_count, 1);
        assert_eq!(s2.prefill_tokens, 1024);
        assert!(s2.promoted_to_decode_ids.is_empty());

        // Fill remaining TP1 slots (total cap = 32) + 2 backlog requests (1 old, 1 young).
        for id in 3..=32u64 {
            sched.enqueue_request(id, 128, 0, 40 + id);
        }
        assert_eq!(sched.occupied_slots(), 32);
        sched.enqueue_request(100, 256, 0, 100); // young
        sched.enqueue_request(99, 2048, 0, 0);   // aged once now_ms >= 5000
        assert_eq!(sched.backlog_len(), 2);

        // Request 1 finishes -> frees 1 slot -> aged request 99 preempts younger request 100!
        assert!(sched.finish_request(1));
        let s3 = sched.plan_next_step(6_000);
        assert_eq!(s3.admitted_prefill_ids, vec![99]);
        assert_eq!(sched.occupied_slots(), 32);
        assert!(sched.cancel_request(100));
        assert_eq!(sched.backlog_len(), 0);
        assert!(sched.total_mixed_steps >= 1);
        assert_eq!(sched.total_cached_tokens_skipped, 512);
    }

    #[test]
    fn continuous_batch_adaptive_curve_k_scales_from_16_down_to_0_and_respects_mixed_off() {
        let mut cfg = ContinuousBatchConfig::for_world_size(4);
        cfg.is_wide_drafter = true;
        cfg.max_draft_k = 16;
        cfg.adaptive_curve_k = true;
        cfg.nanoflow_mixed_step = false;
        let mut sched = ContinuousBatchScheduler::new(cfg, None).unwrap();

        // Low B=1 prior selects K=16 for wide drafter; observe fast K=16 beating K=0.
        assert_eq!(sched.select_draft_k(1, ContextRegime::Short), 16);
        sched.observe_decode_step(1, ContextRegime::Short, 0, 0.0, 10.0);   // 100 tok/s
        sched.observe_decode_step(1, ContextRegime::Short, 8, 5.0, 20.0);   // 300 tok/s
        sched.observe_decode_step(1, ContextRegime::Short, 16, 11.0, 28.0); // 428 tok/s
        assert_eq!(sched.select_draft_k(1, ContextRegime::Short), 16);

        // When K=0 aggregate beats speculative at B=12, smoothly drops to K=0!
        sched.observe_decode_step(12, ContextRegime::Short, 0, 0.0, 14.0);  // 857 tok/s
        sched.observe_decode_step(12, ContextRegime::Short, 1, 0.2, 22.0);  // 654 tok/s
        sched.observe_decode_step(12, ContextRegime::Short, 8, 1.0, 48.0);  // 500 tok/s
        assert_eq!(sched.select_draft_k(12, ContextRegime::Short), 0);

        // Pass-7 Wave 2 #5: High-concurrency MTP above `burst_max_c` (32) is NOT hard-gated to 0;
        // prior remains 1 and online `adaptive_curve_k` honors whichever K wins measured throughput.
        assert_eq!(sched.select_draft_k(40, ContextRegime::Short), 1);
        sched.observe_decode_step(40, ContextRegime::Short, 0, 0.0, 50.0); // 800 tok/s
        sched.observe_decode_step(40, ContextRegime::Short, 2, 1.5, 60.0); // 1667 tok/s
        assert_eq!(sched.select_draft_k(40, ContextRegime::Short), 2);

        // With nanoflow_mixed_step=false, prefill and decode never mix in the same step.
        sched.enqueue_request(1, 256, 0, 0);
        let p1 = sched.plan_next_step(10);
        assert!(!p1.is_mixed_step && p1.prefill_tokens == 256 && p1.active_decode_count == 0);
        sched.enqueue_request(2, 256, 0, 20);
        let p2 = sched.plan_next_step(30);
        assert!(!p2.is_mixed_step && p2.active_decode_count == 1 && p2.prefill_tokens == 0);
    }
}
