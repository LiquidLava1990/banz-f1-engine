// SPDX-License-Identifier: Apache-2.0
//! Standalone clean-room concurrency, long-context (`130K -> 512K`, draining `1M+`),
//! context-parallel prefill, shared sparse draft, and cascade prefix planners
//! for the Banz F1 Engine on Intel Gaudi 2.
//!
//! Zero external crate dependencies beyond `std` and `serde`.
//!
//! Modules:
//! 1. [`PerLaneSelectiveMtp`] (`DSpark`): Per-request EMA acceptance tracker with
//!    TP-tier concurrency presets (`TP1/TP2/TP4/TP8`), heterogeneous per-lane draft
//!    depth `K_i` verified in **one shared target weight read**, explicit budget
//!    overrun reporting (`budget_exceeded` / `budget_deficit_tokens`), and optimal
//!    greedy marginal-gain (`p^(k+1)`) budget allocation.
//! 2. [`AdaptivePrefillChunker`]: Unified T1/T3 extended MME prefill bucket ladder
//!    (`64..=16,384` tokens, `EXTENDED_PREFILL_BUCKETS`), practical context cap
//!    constant (`PRACTICAL_MAX_CONTEXT_TOKENS = 524_288`), largest-bucket-`<=`-cap
//!    selection guaranteeing `active_decode_rows + padded_bucket <= max_mixed_step_tokens`,
//!    and full `512K` / `1M+` drain simulation.
//! 3. [`ContextParallelPrefillPlan`]: Balanced zig-zag (striped ring-attention)
//!    causal token partitioning across `CP1 / CP2 / CP4 / CP8` with exact `0.0%`
//!    FLOP imbalance on multiples of `2 * cp_size * block_grain`.
//! 4. [`DFly2SharedSparseDraftPlan`]: Zero-extra-KV-HBM sparse drafter metadata
//!    plan (for a zero-own-KV drafter aliasing the target block table read-only)
//!    with `block_table_generation` eviction freshness tracking and honest
//!    `drafter_kv_bytes_avoided` accounting.
//! 5. [`CascadePrefixGroupPlanner`] & [`CascadePrefixTrieCache`]: Exact
//!    `(block_hash, physical_block_id)` longest-shared-prefix decode grouping
//!    (immune to 64-bit hash collisions), configurable `max_walk_depth`, and an
//!    incremental generation-keyed trie cache eliminating per-step full rebuilds.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::speed_levers::{DrafterMode, SpeedLevers};

// ============================================================================
// Constants
// ============================================================================

/// Default concurrency cutoff where batched MTP steps down to `K = 0` when no TP preset is chosen.
pub const DEFAULT_SELECTIVE_MTP_CUTOFF_BATCH: usize = 24;

/// Default maximum speculative draft tokens per lane.
pub const DEFAULT_SELECTIVE_MTP_MAX_K: usize = 3;

/// Extended static MME prefill bucket ladder supporting up to `16,384`-token chunks
/// (shared single source of truth with engine `kExtendedPrefillRidgeBuckets`).
pub const EXTENDED_PREFILL_BUCKETS: [usize; 10] = [
    64, 128, 256, 512, 1024, 1536, 2048, 4096, 8192, 16384,
];

/// Smallest and largest buckets in [`EXTENDED_PREFILL_BUCKETS`].
pub const MIN_EXTENDED_PREFILL_CHUNK: usize = EXTENDED_PREFILL_BUCKETS[0];
pub const MAX_EXTENDED_PREFILL_CHUNK: usize =
    EXTENDED_PREFILL_BUCKETS[EXTENDED_PREFILL_BUCKETS.len() - 1];

/// Locked practical maximum context target (`512K` tokens; chunker still drains larger inputs).
pub const PRACTICAL_MAX_CONTEXT_TOKENS: usize = 524_288;

/// Supported context-parallel ring sizes for zig-zag causal prefill.
pub const SUPPORTED_CP_SIZES: [usize; 4] = [1, 2, 4, 8];

/// Canonical KV page / prefix alignment grain (tokens).
pub const DEFAULT_BLOCK_GRAIN_TOKENS: usize = 128;

/// Default Dynamic Sparse Attention (DSA) selected token budget shared with DFly2 drafter.
pub const DEFAULT_DSA_SPARSE_TOP_K: usize = 2048;

/// Default minimum shared prefix span (tokens) eligible for cascade prefix attention.
pub const DEFAULT_CASCADE_MIN_SHARED_TOKENS: usize = 512;

/// Default minimum active decode lanes per cascade prefix group.
pub const DEFAULT_CASCADE_MIN_GROUP_SIZE: usize = 2;

// ============================================================================
// 1. Per-Lane Selective MTP (DSpark) + TP-Tier Presets (P2-10, P2-12)
// ============================================================================

/// Hard upper bound on explicitly configured concurrency batch slots (`R4-01`: Qwen4 `B=64` TP1
/// and GLM-5.3 `C=16/24/32` TP4). Default presets stay conservative unless `--max-batch` is set.
pub const MAX_SUPPORTED_BURST_C: usize = 64;

/// Locked tensor-parallel deployment tiers for Gaudi 2 concurrency presets (`P2-10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TpTier {
    /// 1 card: nominal `C1..=4`, default burst `32` (explicit `--max-batch` unlocks up to `64`).
    Tp1,
    /// 2 cards: nominal `C1..=6`, default burst `12` (explicit `--max-batch` unlocks up to `32`).
    Tp2,
    /// 4 cards (1 node half): nominal `C1..=9`, default burst `32` (`C=16/24` native; up to `64`).
    Tp4,
    /// 8 cards (full HLS-Gaudi2): nominal `C1..=16`, default burst `32` (up to `64`).
    Tp8,
}

/// Concurrency envelope and MTP step-down parameters for a [`TpTier`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TpTierConcurrencyPreset {
    pub tier: TpTier,
    pub tp_size: usize,
    pub nominal_min_c: usize,
    pub nominal_max_c: usize,
    pub burst_max_c: usize,
    /// Step-down ladder spanning nominal `1..=nominal_max_c` (disables MTP at `> nominal_max_c`).
    pub nominal_cutoff: BatchCutoffLadder,
    /// Step-down ladder extending through burst up to `burst_max_c` (disables MTP at `>= burst_max_c`).
    pub burst_cutoff: BatchCutoffLadder,
}

impl TpTierConcurrencyPreset {
    /// Returns a validated preset with an explicit `burst_max_c` override (`R4-01`).
    pub fn with_burst_max_c(self, burst_max_c: usize) -> Result<Self, String> {
        self.tier.preset_with_max_batch(Some(burst_max_c))
    }
}

impl TpTier {
    /// Maximum concurrency (`--max-batch`) accepted when explicitly configured on this TP tier (`R4-01`).
    pub const fn max_supported_burst_c(self) -> usize {
        match self {
            TpTier::Tp1 => MAX_SUPPORTED_BURST_C,
            TpTier::Tp2 => 32,
            TpTier::Tp4 => MAX_SUPPORTED_BURST_C,
            TpTier::Tp8 => MAX_SUPPORTED_BURST_C,
        }
    }

    /// Returns the locked nominal and burst concurrency specification for this TP tier.
    pub fn preset(self) -> TpTierConcurrencyPreset {
        match self {
            TpTier::Tp1 => TpTierConcurrencyPreset {
                tier: self,
                tp_size: 1,
                nominal_min_c: 1,
                nominal_max_c: 4,
                burst_max_c: 32,
                nominal_cutoff: BatchCutoffLadder::custom(1, 2, 5),
                burst_cutoff: BatchCutoffLadder::custom(2, 4, 32),
            },
            TpTier::Tp2 => TpTierConcurrencyPreset {
                tier: self,
                tp_size: 2,
                nominal_min_c: 1,
                nominal_max_c: 6,
                burst_max_c: 12,
                nominal_cutoff: BatchCutoffLadder::custom(2, 4, 7),
                burst_cutoff: BatchCutoffLadder::custom(3, 6, 12),
            },
            TpTier::Tp4 => TpTierConcurrencyPreset {
                tier: self,
                tp_size: 4,
                nominal_min_c: 1,
                nominal_max_c: 9,
                burst_max_c: 32,
                nominal_cutoff: BatchCutoffLadder::custom(2, 5, 10),
                burst_cutoff: BatchCutoffLadder::custom(4, 9, 32),
            },
            TpTier::Tp8 => TpTierConcurrencyPreset {
                tier: self,
                tp_size: 8,
                nominal_min_c: 1,
                nominal_max_c: 16,
                burst_max_c: 32,
                nominal_cutoff: BatchCutoffLadder::custom(4, 8, 17),
                burst_cutoff: BatchCutoffLadder::custom(8, 16, 32),
            },
        }
    }

    /// Resolves the TP-tier preset, optionally honoring an explicit `--max-batch` override (`R4-01`).
    ///
    /// Preserves the exact default `burst_max_c` when `max_batch` is `None`. When `Some(n)` is
    /// configured, accepts `1..=self.max_supported_burst_c()` (including `B=32/64` on TP1 and
    /// `C=16/24` on TP4) without artificial clamping and rejects out-of-range values fail-closed.
    pub fn preset_with_max_batch(
        self,
        max_batch: Option<usize>,
    ) -> Result<TpTierConcurrencyPreset, String> {
        let mut preset = self.preset();
        let Some(req) = max_batch else {
            return Ok(preset);
        };
        let ceiling = self.max_supported_burst_c();
        if req == 0 || req > ceiling {
            return Err(format!(
                "invalid max_batch {req} for TP{}: expected 1..={ceiling}",
                preset.tp_size
            ));
        }
        preset.burst_max_c = req;
        preset.burst_cutoff = BatchCutoffLadder::custom(
            preset.burst_cutoff.k3_max_batch,
            preset.burst_cutoff.k2_max_batch,
            req.max(2),
        );
        Ok(preset)
    }
}

/// Per-model / per-TP-tier batch cutoff ladder (`K=3 -> K=2 -> K=1 -> K=0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchCutoffLadder {
    pub cutoff_batch: usize,
    pub k3_max_batch: usize,
    pub k2_max_batch: usize,
    pub k1_max_batch: usize,
}

impl BatchCutoffLadder {
    /// Derives a smooth step-down ladder shutting off speculation at `active_b >= cutoff_batch`.
    pub fn from_cutoff(cutoff_batch: usize) -> Self {
        let (k3, k2, k1) = match cutoff_batch {
            0 | 1 => (0, 0, 0),
            2 => (0, 0, 1),
            3 => (0, 1, 2),
            c => (c / 4, c / 2, c - 1),
        };
        Self {
            cutoff_batch,
            k3_max_batch: k3,
            k2_max_batch: k2,
            k1_max_batch: k1,
        }
    }

    /// Explicit ladder clamped so `k3_max_batch <= k2_max_batch <= k1_max_batch < cutoff_batch`.
    pub fn custom(k3_max_batch: usize, k2_max_batch: usize, cutoff_batch: usize) -> Self {
        if cutoff_batch <= 1 {
            return Self::from_cutoff(0);
        }
        let k1 = cutoff_batch - 1;
        let k2 = k2_max_batch.min(k1);
        let k3 = k3_max_batch.min(k2);
        Self {
            cutoff_batch,
            k3_max_batch: k3,
            k2_max_batch: k2,
            k1_max_batch: k1,
        }
    }

    /// Returns the nominal locked TP-tier ladder (`TP1 C1-4`, `TP2 C1-6`, `TP4 C1-9`, `TP8 C1-16`).
    pub fn for_tp_tier_nominal(tier: TpTier) -> Self {
        tier.preset().nominal_cutoff
    }

    /// Returns the burst TP-tier ladder (`TP1 -> 32`, `TP2 -> 12`, `TP4 -> 32`, `TP8 -> 32`).
    pub fn for_tp_tier_burst(tier: TpTier) -> Self {
        tier.preset().burst_cutoff
    }

    /// Maximum draft depth permitted at `active_batch` decode lanes.
    pub fn max_k_for_batch(&self, active_batch: usize) -> usize {
        if active_batch == 0 || self.cutoff_batch <= 1 || active_batch >= self.cutoff_batch {
            0
        } else if active_batch <= self.k3_max_batch {
            3
        } else if active_batch <= self.k2_max_batch {
            2
        } else if active_batch <= self.k1_max_batch {
            1
        } else {
            0
        }
    }
}

impl Default for BatchCutoffLadder {
    fn default() -> Self {
        Self::from_cutoff(DEFAULT_SELECTIVE_MTP_CUTOFF_BATCH)
    }
}

/// Configuration for [`PerLaneSelectiveMtp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectiveMtpConfig {
    /// EMA smoothing factor in `(0.0, 1.0]`.
    pub ema_alpha: f64,
    /// Neutral prior assigned to cold-start lanes and used as fallback on non-finite inputs.
    pub cold_start_prior: f64,
    /// EMA >= `ultra_conf_threshold` requests `K = 3`.
    pub ultra_conf_threshold: f64,
    /// EMA >= `high_conf_threshold` requests `K = 2`.
    pub high_conf_threshold: f64,
    /// EMA >= `medium_conf_threshold` requests `K = 1`.
    pub medium_conf_threshold: f64,
    /// EMA < `disable_threshold` drops to `K = 0` (`[disable, medium)` applies `K=0/1` hysteresis).
    pub disable_threshold: f64,
    /// Global hard ceiling on draft depth `K` per lane.
    pub global_max_k: usize,
    /// Optional model / TP-tier batch-size cutoff ladder (`None` honors `global_max_k` directly).
    pub batch_cutoff: Option<BatchCutoffLadder>,
}

impl Default for SelectiveMtpConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.25,
            cold_start_prior: 0.55,
            ultra_conf_threshold: 0.85,
            high_conf_threshold: 0.70,
            medium_conf_threshold: 0.40,
            disable_threshold: 0.35,
            global_max_k: DEFAULT_SELECTIVE_MTP_MAX_K,
            batch_cutoff: Some(BatchCutoffLadder::default()),
        }
    }
}

impl SelectiveMtpConfig {
    /// Builds a default config bound to a locked [`TpTier`] cutoff ladder (`burst = false` uses
    /// nominal `C1-4/6/9/16`; `burst = true` extends step-down to `8/12/16/32`).
    pub fn for_tp_tier(tier: TpTier, burst: bool) -> Self {
        let ladder = if burst {
            BatchCutoffLadder::for_tp_tier_burst(tier)
        } else {
            BatchCutoffLadder::for_tp_tier_nominal(tier)
        };
        Self {
            batch_cutoff: Some(ladder),
            ..Self::default()
        }
    }

    /// Returns a sanitized copy with non-finite values replaced and thresholds ordered monotonically.
    pub fn sanitized(&self) -> Self {
        let def = Self::default();
        let ema_alpha = if self.ema_alpha.is_finite() && self.ema_alpha > 0.0 {
            self.ema_alpha.min(1.0)
        } else {
            def.ema_alpha
        };
        let cold_start_prior = sanitize_unit(self.cold_start_prior, def.cold_start_prior);
        let disable_threshold = sanitize_unit(self.disable_threshold, def.disable_threshold);
        let medium_conf_threshold =
            sanitize_unit(self.medium_conf_threshold, def.medium_conf_threshold)
                .max(disable_threshold);
        let high_conf_threshold =
            sanitize_unit(self.high_conf_threshold, def.high_conf_threshold)
                .max(medium_conf_threshold);
        let ultra_conf_threshold =
            sanitize_unit(self.ultra_conf_threshold, def.ultra_conf_threshold)
                .max(high_conf_threshold);
        Self {
            ema_alpha,
            cold_start_prior,
            ultra_conf_threshold,
            high_conf_threshold,
            medium_conf_threshold,
            disable_threshold,
            global_max_k: self.global_max_k,
            batch_cutoff: self.batch_cutoff.clone(),
        }
    }
}

/// Live acceptance tracking state for a single active decode request lane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaneState {
    pub lane_id: u64,
    pub ema_accept_rate: f64,
    pub last_k: usize,
    pub observations: u64,
    /// Optional per-request cap (e.g. `remaining_max_tokens - 1` or grammar constraint).
    pub max_lane_k: Option<usize>,
    /// Tie-breaker priority when trimming drafts to fit `verify_token_budget` (higher kept first).
    pub priority: u8,
}

impl LaneState {
    /// Creates a new lane initialized with an acceptance rate (sanitized at planning/update time).
    pub fn new(lane_id: u64, ema_accept_rate: f64) -> Self {
        Self {
            lane_id,
            ema_accept_rate,
            last_k: 0,
            observations: 0,
            max_lane_k: None,
            priority: 0,
        }
    }
}

/// Per-lane draft allocation within a shared single-read verification step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaneDraftAssignment {
    pub lane_id: u64,
    pub ema_accept_rate: f64,
    pub desired_k: usize,
    pub assigned_k: usize,
    /// `1` mandatory autoregressive base token + `assigned_k` speculative draft tokens.
    pub verify_tokens: usize,
    /// Geometric-series expected emitted tokens: `1 + sum_{j=1}^{assigned_k} p^j`.
    pub projected_accepted_tokens: f64,
}

/// Complete batch-wide heterogeneous draft plan verified in **one shared target weight read**.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchDraftPlan {
    pub active_lanes: usize,
    pub effective_global_max_k: usize,
    pub verify_token_budget: usize,
    pub total_base_tokens: usize,
    pub total_draft_tokens: usize,
    pub total_verify_tokens: usize,
    /// P2-12: `true` iff `verify_token_budget < active_lanes` (every active lane still keeps its
    /// `1` mandatory autoregressive base token with `assigned_k = 0`, and the overrun is reported
    /// explicitly so callers can split the batch or reject admission).
    pub budget_exceeded: bool,
    /// P2-12: `total_verify_tokens.saturating_sub(verify_token_budget)` (`0` when within budget).
    pub budget_deficit_tokens: usize,
    /// Always `1` for any non-empty batch (`0` when idle): all heterogeneous `K_i` lanes
    /// share a single pass through the target model weights.
    pub shared_target_weight_reads: usize,
    pub budget_trimmed_tokens: usize,
    pub projected_effective_tokens_per_step: f64,
    pub projected_speedup_vs_ar: f64,
    pub assignments: Vec<LaneDraftAssignment>,
}

/// Per-lane selective speculative decoding planner (`DSpark`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerLaneSelectiveMtp {
    config: SelectiveMtpConfig,
    lanes: HashMap<u64, LaneState>,
}

impl PerLaneSelectiveMtp {
    /// Constructs a tracker with sanitized configuration.
    pub fn new(config: SelectiveMtpConfig) -> Self {
        Self {
            config: config.sanitized(),
            lanes: HashMap::new(),
        }
    }

    /// Constructs a tracker with default `DSpark` thresholds.
    pub fn with_defaults() -> Self {
        Self::new(SelectiveMtpConfig::default())
    }

    /// Constructs a tracker pre-configured for a locked [`TpTier`] preset (`P2-10`).
    pub fn for_tp_tier(tier: TpTier, burst: bool) -> Self {
        Self::new(SelectiveMtpConfig::for_tp_tier(tier, burst))
    }

    /// Returns the sanitized configuration.
    pub fn config(&self) -> &SelectiveMtpConfig {
        &self.config
    }

    /// Ensures `lane_id` exists with the cold-start neutral prior and returns a reference.
    pub fn register_lane(&mut self, lane_id: u64) -> &LaneState {
        let prior = self.config.cold_start_prior;
        self.lanes
            .entry(lane_id)
            .or_insert_with(|| LaneState::new(lane_id, prior))
    }

    /// Removes a completed or aborted lane from tracking.
    pub fn remove_lane(&mut self, lane_id: u64) -> Option<LaneState> {
        self.lanes.remove(&lane_id)
    }

    /// Looks up a tracked lane state.
    pub fn lane_state(&self, lane_id: u64) -> Option<&LaneState> {
        self.lanes.get(&lane_id)
    }

    /// Number of currently tracked lanes.
    pub fn tracked_lane_count(&self) -> usize {
        self.lanes.len()
    }

    /// Updates a lane's EMA acceptance rate from verifier feedback.
    ///
    /// When `drafted_k == 0`, the step was pure autoregressive (`last_k = 0`) and
    /// does not distort the acceptance EMA. `accepted_draft_tokens` is clamped to `drafted_k`.
    pub fn record_step_feedback(
        &mut self,
        lane_id: u64,
        drafted_k: usize,
        accepted_draft_tokens: usize,
    ) -> f64 {
        let prior = self.config.cold_start_prior;
        let alpha = self.config.ema_alpha;
        let entry = self
            .lanes
            .entry(lane_id)
            .or_insert_with(|| LaneState::new(lane_id, prior));
        entry.ema_accept_rate = sanitize_unit(entry.ema_accept_rate, prior);
        entry.last_k = drafted_k;
        if drafted_k == 0 {
            return entry.ema_accept_rate;
        }
        let accepted = accepted_draft_tokens.min(drafted_k) as f64;
        let sample = (accepted / drafted_k as f64).clamp(0.0, 1.0);
        entry.ema_accept_rate =
            (alpha * sample + (1.0 - alpha) * entry.ema_accept_rate).clamp(0.0, 1.0);
        entry.observations = entry.observations.saturating_add(1);
        entry.ema_accept_rate
    }

    /// Updates a lane's EMA directly from a raw rate sample, safely ignoring `NaN`/`Inf`.
    pub fn record_rate_sample(&mut self, lane_id: u64, raw_rate: f64) -> f64 {
        let prior = self.config.cold_start_prior;
        let alpha = self.config.ema_alpha;
        let entry = self
            .lanes
            .entry(lane_id)
            .or_insert_with(|| LaneState::new(lane_id, prior));
        entry.ema_accept_rate = sanitize_unit(entry.ema_accept_rate, prior);
        if !raw_rate.is_finite() {
            return entry.ema_accept_rate;
        }
        let sample = raw_rate.clamp(0.0, 1.0);
        entry.ema_accept_rate =
            (alpha * sample + (1.0 - alpha) * entry.ema_accept_rate).clamp(0.0, 1.0);
        entry.observations = entry.observations.saturating_add(1);
        entry.ema_accept_rate
    }

    /// Computes effective global `max_k` honoring both `global_max_k` and `batch_cutoff`.
    pub fn effective_batch_max_k(&self, active_batch: usize) -> usize {
        if active_batch == 0 {
            return 0;
        }
        match &self.config.batch_cutoff {
            Some(ladder) => self
                .config
                .global_max_k
                .min(ladder.max_k_for_batch(active_batch)),
            None => self.config.global_max_k,
        }
    }

    /// Computes unconstrained target draft depth `K_i` for one lane before budget trimming.
    /// (Note: hysteresis currently protects the `K=0 / K=1` boundary `[disable, medium)`.)
    pub fn desired_k_for_lane(&self, lane: &LaneState, effective_max_k: usize) -> usize {
        if effective_max_k == 0 {
            return 0;
        }
        let ema = sanitize_unit(lane.ema_accept_rate, self.config.cold_start_prior);
        let raw_k = if ema >= self.config.ultra_conf_threshold {
            3
        } else if ema >= self.config.high_conf_threshold {
            2
        } else if ema >= self.config.medium_conf_threshold {
            1
        } else if ema >= self.config.disable_threshold {
            // Hysteresis band prevents thrashing between K=0 and K=1 on noisy acceptance.
            usize::from(lane.last_k >= 1)
        } else {
            0
        };
        let capped = raw_k.min(effective_max_k);
        match lane.max_lane_k {
            Some(limit) => capped.min(limit),
            None => capped,
        }
    }

    /// Plans exact per-lane draft depths `K_i` for `lanes` under `verify_token_budget`.
    ///
    /// Every active lane always receives its `1` base autoregressive token first (zero dropped
    /// decode lanes). If `verify_token_budget < lanes.len()`, all draft counts are `0` and the
    /// returned plan sets `budget_exceeded = true` with exact `budget_deficit_tokens` (`P2-12`).
    /// Any surplus `draft_budget = verify_token_budget.saturating_sub(lanes.len())` is allocated
    /// up to each lane's `desired_k` in decreasing order of marginal expected accepted token gain
    /// `p^(k + 1)`, which is globally optimal for concave geometric acceptance.
    pub fn plan_batch_drafts(
        &self,
        lanes: &[LaneState],
        verify_token_budget: usize,
    ) -> BatchDraftPlan {
        let active_lanes = lanes.len();
        if active_lanes == 0 {
            return BatchDraftPlan {
                active_lanes: 0,
                effective_global_max_k: 0,
                verify_token_budget,
                total_base_tokens: 0,
                total_draft_tokens: 0,
                total_verify_tokens: 0,
                budget_exceeded: false,
                budget_deficit_tokens: 0,
                shared_target_weight_reads: 0,
                budget_trimmed_tokens: 0,
                projected_effective_tokens_per_step: 0.0,
                projected_speedup_vs_ar: 0.0,
                assignments: Vec::new(),
            };
        }

        let effective_max_k = self.effective_batch_max_k(active_lanes);
        let prior = self.config.cold_start_prior;

        let sanitized_emas: Vec<f64> = lanes
            .iter()
            .map(|l| sanitize_unit(l.ema_accept_rate, prior))
            .collect();
        let desired_ks: Vec<usize> = lanes
            .iter()
            .map(|l| self.desired_k_for_lane(l, effective_max_k))
            .collect();
        let total_desired_drafts: usize = desired_ks.iter().sum();
        let draft_budget = verify_token_budget.saturating_sub(active_lanes);

        let mut assigned_ks = vec![0usize; active_lanes];
        if total_desired_drafts <= draft_budget {
            assigned_ks.copy_from_slice(&desired_ks);
        } else if draft_budget > 0 {
            // Greedy marginal-gain allocation maximizes total expected emitted tokens.
            let mut candidates: Vec<(f64, u8, f64, u64, usize)> =
                Vec::with_capacity(total_desired_drafts);
            for (idx, lane) in lanes.iter().enumerate() {
                let p = sanitized_emas[idx];
                let mut marginal = 1.0;
                for _step in 0..desired_ks[idx] {
                    marginal *= p;
                    candidates.push((marginal, lane.priority, p, lane.lane_id, idx));
                }
            }
            candidates.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.3.cmp(&b.3))
            });
            for (_, _, _, _, idx) in candidates.into_iter().take(draft_budget) {
                assigned_ks[idx] += 1;
            }
        }

        let mut assignments = Vec::with_capacity(active_lanes);
        let mut total_draft_tokens = 0usize;
        let mut projected_total = 0.0f64;

        for (idx, lane) in lanes.iter().enumerate() {
            let ema = sanitized_emas[idx];
            let desired_k = desired_ks[idx];
            let assigned_k = assigned_ks[idx];
            let expected = expected_emitted_tokens(ema, assigned_k);
            total_draft_tokens += assigned_k;
            projected_total += expected;
            assignments.push(LaneDraftAssignment {
                lane_id: lane.lane_id,
                ema_accept_rate: ema,
                desired_k,
                assigned_k,
                verify_tokens: 1 + assigned_k,
                projected_accepted_tokens: expected,
            });
        }

        let total_verify_tokens = active_lanes + total_draft_tokens;
        let budget_deficit_tokens = total_verify_tokens.saturating_sub(verify_token_budget);
        let budget_exceeded = budget_deficit_tokens > 0;
        let budget_trimmed_tokens = total_desired_drafts.saturating_sub(total_draft_tokens);
        BatchDraftPlan {
            active_lanes,
            effective_global_max_k: effective_max_k,
            verify_token_budget,
            total_base_tokens: active_lanes,
            total_draft_tokens,
            total_verify_tokens,
            budget_exceeded,
            budget_deficit_tokens,
            shared_target_weight_reads: 1,
            budget_trimmed_tokens,
            projected_effective_tokens_per_step: projected_total,
            projected_speedup_vs_ar: projected_total / active_lanes as f64,
            assignments,
        }
    }

    /// Convenience wrapper planning drafts across all currently tracked lanes sorted by `lane_id`.
    pub fn plan_tracked_drafts(&self, verify_token_budget: usize) -> BatchDraftPlan {
        let mut snapshot: Vec<LaneState> = self.lanes.values().cloned().collect();
        snapshot.sort_by_key(|l| l.lane_id);
        self.plan_batch_drafts(&snapshot, verify_token_budget)
    }
}

/// Exact geometric-series expected tokens emitted per step for acceptance rate `p` and draft depth `k`.
pub fn expected_emitted_tokens(accept_rate: f64, k: usize) -> f64 {
    let p = sanitize_unit(accept_rate, 0.0);
    let mut sum = 1.0;
    let mut power = 1.0;
    for _ in 0..k {
        power *= p;
        sum += power;
    }
    sum
}

fn sanitize_unit(value: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else if fallback.is_finite() {
        fallback.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

// ============================================================================
// 2. Adaptive Prefill Chunker - Unified T1/T3 Policy (P1-T3-1, P1-X1, P2-14)
// ============================================================================

/// Shared T1/T3 decode-concurrency tier cap rule (tokens per prefill chunk):
/// - `0` active decode rows -> `max_chunk_idle` (default `16,384`)
/// - `1..=4` -> `2,048`
/// - `5..=8` -> `1,024`
/// - `9..=16` -> `512`
/// - `> 16` -> `256`
///
/// When `active_decode_rows > 0` and `max_chunk_with_decode > 0`, clamps the tier cap to
/// `max_chunk_with_decode`.
pub fn shared_decode_tier_cap(
    active_decode_rows: usize,
    max_chunk_idle: usize,
    max_chunk_with_decode: usize,
) -> usize {
    if active_decode_rows == 0 {
        return max_chunk_idle;
    }
    let tier = match active_decode_rows {
        1..=4 => 2_048,
        5..=8 => 1_024,
        9..=16 => 512,
        _ => 256,
    };
    if max_chunk_with_decode > 0 {
        tier.min(max_chunk_with_decode)
    } else {
        tier
    }
}

/// Maps an inclusive upper bound on active decode rows to a maximum prefill chunk size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveChunkTier {
    pub max_decode_concurrency: usize,
    pub max_chunk_tokens: usize,
}

/// Configuration for [`AdaptivePrefillChunker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveChunkerConfig {
    /// Sorted concurrency tiers mapping active decode row count `C` to max chunk tokens.
    pub tiers: Vec<AdaptiveChunkTier>,
    /// Pre-baked static MME bucket ladder (sorted ascending).
    pub buckets: Vec<usize>,
    /// Maximum prefill chunk size when `active_decode_rows == 0` (`0` defers idle prefill).
    pub max_chunk_idle: usize,
    /// Optional additional ceiling applied whenever `active_decode_rows > 0` (`0` = disabled,
    /// defer to `tiers`). Matches T1's `max_chunk_with_decode` knob (`P1-X1`).
    pub max_chunk_with_decode: usize,
    /// Minimum chunk size clamp for configured tiers (when non-zero).
    pub min_chunk_tokens: usize,
    /// Global maximum chunk size clamp.
    pub max_chunk_tokens: usize,
    /// Optional hard total mixed-step token cap (`active_decode_rows + padded_bucket <= cap`).
    /// Active decode rows are ALWAYS reserved first; `padded_bucket` is strictly guaranteed
    /// never to exceed `cap.saturating_sub(active_decode_rows)` (`P1-T3-1`).
    pub max_mixed_step_tokens: Option<usize>,
}

impl Default for AdaptiveChunkerConfig {
    fn default() -> Self {
        Self {
            tiers: vec![
                AdaptiveChunkTier {
                    max_decode_concurrency: 0,
                    max_chunk_tokens: MAX_EXTENDED_PREFILL_CHUNK,
                },
                AdaptiveChunkTier {
                    max_decode_concurrency: 4,
                    max_chunk_tokens: 2_048,
                },
                AdaptiveChunkTier {
                    max_decode_concurrency: 8,
                    max_chunk_tokens: 1_024,
                },
                AdaptiveChunkTier {
                    max_decode_concurrency: 16,
                    max_chunk_tokens: 512,
                },
                AdaptiveChunkTier {
                    max_decode_concurrency: usize::MAX,
                    max_chunk_tokens: 256,
                },
            ],
            buckets: EXTENDED_PREFILL_BUCKETS.to_vec(),
            max_chunk_idle: MAX_EXTENDED_PREFILL_CHUNK,
            max_chunk_with_decode: 0,
            min_chunk_tokens: MIN_EXTENDED_PREFILL_CHUNK,
            max_chunk_tokens: MAX_EXTENDED_PREFILL_CHUNK,
            max_mixed_step_tokens: None,
        }
    }
}

/// Result of selecting a single prefill chunk for one scheduler step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChunkSelection {
    pub actual_tokens: usize,
    pub padded_bucket: usize,
    pub padding_tokens: usize,
    pub padding_waste_ratio: f64,
    /// Raw effective cap before snapping down to `cap_bucket_tokens`.
    pub effective_cap_tokens: usize,
    /// Largest static bucket `<= effective_cap_tokens` (`0` when deferred because cap < 64).
    pub cap_bucket_tokens: usize,
    /// `true` when `remaining_tokens > 0` but `effective_cap_tokens < smallest_bucket` (prefill yielded).
    pub prefill_deferred: bool,
    /// `true` when `max_mixed_step_tokens` is `Some(cap)` and `active_decode_rows > cap`.
    pub decode_exceeds_mixed_cap: bool,
    pub decode_rows_served: usize,
}

/// Per-step trace entry emitted by [`AdaptivePrefillChunker::simulate_long_prompt_drain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LongPromptDrainStep {
    pub step_index: usize,
    pub active_decode_rows: usize,
    pub offset_start: usize,
    pub actual_tokens: usize,
    pub padded_bucket: usize,
    pub padding_tokens: usize,
    pub remaining_after: usize,
}

/// Verification summary for draining a long prompt (`130K`, `512K` practical cap, `1M+` stress).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongPromptDrainReport {
    pub prompt_tokens: usize,
    /// `true` when `prompt_tokens > PRACTICAL_MAX_CONTEXT_TOKENS` (`524_288`).
    pub exceeds_practical_context_cap: bool,
    pub total_tokens_consumed: usize,
    pub total_padded_tokens: usize,
    pub total_padding_tokens: usize,
    pub padding_overhead_ratio: f64,
    pub total_steps: usize,
    /// Steps where remaining prompt tokens existed but prefill deferred (`effective_cap < min_bucket`).
    pub prefill_deferred_steps: usize,
    /// Steps where caller supplied `active_decode_rows > max_mixed_step_tokens` (`P2-14`).
    pub decode_rows_over_mixed_cap_steps: usize,
    pub max_chunk_used: usize,
    pub min_chunk_used: usize,
    pub bucket_histogram: BTreeMap<usize, usize>,
    pub tokens_conserved: bool,
    pub steps: Vec<LongPromptDrainStep>,
}

/// Concurrency-adaptive prefill chunker scaling smoothly across `64..=16,384` buckets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptivePrefillChunker {
    config: AdaptiveChunkerConfig,
}

impl AdaptivePrefillChunker {
    /// Constructs a chunker, normalizing buckets and tier order.
    pub fn new(mut config: AdaptiveChunkerConfig) -> Self {
        config.buckets.retain(|&b| b > 0);
        if config.buckets.is_empty() {
            config.buckets = EXTENDED_PREFILL_BUCKETS.to_vec();
        }
        config.buckets.sort_unstable();
        config.buckets.dedup();

        let max_b = *config.buckets.last().unwrap_or(&MAX_EXTENDED_PREFILL_CHUNK);
        config.min_chunk_tokens = config.min_chunk_tokens.max(1).min(max_b);
        config.max_chunk_tokens = config.max_chunk_tokens.max(config.min_chunk_tokens).min(max_b);
        config.max_chunk_idle = config.max_chunk_idle.min(config.max_chunk_tokens);
        if config.max_chunk_with_decode > 0 {
            config.max_chunk_with_decode = config.max_chunk_with_decode.min(config.max_chunk_tokens);
        }
        if config.tiers.is_empty() {
            config.tiers = AdaptiveChunkerConfig::default().tiers;
        }
        config.tiers.sort_by_key(|t| t.max_decode_concurrency);
        for tier in &mut config.tiers {
            tier.max_chunk_tokens = tier.max_chunk_tokens.min(config.max_chunk_tokens);
        }
        Self { config }
    }

    /// Constructs a chunker with the unified T1/T3 Gaudi 2 extended `64..=16,384` ladder.
    pub fn with_defaults() -> Self {
        Self::new(AdaptiveChunkerConfig::default())
    }

    /// Returns the normalized configuration.
    pub fn config(&self) -> &AdaptiveChunkerConfig {
        &self.config
    }

    /// Returns the maximum prefill chunk size permitted for `active_decode_rows`
    /// before applying `max_mixed_step_tokens` and largest-bucket-`<=`-cap snapping.
    pub fn cap_for_concurrency(&self, active_decode_rows: usize) -> usize {
        if active_decode_rows == 0 {
            let tier_val = self
                .config
                .tiers
                .first()
                .filter(|t| t.max_decode_concurrency == 0)
                .map(|t| t.max_chunk_tokens)
                .unwrap_or(self.config.max_chunk_idle);
            return tier_val
                .min(self.config.max_chunk_idle)
                .min(self.config.max_chunk_tokens);
        }

        let mut tier_val = self
            .config
            .tiers
            .last()
            .map(|t| t.max_chunk_tokens)
            .unwrap_or(self.config.min_chunk_tokens);
        for tier in &self.config.tiers {
            if active_decode_rows <= tier.max_decode_concurrency {
                tier_val = tier.max_chunk_tokens;
                break;
            }
        }
        if self.config.max_chunk_with_decode > 0 {
            tier_val = tier_val.min(self.config.max_chunk_with_decode);
        }
        tier_val.min(self.config.max_chunk_tokens)
    }

    /// Returns the **largest** static bucket `<= cap`, or `None` if `cap < smallest_bucket`.
    pub fn largest_bucket_le(&self, cap: usize) -> Option<usize> {
        self.config.buckets.iter().copied().rev().find(|&b| b <= cap)
    }

    /// Returns the **smallest** static bucket `>= tokens`, or `None` if `tokens == 0` or
    /// `tokens > largest_bucket` (never silently clamps down).
    pub fn smallest_bucket_ge(&self, tokens: usize) -> Option<usize> {
        if tokens == 0 {
            return None;
        }
        self.config.buckets.iter().copied().find(|&b| b >= tokens)
    }

    /// Maps `tokens` to the smallest static bucket `>= tokens`, returning `0` when `tokens == 0`
    /// or when `tokens` exceeds the top bucket (never silently under-allocating).
    pub fn select_bucket(&self, tokens: usize) -> usize {
        self.smallest_bucket_ge(tokens).unwrap_or(0)
    }

    /// Selects a single step's prefill chunk following the unified T1/T3 rule (`P1-T3-1`, `P1-X1`):
    /// 1. Compute `effective_cap` from concurrency tier + `max_chunk_with_decode` (if `> 0`)
    ///    and clamp to `mixed_cap.saturating_sub(active_decode_rows)` (if `Some`).
    /// 2. Pick `cap_bucket = largest_bucket_le(effective_cap)`. If `< 64` (i.e. `None`),
    ///    defer prefill (`actual_tokens = 0, padded_bucket = 0`).
    /// 3. If `remaining_tokens >= cap_bucket`, emit `actual = cap_bucket, padded = cap_bucket, pad = 0`.
    /// 4. If `remaining_tokens < cap_bucket`, emit `actual = remaining_tokens` and
    ///    `padded = smallest_bucket_ge(remaining_tokens)` (guaranteed `<= cap_bucket <= effective_cap`,
    ///    so `active_decode_rows + padded_bucket <= max_mixed_step_tokens` ALWAYS holds).
    pub fn select_chunk(
        &self,
        remaining_tokens: usize,
        active_decode_rows: usize,
    ) -> ChunkSelection {
        let mut effective_cap = self.cap_for_concurrency(active_decode_rows);
        let mut decode_exceeds_mixed_cap = false;
        if let Some(mixed_cap) = self.config.max_mixed_step_tokens {
            if active_decode_rows > mixed_cap {
                decode_exceeds_mixed_cap = true;
            }
            let free_rows = mixed_cap.saturating_sub(active_decode_rows);
            effective_cap = effective_cap.min(free_rows);
        }

        let Some(cap_bucket) = self.largest_bucket_le(effective_cap) else {
            return ChunkSelection {
                actual_tokens: 0,
                padded_bucket: 0,
                padding_tokens: 0,
                padding_waste_ratio: 0.0,
                effective_cap_tokens: effective_cap,
                cap_bucket_tokens: 0,
                prefill_deferred: remaining_tokens > 0,
                decode_exceeds_mixed_cap,
                decode_rows_served: active_decode_rows,
            };
        };

        if remaining_tokens == 0 {
            return ChunkSelection {
                actual_tokens: 0,
                padded_bucket: 0,
                padding_tokens: 0,
                padding_waste_ratio: 0.0,
                effective_cap_tokens: effective_cap,
                cap_bucket_tokens: cap_bucket,
                prefill_deferred: false,
                decode_exceeds_mixed_cap,
                decode_rows_served: active_decode_rows,
            };
        }

        let (actual, padded) = if remaining_tokens >= cap_bucket {
            (cap_bucket, cap_bucket)
        } else {
            // Since `remaining_tokens < cap_bucket` and `cap_bucket` is in `self.config.buckets`,
            // `smallest_bucket_ge(remaining_tokens)` is guaranteed `Some(b)` with `b <= cap_bucket`.
            let b = self.smallest_bucket_ge(remaining_tokens).unwrap_or(cap_bucket);
            (remaining_tokens, b)
        };
        let padding = padded.saturating_sub(actual);
        let waste = if padded > 0 {
            padding as f64 / padded as f64
        } else {
            0.0
        };
        ChunkSelection {
            actual_tokens: actual,
            padded_bucket: padded,
            padding_tokens: padding,
            padding_waste_ratio: waste,
            effective_cap_tokens: effective_cap,
            cap_bucket_tokens: cap_bucket,
            prefill_deferred: false,
            decode_exceeds_mixed_cap,
            decode_rows_served: active_decode_rows,
        }
    }

    /// Simulates draining a full prompt at constant `active_decode_rows`.
    pub fn simulate_long_prompt_drain(
        &self,
        prompt_tokens: usize,
        active_decode_rows: usize,
    ) -> LongPromptDrainReport {
        self.simulate_long_prompt_drain_schedule(prompt_tokens, &[], active_decode_rows)
    }

    /// Simulates draining a full prompt under a dynamic per-step decode concurrency schedule.
    ///
    /// Once `step_index >= concurrency_per_step.len()`, `tail_concurrency` is used.
    /// Terminates cleanly (with `tokens_conserved = false`) if prefill is deferred after the
    /// scheduled prefix ends so callers can never hit an infinite loop.
    pub fn simulate_long_prompt_drain_schedule(
        &self,
        prompt_tokens: usize,
        concurrency_per_step: &[usize],
        tail_concurrency: usize,
    ) -> LongPromptDrainReport {
        let mut offset = 0usize;
        let mut step_index = 0usize;
        let mut total_padded = 0usize;
        let mut total_padding = 0usize;
        let mut max_chunk = 0usize;
        let mut min_chunk = usize::MAX;
        let mut prefill_deferred_steps = 0usize;
        let mut decode_rows_over_mixed_cap_steps = 0usize;
        let mut histogram: BTreeMap<usize, usize> = BTreeMap::new();
        let mut steps = Vec::new();
        let mut contiguous = true;

        while offset < prompt_tokens {
            let active_decode = concurrency_per_step
                .get(step_index)
                .copied()
                .unwrap_or(tail_concurrency);
            let remaining = prompt_tokens - offset;
            let sel = self.select_chunk(remaining, active_decode);
            if sel.decode_exceeds_mixed_cap {
                decode_rows_over_mixed_cap_steps += 1;
            }
            if sel.actual_tokens == 0 {
                if sel.prefill_deferred {
                    prefill_deferred_steps += 1;
                }
                steps.push(LongPromptDrainStep {
                    step_index,
                    active_decode_rows: active_decode,
                    offset_start: offset,
                    actual_tokens: 0,
                    padded_bucket: 0,
                    padding_tokens: 0,
                    remaining_after: remaining,
                });
                if step_index >= concurrency_per_step.len() {
                    break;
                }
                step_index += 1;
                continue;
            }

            if let Some(prev) = steps.last()
                && prev.offset_start + prev.actual_tokens != offset
            {
                contiguous = false;
            }

            let next_offset = offset + sel.actual_tokens;
            let remaining_after = prompt_tokens - next_offset;
            total_padded += sel.padded_bucket;
            total_padding += sel.padding_tokens;
            max_chunk = max_chunk.max(sel.actual_tokens);
            min_chunk = min_chunk.min(sel.actual_tokens);
            *histogram.entry(sel.padded_bucket).or_insert(0) += 1;

            steps.push(LongPromptDrainStep {
                step_index,
                active_decode_rows: active_decode,
                offset_start: offset,
                actual_tokens: sel.actual_tokens,
                padded_bucket: sel.padded_bucket,
                padding_tokens: sel.padding_tokens,
                remaining_after,
            });
            offset = next_offset;
            step_index += 1;
        }

        if max_chunk == 0 {
            min_chunk = 0;
        }
        let overhead = if total_padded > 0 {
            total_padding as f64 / total_padded as f64
        } else {
            0.0
        };
        let summed: usize = steps.iter().map(|s| s.actual_tokens).sum();
        let tokens_conserved = contiguous && offset == prompt_tokens && summed == prompt_tokens;

        LongPromptDrainReport {
            prompt_tokens,
            exceeds_practical_context_cap: prompt_tokens > PRACTICAL_MAX_CONTEXT_TOKENS,
            total_tokens_consumed: offset,
            total_padded_tokens: total_padded,
            total_padding_tokens: total_padding,
            padding_overhead_ratio: overhead,
            total_steps: steps.len(),
            prefill_deferred_steps,
            decode_rows_over_mixed_cap_steps,
            max_chunk_used: max_chunk,
            min_chunk_used: min_chunk,
            bucket_histogram: histogram,
            tokens_conserved,
            steps,
        }
    }
}

// ============================================================================
// 3. Context-Parallel Prefill Plan (CP1 / CP2 / CP4 / CP8 Zig-Zag)
// ============================================================================

/// Contiguous global token span `[start_token, end_token)` assigned to a CP rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpTokenSpan {
    pub chunk_index: usize,
    pub start_token: usize,
    pub end_token: usize,
    pub real_end_token: usize,
    pub padded_token_count: usize,
    pub real_token_count: usize,
    /// Exact causal attention pairs `sum_{t=start}^{end-1} (t + 1)` over the padded span.
    pub padded_causal_pair_units: u128,
    /// Exact causal attention pairs over unpadded real tokens in this span.
    pub real_causal_pair_units: u128,
}

/// Complete token assignment for a single Context-Parallel rank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpRankPartition {
    pub rank: usize,
    pub spans: Vec<CpTokenSpan>,
    pub real_tokens: usize,
    pub padded_tokens: usize,
    pub real_causal_pairs: u128,
    pub padded_causal_pairs: u128,
}

/// Balanced zig-zag (striped ring-attention) causal prefill partition plan.
///
/// For `cp_size in {2, 4, 8}`, divides `padded_seq_len` into `2 * cp_size` equal chunks
/// of length `L` and assigns rank `r` chunk `r` plus mirrored chunk `2 * cp_size - 1 - r`.
/// Because `P(r) + P(2*cp - 1 - r) = L * (padded_seq_len + 1)` is strictly independent of `r`,
/// every rank computes the **exact same number of causal attention pairs (`0.0%` imbalance)**.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextParallelPrefillPlan {
    pub cp_size: usize,
    pub seq_len: usize,
    pub block_grain: usize,
    pub padded_seq_len: usize,
    pub chunk_tokens: usize,
    pub ring_steps: usize,
    pub total_real_causal_pairs: u128,
    pub total_padded_causal_pairs: u128,
    pub real_flop_imbalance_pct: f64,
    pub padded_flop_imbalance_pct: f64,
    pub rank_partitions: Vec<CpRankPartition>,
}

impl ContextParallelPrefillPlan {
    /// Builds a balanced zig-zag CP prefill partition for `cp_size in {1, 2, 4, 8}`.
    pub fn build(seq_len: usize, cp_size: usize, block_grain: usize) -> Result<Self, String> {
        if !SUPPORTED_CP_SIZES.contains(&cp_size) {
            return Err(format!(
                "unsupported cp_size={cp_size}; expected one of {:?}",
                SUPPORTED_CP_SIZES
            ));
        }
        if block_grain == 0 {
            return Err("block_grain must be >= 1".to_string());
        }

        let num_chunks = if cp_size == 1 { 1 } else { 2 * cp_size };
        let align_unit = num_chunks
            .checked_mul(block_grain)
            .ok_or_else(|| "overflow computing CP alignment unit".to_string())?;
        let padded_seq_len = if seq_len == 0 {
            0
        } else {
            let rem = seq_len % align_unit;
            if rem == 0 {
                seq_len
            } else {
                seq_len
                    .checked_add(align_unit - rem)
                    .ok_or_else(|| "overflow computing padded_seq_len".to_string())?
            }
        };
        let chunk_tokens = padded_seq_len / num_chunks;

        let make_span = |chunk_index: usize| -> CpTokenSpan {
            let start = chunk_index * chunk_tokens;
            let end = start + chunk_tokens;
            let real_end = end.min(seq_len).max(start);
            let real_count = real_end - start;
            CpTokenSpan {
                chunk_index,
                start_token: start,
                end_token: end,
                real_end_token: real_end,
                padded_token_count: chunk_tokens,
                real_token_count: real_count,
                padded_causal_pair_units: causal_pair_sum(start, end),
                real_causal_pair_units: causal_pair_sum(start, real_end),
            }
        };

        let mut rank_partitions = Vec::with_capacity(cp_size);
        for rank in 0..cp_size {
            let spans = if cp_size == 1 {
                vec![make_span(0)]
            } else {
                let mirror = 2 * cp_size - 1 - rank;
                vec![make_span(rank), make_span(mirror)]
            };
            let real_tokens = spans.iter().map(|s| s.real_token_count).sum();
            let padded_tokens = spans.iter().map(|s| s.padded_token_count).sum();
            let real_causal_pairs = spans.iter().map(|s| s.real_causal_pair_units).sum();
            let padded_causal_pairs = spans.iter().map(|s| s.padded_causal_pair_units).sum();
            rank_partitions.push(CpRankPartition {
                rank,
                spans,
                real_tokens,
                padded_tokens,
                real_causal_pairs,
                padded_causal_pairs,
            });
        }

        let total_real_causal_pairs = causal_pair_sum(0, seq_len);
        let total_padded_causal_pairs = causal_pair_sum(0, padded_seq_len);
        let real_flop_imbalance_pct =
            compute_imbalance_pct(rank_partitions.iter().map(|p| p.real_causal_pairs));
        let padded_flop_imbalance_pct =
            compute_imbalance_pct(rank_partitions.iter().map(|p| p.padded_causal_pairs));

        Ok(Self {
            cp_size,
            seq_len,
            block_grain,
            padded_seq_len,
            chunk_tokens,
            ring_steps: cp_size.saturating_sub(1),
            total_real_causal_pairs,
            total_padded_causal_pairs,
            real_flop_imbalance_pct,
            padded_flop_imbalance_pct,
            rank_partitions,
        })
    }

    /// Verifies that the partitioned spans form an exact disjoint cover of `[0, padded_seq_len)`
    /// and sum exactly to `seq_len` real tokens and `total_real_causal_pairs`.
    pub fn verify_bijection(&self) -> bool {
        let mut intervals: Vec<(usize, usize)> = self
            .rank_partitions
            .iter()
            .flat_map(|p| p.spans.iter().map(|s| (s.start_token, s.end_token)))
            .collect();
        intervals.sort_unstable();

        let mut cursor = 0usize;
        for (start, end) in intervals {
            if start != cursor || end < start {
                return false;
            }
            cursor = end;
        }
        let real_sum: usize = self.rank_partitions.iter().map(|p| p.real_tokens).sum();
        let real_pairs: u128 = self.rank_partitions.iter().map(|p| p.real_causal_pairs).sum();
        let pad_pairs: u128 = self
            .rank_partitions
            .iter()
            .map(|p| p.padded_causal_pairs)
            .sum();
        cursor == self.padded_seq_len
            && real_sum == self.seq_len
            && real_pairs == self.total_real_causal_pairs
            && pad_pairs == self.total_padded_causal_pairs
    }

    /// Returns `(send_to_rank, recv_from_rank)` for unidirectional ring KV exchange.
    pub fn ring_kv_send_recv_peers(&self, rank: usize) -> Option<(usize, usize)> {
        if rank >= self.cp_size || self.cp_size == 0 {
            return None;
        }
        let send_to = (rank + 1) % self.cp_size;
        let recv_from = (rank + self.cp_size - 1) % self.cp_size;
        Some((send_to, recv_from))
    }
}

/// Exact integer sum `sum_{t=start}^{end-1} (t + 1)`.
fn causal_pair_sum(start: usize, end: usize) -> u128 {
    if end <= start {
        return 0;
    }
    let count = (end - start) as u128;
    let first = (start + 1) as u128;
    let last = end as u128;
    count * (first + last) / 2
}

fn compute_imbalance_pct(values: impl Iterator<Item = u128>) -> f64 {
    let mut min_v = u128::MAX;
    let mut max_v = 0u128;
    let mut sum_v = 0u128;
    let mut count = 0usize;
    for v in values {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        sum_v += v;
        count += 1;
    }
    if count == 0 || sum_v == 0 {
        return 0.0;
    }
    let mean = sum_v as f64 / count as f64;
    ((max_v - min_v) as f64 / mean) * 100.0
}

// ============================================================================
// 4. DFly2 Shared Sparse Draft Plan (Zero Own KV + Freshness Generation, P2-15)
// ============================================================================

/// KV geometry of a hypothetical separate standalone drafter, used to compute honest
/// `drafter_kv_bytes_avoided` instead of assuming a drafter equals the full target model (`P2-15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrafterKvGeometry {
    pub num_layers: usize,
    pub bytes_per_token_per_layer: usize,
}

impl DrafterKvGeometry {
    /// Total KV HBM bytes a separate drafter of this geometry would allocate at `context_len`.
    pub fn bytes_for_context(self, context_len: usize) -> u64 {
        (context_len as u64)
            .saturating_mul(self.num_layers as u64)
            .saturating_mul(self.bytes_per_token_per_layer as u64)
    }
}

/// Read-only descriptor of an existing target-model paged KV block table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetKvTableRef {
    pub seq_id: u64,
    pub context_len: usize,
    pub block_size_tokens: usize,
    pub num_layers: usize,
    pub bytes_per_token_per_layer: usize,
    pub target_block_table_id: u64,
    /// Monotonic generation bumped on any KV block eviction, swap, or truncation (`P2-15`).
    pub block_table_generation: u64,
    /// Optional explicit physical block IDs backing logical blocks `0..num_logical_blocks`.
    pub target_block_ids: Vec<u32>,
}

impl TargetKvTableRef {
    /// Number of logical KV pages required to back `context_len`.
    pub fn num_logical_blocks(&self) -> usize {
        if self.context_len == 0 || self.block_size_tokens == 0 {
            return 0;
        }
        self.context_len.div_ceil(self.block_size_tokens)
    }

    /// Total target KV HBM footprint (bytes) across all layers for this sequence.
    pub fn target_kv_hbm_bytes(&self) -> u64 {
        (self.context_len as u64)
            .saturating_mul(self.num_layers as u64)
            .saturating_mul(self.bytes_per_token_per_layer as u64)
    }
}

/// Zero-extra-KV-HBM sparse drafter metadata plan (`DFly2`).
///
/// NOTE (`P2-15`): `extra_draft_kv_bytes == 0` holds specifically for a **zero-own-KV drafter**
/// that aliases the target model's KV block table read-only and consumes the target's Dynamic
/// Sparse Attention (DSA) `top_k` selected indices in place. Callers MUST check
/// [`is_fresh_for_generation`](Self::is_fresh_for_generation) before dispatching against cached
/// block IDs so evicted target blocks are refreshed rather than silently hurting draft acceptance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DFly2SharedSparseDraftPlan {
    pub seq_id: u64,
    pub context_len: usize,
    pub block_size_tokens: usize,
    pub num_logical_blocks: usize,
    pub shared_target_block_table_id: u64,
    /// Snapshot of the target block table generation for eviction freshness checking (`P2-15`).
    pub block_table_generation: u64,
    pub shared_block_table_readonly: bool,
    pub dsa_top_k_tokens: usize,
    pub selected_token_indices: Vec<u32>,
    pub selected_physical_blocks: Vec<u32>,
    pub target_kv_hbm_bytes: u64,
    /// `0` bytes for a zero-own-KV drafter aliasing the target KV block table read-only.
    pub extra_draft_kv_bytes: u64,
    /// Honest KV HBM bytes avoided relative to a separate drafter of `drafter_geometry`
    /// (`0` if caller did not supply an explicit baseline `DrafterKvGeometry`, never falsely
    /// equating a lightweight drafter's cache to the full target model's KV cache).
    pub drafter_kv_bytes_avoided: u64,
    /// Ephemeral byte size of the shared `u32` DSA `top_k` index buffer (`top_k * 4` B).
    pub shared_dsa_index_bytes: u64,
    /// Attention KV read speedup during drafting (`context_len / dsa_top_k_tokens`).
    pub draft_kv_read_reduction_ratio: f64,
}

impl DFly2SharedSparseDraftPlan {
    /// Returns `true` iff the target block table has not been evicted/reallocated since planning.
    pub fn is_fresh_for_generation(&self, current_generation: u64) -> bool {
        self.block_table_generation == current_generation
    }

    /// Builds an exact shared sparse draft plan from target KV metadata and DSA `top_k` indices.
    ///
    /// Pass `baseline_drafter_kv = Some(geom)` to compute exact `drafter_kv_bytes_avoided`
    /// for a specific baseline standalone drafter (or `None` to leave it `0`).
    /// Rejects out-of-range indices (`idx >= target.context_len`) or incomplete physical block
    /// tables when `target.target_block_ids` is non-empty.
    pub fn from_dsa_selection(
        target: &TargetKvTableRef,
        dsa_top_k_indices: &[u32],
        max_top_k: usize,
        baseline_drafter_kv: Option<DrafterKvGeometry>,
    ) -> Result<Self, String> {
        if target.block_size_tokens == 0 {
            return Err("block_size_tokens must be >= 1".to_string());
        }
        let num_logical_blocks = target.num_logical_blocks();
        if !target.target_block_ids.is_empty() && target.target_block_ids.len() < num_logical_blocks
        {
            return Err(format!(
                "target_block_ids len {} < required logical blocks {}",
                target.target_block_ids.len(),
                num_logical_blocks
            ));
        }

        let effective_cap = max_top_k.min(target.context_len);
        let mut unique_tokens = BTreeSet::new();
        for &tok in dsa_top_k_indices {
            if (tok as usize) >= target.context_len {
                return Err(format!(
                    "DSA index {tok} out of bounds for context_len={}",
                    target.context_len
                ));
            }
            unique_tokens.insert(tok);
            if unique_tokens.len() == effective_cap {
                break;
            }
        }
        let selected_token_indices: Vec<u32> = unique_tokens.into_iter().collect();

        let mut phys_set = BTreeSet::new();
        for &tok in &selected_token_indices {
            let logical_blk = (tok as usize) / target.block_size_tokens;
            let phys_id = if target.target_block_ids.is_empty() {
                logical_blk as u32
            } else {
                target.target_block_ids[logical_blk]
            };
            phys_set.insert(phys_id);
        }
        let selected_physical_blocks: Vec<u32> = phys_set.into_iter().collect();

        let target_bytes = target.target_kv_hbm_bytes();
        let avoided_bytes = baseline_drafter_kv
            .map(|g| g.bytes_for_context(target.context_len))
            .unwrap_or(0);
        let dsa_k = selected_token_indices.len();
        let read_ratio = if dsa_k > 0 {
            target.context_len as f64 / dsa_k as f64
        } else {
            1.0
        };

        Ok(Self {
            seq_id: target.seq_id,
            context_len: target.context_len,
            block_size_tokens: target.block_size_tokens,
            num_logical_blocks,
            shared_target_block_table_id: target.target_block_table_id,
            block_table_generation: target.block_table_generation,
            shared_block_table_readonly: true,
            dsa_top_k_tokens: dsa_k,
            selected_token_indices,
            selected_physical_blocks,
            target_kv_hbm_bytes: target_bytes,
            extra_draft_kv_bytes: 0,
            drafter_kv_bytes_avoided: avoided_bytes,
            shared_dsa_index_bytes: (dsa_k as u64).saturating_mul(4),
            draft_kv_read_reduction_ratio: read_ratio,
        })
    }

    /// Lightweight metadata-only plan for capacity estimation at `130K`, `512K`, `1M+` contexts
    /// without allocating a full `selected_token_indices` vector.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_for_context(
        seq_id: u64,
        context_len: usize,
        block_size_tokens: usize,
        target_num_layers: usize,
        target_bytes_per_token_per_layer: usize,
        requested_top_k: usize,
        target_block_table_id: u64,
        block_table_generation: u64,
        baseline_drafter_kv: Option<DrafterKvGeometry>,
    ) -> Self {
        let blk = block_size_tokens.max(1);
        let num_logical_blocks = if context_len == 0 {
            0
        } else {
            context_len.div_ceil(blk)
        };
        let target_bytes = (context_len as u64)
            .saturating_mul(target_num_layers as u64)
            .saturating_mul(target_bytes_per_token_per_layer as u64);
        let avoided_bytes = baseline_drafter_kv
            .map(|g| g.bytes_for_context(context_len))
            .unwrap_or(0);
        let dsa_k = requested_top_k.min(context_len);
        let read_ratio = if dsa_k > 0 {
            context_len as f64 / dsa_k as f64
        } else {
            1.0
        };
        Self {
            seq_id,
            context_len,
            block_size_tokens: blk,
            num_logical_blocks,
            shared_target_block_table_id: target_block_table_id,
            block_table_generation,
            shared_block_table_readonly: true,
            dsa_top_k_tokens: dsa_k,
            selected_token_indices: Vec::new(),
            selected_physical_blocks: Vec::new(),
            target_kv_hbm_bytes: target_bytes,
            extra_draft_kv_bytes: 0,
            drafter_kv_bytes_avoided: avoided_bytes,
            shared_dsa_index_bytes: (dsa_k as u64).saturating_mul(4),
            draft_kv_read_reduction_ratio: read_ratio,
        }
    }
}

// ============================================================================
// 5. Cascade Prefix Group Planner & Incremental Trie Cache (P1-T3-2, P1-T3-3)
// ============================================================================

/// Configuration for [`CascadePrefixGroupPlanner`] and [`CascadePrefixTrieCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CascadePrefixConfig {
    /// Tokens per prefix hash block (default `128`).
    pub block_tokens: usize,
    /// Minimum shared prefix tokens required to form a cascade group (default `512`).
    pub min_shared_tokens: usize,
    /// Minimum concurrent decode lanes required to form a cascade group (default `2`).
    pub min_group_size: usize,
    /// Optional cap on prefix walk depth in blocks (`P1-T3-3`). `None` walks all usable blocks;
    /// `Some(k)` caps matching at `k * block_tokens` tokens to bound worst-case trie work.
    pub max_walk_depth: Option<usize>,
}

impl Default for CascadePrefixConfig {
    fn default() -> Self {
        Self {
            block_tokens: DEFAULT_BLOCK_GRAIN_TOKENS,
            min_shared_tokens: DEFAULT_CASCADE_MIN_SHARED_TOKENS,
            min_group_size: DEFAULT_CASCADE_MIN_GROUP_SIZE,
            max_walk_depth: None,
        }
    }
}

/// Active decode sequence prefix descriptor supplied to [`CascadePrefixGroupPlanner`].
///
/// **Safety (`P1-T3-2`):** Both `prefix_block_hashes` AND `prefix_block_ids` (physical KV
/// block IDs) MUST match at every prefix block from block `0` upward. A 64-bit hash collision
/// with distinct physical block IDs can NEVER alias unrelated KV pages. If `prefix_block_ids`
/// is shorter than `prefix_block_hashes` (including empty), matching fails closed at the
/// shorter length.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeSequencePrefix {
    pub seq_id: u64,
    pub total_tokens: usize,
    /// Prefix block hashes from block `0` upward.
    pub prefix_block_hashes: Vec<u64>,
    /// Physical KV block IDs aligned 1-to-1 with `prefix_block_hashes` (`P1-T3-2`).
    pub prefix_block_ids: Vec<u32>,
}

impl DecodeSequencePrefix {
    /// Creates a sequence descriptor pairing prefix hashes with exact physical KV block IDs.
    pub fn new(
        seq_id: u64,
        total_tokens: usize,
        prefix_block_hashes: Vec<u64>,
        prefix_block_ids: Vec<u32>,
    ) -> Self {
        Self {
            seq_id,
            total_tokens,
            prefix_block_hashes,
            prefix_block_ids,
        }
    }

    fn usable_blocks(&self, config: CascadePrefixConfig) -> usize {
        let full = self.total_tokens / config.block_tokens;
        let paired = self.prefix_block_hashes.len().min(self.prefix_block_ids.len());
        let base = full.min(paired);
        match config.max_walk_depth {
            Some(cap) => base.min(cap),
            None => base,
        }
    }
}

/// One grouped set of decode lanes executed via a single shared-prefix cascade read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadePrefixGroup {
    pub group_id: usize,
    pub shared_prefix_blocks: usize,
    pub shared_prefix_tokens: usize,
    pub prefix_tail_hash: u64,
    /// Exact physical KV block ID of the deepest shared prefix block (`P1-T3-2`).
    pub prefix_tail_block_id: u32,
    pub member_seq_ids: Vec<u64>,
    pub suffix_tokens_per_seq: Vec<usize>,
    pub unshared_kv_tokens_read: u64,
    pub cascade_kv_tokens_read: u64,
    pub shared_span_reduction_ratio: f64,
    pub group_total_reduction_ratio: f64,
}

/// Batch-wide cascade prefix partition and exact HBM KV bandwidth savings accounting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadePrefixPlan {
    pub groups: Vec<CascadePrefixGroup>,
    pub ungrouped_seq_ids: Vec<u64>,
    pub total_sequences: usize,
    /// Count of sequences whose `prefix_block_hashes.len() != prefix_block_ids.len()`
    /// (matched fail-closed only up to the shorter slice length).
    pub mismatched_metadata_seqs: usize,
    pub bytes_per_kv_token: u64,
    pub baseline_kv_tokens_read: u64,
    pub cascade_kv_tokens_read: u64,
    pub saved_kv_tokens_read: u64,
    pub baseline_kv_bytes_read: u64,
    pub cascade_kv_bytes_read: u64,
    pub saved_kv_bytes_read: u64,
    pub total_kv_bandwidth_reduction_ratio: f64,
    pub shared_span_max_reduction_ratio: f64,
}

type PrefixEdgeKey = (u64, u32); // (block_hash, physical_block_id)

#[derive(Default)]
struct CachedTrieNode {
    depth: usize,
    parent: Option<usize>,
    block_hash: u64,
    block_id: u32,
    children: HashMap<PrefixEdgeKey, usize>,
    members: BTreeSet<u64>,
}

struct CachedSeqEntry {
    prefix_version: u64,
    indexed_blocks: usize,
    tail_node: usize,
    tail_key: Option<PrefixEdgeKey>,
}

/// Cache efficiency counters for [`CascadePrefixTrieCache`] (`P1-T3-3`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CascadePrefixTrieCacheStats {
    pub last_generation: u64,
    pub last_step_cache_hits: usize,
    pub last_step_incremental_appends: usize,
    pub last_step_full_inserts: usize,
    pub last_step_nodes_inserted: usize,
    pub last_step_retired_sequences: usize,
    pub total_allocated_nodes: usize,
    pub free_list_nodes: usize,
    pub active_sequences: usize,
}

/// Incremental, generation-keyed prefix trie cache eliminating full per-step trie rebuilds
/// across decode steps (`P1-T3-3`), while enforcing exact `(block_hash, physical_block_id)`
/// equality at every block (`P1-T3-2`). Empty branches are pruned bottom-up on removal and
/// recycled via `free_nodes` so arena memory stays bounded under continuous traffic (`N-1`).
pub struct CascadePrefixTrieCache {
    config: CascadePrefixConfig,
    nodes: Vec<CachedTrieNode>,
    free_nodes: Vec<usize>,
    seqs: HashMap<u64, CachedSeqEntry>,
    /// Nodes whose `depth >= min_blocks` and currently hold `members.len() >= min_group_size`.
    eligible_nodes: BTreeSet<usize>,
    stats: CascadePrefixTrieCacheStats,
}

impl CascadePrefixTrieCache {
    /// Creates an empty incremental trie cache with normalized config.
    pub fn new(mut config: CascadePrefixConfig) -> Self {
        config.block_tokens = config.block_tokens.max(1);
        config.min_group_size = config.min_group_size.max(2);
        Self {
            config,
            nodes: vec![CachedTrieNode::default()],
            free_nodes: Vec::new(),
            seqs: HashMap::new(),
            eligible_nodes: BTreeSet::new(),
            stats: CascadePrefixTrieCacheStats {
                total_allocated_nodes: 1,
                ..Default::default()
            },
        }
    }

    /// Creates a cache using default config (`block_tokens=128`, `min_shared_tokens=512`, `min_group_size=2`).
    pub fn with_defaults() -> Self {
        Self::new(CascadePrefixConfig::default())
    }

    /// Returns the cache configuration.
    pub fn config(&self) -> &CascadePrefixConfig {
        &self.config
    }

    /// Returns cache hit/allocation statistics from the most recent `plan_cached` call.
    pub fn stats(&self) -> CascadePrefixTrieCacheStats {
        self.stats
    }

    /// Resets the entire trie arena (e.g., after major pool compaction).
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.push(CachedTrieNode::default());
        self.free_nodes.clear();
        self.seqs.clear();
        self.eligible_nodes.clear();
        self.stats = CascadePrefixTrieCacheStats {
            total_allocated_nodes: 1,
            free_list_nodes: 0,
            ..Default::default()
        };
    }

    fn min_blocks(&self) -> usize {
        if self.config.min_shared_tokens == 0 {
            1
        } else {
            self.config.min_shared_tokens.div_ceil(self.config.block_tokens)
        }
    }

    /// Removes a sequence from all cached trie nodes along its root-to-tail path,
    /// pruning empty leaf nodes bottom-up and returning them to the arena free list (`N-1`).
    pub fn remove_sequence(&mut self, seq_id: u64) -> bool {
        let Some(entry) = self.seqs.remove(&seq_id) else {
            return false;
        };
        let min_group = self.config.min_group_size;
        let mut cur = entry.tail_node;
        while cur != 0 {
            let (parent, reclaim_key) = {
                let node = &mut self.nodes[cur];
                node.members.remove(&seq_id);
                if node.members.len() < min_group {
                    self.eligible_nodes.remove(&cur);
                }
                let p = node.parent.unwrap_or(0);
                let reclaim = if node.members.is_empty() && node.children.is_empty() {
                    Some((node.block_hash, node.block_id))
                } else {
                    None
                };
                (p, reclaim)
            };
            if let Some(edge_key) = reclaim_key {
                self.nodes[parent].children.remove(&edge_key);
                self.nodes[cur] = CachedTrieNode::default();
                self.free_nodes.push(cur);
            }
            cur = parent;
        }
        true
    }

    /// Incrementally synchronizes one sequence against the cached trie.
    ///
    /// Callers MUST bump `prefix_version` whenever an already-indexed prefix block is evicted,
    /// swapped to a new physical `block_id`, or rolled back. For normal decode growth (same
    /// `prefix_version`, `new_usable >= old_usable`), only the newly completed tail blocks are
    /// inserted (`O(delta_blocks)`, typically `0` on intra-block decode steps).
    /// As an extra defense-in-depth check, `tail_key` at `old_usable - 1` is also verified.
    pub fn upsert_sequence(&mut self, seq: &DecodeSequencePrefix, prefix_version: u64) {
        let usable = seq.usable_blocks(self.config);
        let min_blocks = self.min_blocks();
        let min_group = self.config.min_group_size;

        if let Some(existing) = self.seqs.get(&seq.seq_id) {
            let tail_matches = match existing.tail_key {
                None => true,
                Some(prev_key) => {
                    usable >= existing.indexed_blocks
                        && existing.indexed_blocks > 0
                        && (
                            seq.prefix_block_hashes[existing.indexed_blocks - 1],
                            seq.prefix_block_ids[existing.indexed_blocks - 1],
                        ) == prev_key
                }
            };
            if existing.prefix_version == prefix_version
                && usable >= existing.indexed_blocks
                && tail_matches
            {
                if usable == existing.indexed_blocks {
                    self.stats.last_step_cache_hits += 1;
                    return;
                }
                // Incremental append of newly completed blocks only.
                let start = existing.indexed_blocks;
                let mut cur = existing.tail_node;
                for d in start..usable {
                    let key = (seq.prefix_block_hashes[d], seq.prefix_block_ids[d]);
                    cur = self.step_or_alloc(cur, d + 1, key);
                    let node = &mut self.nodes[cur];
                    node.members.insert(seq.seq_id);
                    if node.depth >= min_blocks && node.members.len() >= min_group {
                        self.eligible_nodes.insert(cur);
                    }
                }
                let tail_key = if usable > 0 {
                    Some((
                        seq.prefix_block_hashes[usable - 1],
                        seq.prefix_block_ids[usable - 1],
                    ))
                } else {
                    None
                };
                if let Some(entry) = self.seqs.get_mut(&seq.seq_id) {
                    entry.indexed_blocks = usable;
                    entry.tail_node = cur;
                    entry.tail_key = tail_key;
                }
                self.stats.last_step_incremental_appends += 1;
                return;
            }
            // Version changed, truncated, or tail physical block changed -> retract & re-insert.
            self.remove_sequence(seq.seq_id);
        }

        let mut cur = 0usize;
        for d in 0..usable {
            let key = (seq.prefix_block_hashes[d], seq.prefix_block_ids[d]);
            cur = self.step_or_alloc(cur, d + 1, key);
            let node = &mut self.nodes[cur];
            node.members.insert(seq.seq_id);
            if node.depth >= min_blocks && node.members.len() >= min_group {
                self.eligible_nodes.insert(cur);
            }
        }
        let tail_key = if usable > 0 {
            Some((
                seq.prefix_block_hashes[usable - 1],
                seq.prefix_block_ids[usable - 1],
            ))
        } else {
            None
        };
        self.seqs.insert(
            seq.seq_id,
            CachedSeqEntry {
                prefix_version,
                indexed_blocks: usable,
                tail_node: cur,
                tail_key,
            },
        );
        self.stats.last_step_full_inserts += 1;
    }

    fn step_or_alloc(&mut self, parent: usize, depth: usize, key: PrefixEdgeKey) -> usize {
        if let Some(&child) = self.nodes[parent].children.get(&key) {
            return child;
        }
        let fresh = CachedTrieNode {
            depth,
            parent: Some(parent),
            block_hash: key.0,
            block_id: key.1,
            children: HashMap::new(),
            members: BTreeSet::new(),
        };
        let id = if let Some(reused) = self.free_nodes.pop() {
            self.nodes[reused] = fresh;
            reused
        } else {
            let next = self.nodes.len();
            self.nodes.push(fresh);
            next
        };
        self.nodes[parent].children.insert(key, id);
        self.stats.last_step_nodes_inserted += 1;
        id
    }

    /// Synchronizes the active decode batch against the cached trie and computes the exact
    /// bandwidth-optimal [`CascadePrefixPlan`].
    ///
    /// `seq_prefix_versions` is parallel to `sequences` (if shorter, missing entries default to `0`).
    pub fn plan_cached(
        &mut self,
        sequences: &[DecodeSequencePrefix],
        seq_prefix_versions: &[u64],
        batch_generation: u64,
        bytes_per_kv_token: u64,
    ) -> CascadePrefixPlan {
        self.stats.last_generation = batch_generation;
        self.stats.last_step_cache_hits = 0;
        self.stats.last_step_incremental_appends = 0;
        self.stats.last_step_full_inserts = 0;
        self.stats.last_step_nodes_inserted = 0;
        self.stats.last_step_retired_sequences = 0;

        let active_ids: HashSet<u64> = sequences.iter().map(|s| s.seq_id).collect();
        let retired: Vec<u64> = self
            .seqs
            .keys()
            .copied()
            .filter(|id| !active_ids.contains(id))
            .collect();
        for id in retired {
            if self.remove_sequence(id) {
                self.stats.last_step_retired_sequences += 1;
            }
        }

        let mut mismatched_metadata_seqs = 0usize;
        let mut seq_by_id: HashMap<u64, &DecodeSequencePrefix> =
            HashMap::with_capacity(sequences.len());
        for (i, seq) in sequences.iter().enumerate() {
            if seq.prefix_block_hashes.len() != seq.prefix_block_ids.len() {
                mismatched_metadata_seqs += 1;
            }
            let ver = seq_prefix_versions.get(i).copied().unwrap_or(0);
            self.upsert_sequence(seq, ver);
            seq_by_id.insert(seq.seq_id, seq);
        }

        self.stats.total_allocated_nodes = self.nodes.len();
        self.stats.free_list_nodes = self.free_nodes.len();
        self.stats.active_sequences = self.seqs.len();

        let n = sequences.len();
        if n == 0 {
            return empty_cascade_plan(bytes_per_kv_token);
        }

        let candidate_ids: Vec<usize> = self.eligible_nodes.iter().copied().collect();
        let mut assigned: HashSet<u64> = HashSet::with_capacity(n);
        let mut groups = Vec::new();

        loop {
            let mut best: Option<(u128, usize, usize, u64, usize)> = None;
            for &node_id in &candidate_ids {
                let node = &self.nodes[node_id];
                let mut active_count = 0usize;
                let mut min_seq_id = u64::MAX;
                for &sid in &node.members {
                    if !assigned.contains(&sid) {
                        active_count += 1;
                        min_seq_id = min_seq_id.min(sid);
                    }
                }
                if active_count < self.config.min_group_size {
                    continue;
                }
                let shared_tokens = (node.depth as u128) * (self.config.block_tokens as u128);
                let saved = ((active_count - 1) as u128) * shared_tokens;
                let key = (saved, node.depth, active_count, min_seq_id, node_id);
                let is_better = match best {
                    None => true,
                    Some(prev) => compare_candidate(key, prev) == Ordering::Greater,
                };
                if is_better {
                    best = Some(key);
                }
            }

            let Some((_, _, _, _, best_node_id)) = best else {
                break;
            };

            let node = &self.nodes[best_node_id];
            let member_seq_ids: Vec<u64> = node
                .members
                .iter()
                .copied()
                .filter(|sid| !assigned.contains(sid))
                .collect();
            for &sid in &member_seq_ids {
                assigned.insert(sid);
            }

            let shared_blocks = node.depth;
            let shared_tokens = shared_blocks * self.config.block_tokens;
            let mut suffix_tokens_per_seq = Vec::with_capacity(member_seq_ids.len());
            let mut unshared_read = 0u64;
            let mut suffix_sum = 0u64;
            for &sid in &member_seq_ids {
                let total_toks = seq_by_id.get(&sid).map(|s| s.total_tokens).unwrap_or(0);
                let suffix = total_toks.saturating_sub(shared_tokens);
                suffix_tokens_per_seq.push(suffix);
                unshared_read = unshared_read.saturating_add(total_toks as u64);
                suffix_sum = suffix_sum.saturating_add(suffix as u64);
            }
            let cascade_read = (shared_tokens as u64).saturating_add(suffix_sum);
            let shared_ratio = member_seq_ids.len() as f64;
            let group_ratio = if cascade_read > 0 {
                unshared_read as f64 / cascade_read as f64
            } else {
                1.0
            };

            groups.push(CascadePrefixGroup {
                group_id: groups.len(),
                shared_prefix_blocks: shared_blocks,
                shared_prefix_tokens: shared_tokens,
                prefix_tail_hash: node.block_hash,
                prefix_tail_block_id: node.block_id,
                member_seq_ids,
                suffix_tokens_per_seq,
                unshared_kv_tokens_read: unshared_read,
                cascade_kv_tokens_read: cascade_read,
                shared_span_reduction_ratio: shared_ratio,
                group_total_reduction_ratio: group_ratio,
            });
        }

        let mut ungrouped_seq_ids = Vec::new();
        let mut ungrouped_read = 0u64;
        for seq in sequences {
            if !assigned.contains(&seq.seq_id) {
                ungrouped_seq_ids.push(seq.seq_id);
                ungrouped_read = ungrouped_read.saturating_add(seq.total_tokens as u64);
            }
        }
        ungrouped_seq_ids.sort_unstable();

        let baseline_tokens: u64 = sequences
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.total_tokens as u64));
        let grouped_cascade: u64 = groups
            .iter()
            .fold(0u64, |acc, g| acc.saturating_add(g.cascade_kv_tokens_read));
        let cascade_tokens = grouped_cascade.saturating_add(ungrouped_read);
        let saved_tokens = baseline_tokens.saturating_sub(cascade_tokens);

        let total_ratio = if cascade_tokens > 0 {
            baseline_tokens as f64 / cascade_tokens as f64
        } else {
            1.0
        };
        let max_shared_ratio = groups
            .iter()
            .map(|g| g.shared_span_reduction_ratio)
            .fold(1.0f64, f64::max);

        CascadePrefixPlan {
            groups,
            ungrouped_seq_ids,
            total_sequences: n,
            mismatched_metadata_seqs,
            bytes_per_kv_token,
            baseline_kv_tokens_read: baseline_tokens,
            cascade_kv_tokens_read: cascade_tokens,
            saved_kv_tokens_read: saved_tokens,
            baseline_kv_bytes_read: baseline_tokens.saturating_mul(bytes_per_kv_token),
            cascade_kv_bytes_read: cascade_tokens.saturating_mul(bytes_per_kv_token),
            saved_kv_bytes_read: saved_tokens.saturating_mul(bytes_per_kv_token),
            total_kv_bandwidth_reduction_ratio: total_ratio,
            shared_span_max_reduction_ratio: max_shared_ratio,
        }
    }
}

/// Stateless one-shot wrapper around exact `(block_hash, physical_block_id)` prefix grouping.
/// For hot decode loops with long contexts (`130K..512K`), prefer [`CascadePrefixTrieCache`]
/// to avoid per-step trie reconstruction (`P1-T3-3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CascadePrefixGroupPlanner {
    config: CascadePrefixConfig,
}

impl CascadePrefixGroupPlanner {
    /// Creates a planner with normalized configuration (`block_tokens >= 1`, `min_group_size >= 2`).
    pub fn new(mut config: CascadePrefixConfig) -> Self {
        config.block_tokens = config.block_tokens.max(1);
        config.min_group_size = config.min_group_size.max(2);
        Self { config }
    }

    /// Creates a planner with defaults (`block_tokens=128`, `min_shared_tokens=512`, `min_group_size=2`).
    pub fn with_defaults() -> Self {
        Self::new(CascadePrefixConfig::default())
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &CascadePrefixConfig {
        &self.config
    }

    /// Creates a stateful [`CascadePrefixTrieCache`] sharing this planner's config.
    pub fn into_cache(self) -> CascadePrefixTrieCache {
        CascadePrefixTrieCache::new(self.config)
    }

    /// Partitions `sequences` into cascade prefix groups and ungrouped singleton lanes.
    /// Requires BOTH exact hash AND physical `block_id` equality at every prefix step (`P1-T3-2`).
    pub fn plan(
        &self,
        sequences: &[DecodeSequencePrefix],
        bytes_per_kv_token: u64,
    ) -> CascadePrefixPlan {
        if sequences.is_empty() {
            return empty_cascade_plan(bytes_per_kv_token);
        }
        let mut cache = CascadePrefixTrieCache::new(self.config);
        cache.plan_cached(sequences, &[], 0, bytes_per_kv_token)
    }
}

fn empty_cascade_plan(bytes_per_kv_token: u64) -> CascadePrefixPlan {
    CascadePrefixPlan {
        groups: Vec::new(),
        ungrouped_seq_ids: Vec::new(),
        total_sequences: 0,
        mismatched_metadata_seqs: 0,
        bytes_per_kv_token,
        baseline_kv_tokens_read: 0,
        cascade_kv_tokens_read: 0,
        saved_kv_tokens_read: 0,
        baseline_kv_bytes_read: 0,
        cascade_kv_bytes_read: 0,
        saved_kv_bytes_read: 0,
        total_kv_bandwidth_reduction_ratio: 1.0,
        shared_span_max_reduction_ratio: 1.0,
    }
}

fn compare_candidate(
    a: (u128, usize, usize, u64, usize),
    b: (u128, usize, usize, u64, usize),
) -> Ordering {
    a.0.cmp(&b.0)
        .then_with(|| a.1.cmp(&b.1))
        .then_with(|| a.2.cmp(&b.2))
        .then_with(|| b.3.cmp(&a.3))
        .then_with(|| b.4.cmp(&a.4))
}

// ============================================================================
// 6. Adaptive Speculative Draft Block Size Policy (Pass-5, pure-Rust, no unsafe)
// ============================================================================

/// Model architecture family for concurrency-aware speculative draft block sizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecModelKind {
    /// Qwen4-35B-A3B hybrid GQA + GDN MoE (TP1/TP2/TP4/TP8).
    Qwen4,
    /// GLM-5.3-Flash hybrid MLA + KDA MoE (TP2/TP4/TP8).
    Glm53Flash,
    /// DeepSeek-V4 MLA + DSA + Engram MoE (TP4/TP8).
    DeepSeekV4,
    /// Default autoregressive / sparse MoE calibration (`b=8` 1-4u, `b=4` 5-8u, `b=2` 9-12u, `0` 13+u at TP4).
    GenericMoe,
    /// Block-Diffusion models (incompatible with autoregressive speculative draft blocks; always `0`).
    BlockDiffusion,
}

impl SpecModelKind {
    /// Classifies a model ID or HF repo path (matching the final path segment case-insensitively).
    pub fn from_model_id(model_id: &str) -> Self {
        let trimmed = model_id.trim().trim_end_matches(['/', '\\']);
        let leaf = trimmed
            .rsplit_once(['/', '\\'])
            .map_or(trimmed, |(_, tail)| tail);
        let norm: String = leaf
            .chars()
            .map(|c| {
                if c == '-' {
                    '_'
                } else {
                    c.to_ascii_lowercase()
                }
            })
            .collect();
        if norm.contains("diffusion") {
            Self::BlockDiffusion
        } else if norm.starts_with("qwen4") {
            Self::Qwen4
        } else if norm.starts_with("glm") {
            Self::Glm53Flash
        } else if norm.starts_with("deepseek") {
            Self::DeepSeekV4
        } else {
            Self::GenericMoe
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::Glm53Flash => "glm53_flash",
            Self::DeepSeekV4 => "deepseek_v4",
            Self::GenericMoe => "generic_moe",
            Self::BlockDiffusion => "block_diffusion",
        }
    }
}

/// Optional drafter backend preference applied on top of [`adaptive_draft_block_size`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecDrafterPreference {
    /// Automatic / no specific override (`b=8 -> 4 -> 2 -> 0`).
    Auto,
    /// Lossless zero-weight n-gram prompt lookup drafter (`prompt_lookup_spec` / `drafter_mode=prompt_lookup`).
    PromptLookup,
    /// Optional native 1-layer embedded MTP drafter head (block size capped at `2` = 1 base + 1 draft).
    NativeMtp,
    /// Parallel block drafter (`dflash2` / `dspine2` / `dfly2`, full `b=8 -> 4 -> 2 -> 0`).
    BlockDrafter,
}

impl SpecDrafterPreference {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::PromptLookup => "prompt_lookup",
            Self::NativeMtp => "native_mtp",
            Self::BlockDrafter => "block_drafter",
        }
    }
}

/// Resolved concurrency-aware speculative draft depth decision for a decode batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AdaptiveSpecDecision {
    /// Total verify block size per sequence (`8`, `4`, `2`, or `0` when speculation is off).
    pub block_size: usize,
    /// Draft tokens proposed per sequence (`block_size - 1`, or `0` when off).
    pub draft_k: usize,
    pub active_batch: usize,
    pub tp_size: u32,
    pub model_kind: SpecModelKind,
    pub preferred_drafter: SpecDrafterPreference,
}

/// Returns `(b8_max, b4_max, b2_max)` inclusive active-batch thresholds for `(tp, model_kind)`.
#[inline]
const fn adaptive_block_cutoffs(tp: u32, model_kind: SpecModelKind) -> Option<(usize, usize, usize)> {
    match model_kind {
        SpecModelKind::BlockDiffusion => None,
        SpecModelKind::GenericMoe => match tp {
            1 => Some((2, 4, 6)),
            2 => Some((3, 6, 9)),
            4 => Some((4, 8, 12)),
            8 => Some((8, 16, 24)),
            _ => None,
        },
        SpecModelKind::Qwen4 => match tp {
            1 => Some((2, 4, 8)),
            2 => Some((3, 6, 10)),
            4 => Some((4, 8, 12)),
            8 => Some((8, 16, 24)),
            _ => None,
        },
        SpecModelKind::Glm53Flash => match tp {
            1 => Some((1, 2, 4)),
            2 => Some((2, 4, 8)),
            4 => Some((4, 8, 12)),
            8 => Some((8, 16, 28)),
            _ => None,
        },
        SpecModelKind::DeepSeekV4 => match tp {
            1 => Some((1, 2, 4)),
            2 => Some((2, 4, 6)),
            4 => Some((4, 8, 12)),
            8 => Some((6, 12, 20)),
            _ => None,
        },
    }
}

/// Concurrency-aware speculative draft block-size selector (`b=8 -> 4 -> 2 -> 0`).
///
/// At canonical TP4 (`tp == 4`), maps `1..=4 => 8`, `5..=8 => 4`, `9..=12 => 2`, and `13+ => 0`.
/// Scales cleanly with tensor-parallel tier (`TP1 / TP2 / TP4 / TP8`) and `model_kind`.
/// Returns `0` for `batch == 0`, unsupported `tp` values, or `SpecModelKind::BlockDiffusion`.
#[inline]
pub const fn adaptive_draft_block_size(batch: usize, tp: u32, model_kind: SpecModelKind) -> usize {
    if batch == 0 {
        return 0;
    }
    let Some((b8_max, b4_max, b2_max)) = adaptive_block_cutoffs(tp, model_kind) else {
        return 0;
    };
    if batch <= b8_max {
        8
    } else if batch <= b4_max {
        4
    } else if batch <= b2_max {
        2
    } else {
        0
    }
}

/// Selects a full [`AdaptiveSpecDecision`] honoring an explicit [`SpecDrafterPreference`].
///
/// `SpecDrafterPreference::NativeMtp` (1-layer embedded head) caps non-zero block sizes to `2`
/// (`draft_k = 1`), while `PromptLookup`, `BlockDrafter`, and `Auto` use the full `8 -> 4 -> 2 -> 0`
/// ladder from [`adaptive_draft_block_size`].
#[inline]
pub const fn select_adaptive_spec_policy(
    batch: usize,
    tp: u32,
    model_kind: SpecModelKind,
    preferred_drafter: SpecDrafterPreference,
) -> AdaptiveSpecDecision {
    let base = adaptive_draft_block_size(batch, tp, model_kind);
    let block_size = match preferred_drafter {
        SpecDrafterPreference::NativeMtp => {
            if base > 0 { 2 } else { 0 }
        }
        SpecDrafterPreference::Auto
        | SpecDrafterPreference::PromptLookup
        | SpecDrafterPreference::BlockDrafter => base,
    };
    AdaptiveSpecDecision {
        block_size,
        draft_k: block_size.saturating_sub(1),
        active_batch: batch,
        tp_size: tp,
        model_kind,
        preferred_drafter,
    }
}

/// Derives the active [`SpecDrafterPreference`] and [`AdaptiveSpecDecision`] from [`SpeedLevers`].
///
/// Precedence for drafter preference:
/// 1. `native_mtp_draft` (experimental opt-in 1-layer MTP head)
/// 2. `prompt_lookup_spec` (safe zero-weight lossless n-gram lookup)
/// 3. `drafter_mode` (`mtp`, `prompt_lookup`, or block drafter `dflash2`/`dspine2`/`dfly2`)
/// 4. `SpecDrafterPreference::Auto`
///
/// When `adaptive_spec_depth` is `false` and no drafter lever is active, returns `block_size = 0`.
pub fn select_adaptive_spec_for_levers(
    batch: usize,
    tp: u32,
    model_kind: SpecModelKind,
    levers: &SpeedLevers,
) -> AdaptiveSpecDecision {
    let preferred_drafter = if levers.native_mtp_draft {
        SpecDrafterPreference::NativeMtp
    } else if levers.prompt_lookup_spec {
        SpecDrafterPreference::PromptLookup
    } else {
        match levers.drafter_mode {
            DrafterMode::Mtp => SpecDrafterPreference::NativeMtp,
            DrafterMode::PromptLookup => SpecDrafterPreference::PromptLookup,
            DrafterMode::DFlash2 | DrafterMode::DSpine2 | DrafterMode::DFly2 => {
                SpecDrafterPreference::BlockDrafter
            }
            DrafterMode::Off => SpecDrafterPreference::Auto,
        }
    };
    if !levers.adaptive_spec_depth && preferred_drafter == SpecDrafterPreference::Auto {
        return AdaptiveSpecDecision {
            block_size: 0,
            draft_k: 0,
            active_batch: batch,
            tp_size: tp,
            model_kind,
            preferred_drafter,
        };
    }
    select_adaptive_spec_policy(batch, tp, model_kind, preferred_drafter)
}

// ============================================================================
// 7. Auto-Profile Lookup Loader (`bench_results/auto_profile_lookup.json`)
// ============================================================================

/// Default relative path emitted by `tools/check_matrix_ledger.py --emit-lookup`.
pub const DEFAULT_AUTO_PROFILE_LOOKUP_PATH: &str = "bench_results/auto_profile_lookup.json";

/// Maximum file size permitted when reading `auto_profile_lookup.json` (`8 MiB`, P2-10).
pub const MAX_AUTO_PROFILE_LOOKUP_BYTES: u64 = 8 * 1024 * 1024;

/// Hard upper bound on `k` accepted from an external lookup entry (`P2-10`).
pub const MAX_AUTO_PROFILE_DRAFT_K: usize = 16;

/// Safe inclusive bounds on `chunk` accepted from an external lookup entry (`P2-10`).
pub const MIN_AUTO_PROFILE_CHUNK: usize = 256;
pub const MAX_AUTO_PROFILE_CHUNK: usize = 8_192;

/// Provenance of a resolved `(draft_mode, k, chunk)` decision from [`AutoProfileLookup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoProfileSource {
    /// Exact `(model, topology, cards, active_users, ctx)` cell match in lookup JSON.
    ExactLookup,
    /// Nearest verified cell match for the same `(model, topology, cards)`.
    NearestLookup,
    /// Safe built-in heuristic fallback (lookup absent, unreadable, or no matching cell).
    HeuristicFallback,
}

/// One verified `(M, 0 ECC)` winner row inside `banz_auto_profile_lookup` schema v1.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AutoProfileEntry {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub topology: String,
    #[serde(default)]
    pub cards: u32,
    #[serde(default)]
    pub users: usize,
    #[serde(default)]
    pub ctx: String,
    #[serde(default)]
    pub prefill_len: Option<usize>,
    #[serde(default)]
    pub cache_mode: String,
    #[serde(default)]
    pub draft_mode: String,
    #[serde(default)]
    pub k: Option<usize>,
    #[serde(default)]
    pub chunk: Option<usize>,
    #[serde(default)]
    pub tok_s_total: Option<f64>,
    #[serde(default)]
    pub tok_s_per_user: Option<f64>,
    #[serde(default)]
    pub step_ms: Option<f64>,
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub hbm_free_gib: Option<f64>,
    #[serde(default)]
    pub pct_roof: Option<f64>,
    /// Whether this row was measured under the live production config.
    /// Omitted values default to `true` for backward compatibility with schema v1 ledgers.
    /// Rows tagged `"live_config": false` (e.g., synthetic `roce_min_bytes=0` short prompts)
    /// are excluded from live auto-profile selection.
    #[serde(default)]
    pub live_config: Option<bool>,
    /// Optional human-readable note explaining why `live_config` is `false`.
    #[serde(default)]
    pub non_live_reason: Option<String>,
}

impl AutoProfileEntry {
    /// Returns `true` unless the row is explicitly tagged `"live_config": false`.
    #[inline]
    pub fn is_live_verified(&self) -> bool {
        self.live_config != Some(false)
    }
}

#[derive(Debug, Deserialize)]
struct RawAutoProfileLookup {
    #[serde(default)]
    schema_version: Option<u32>,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    decode: BTreeMap<String, AutoProfileEntry>,
    #[serde(default)]
    prefill: BTreeMap<String, AutoProfileEntry>,
}

/// Resolved `(draft_mode, k, chunk)` operating point for a live request or batch step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoProfileSelection {
    pub draft_mode: String,
    pub k: usize,
    pub chunk: usize,
    pub ctx_bucket: String,
    pub source: AutoProfileSource,
    pub matched_key: Option<String>,
    pub tok_s_total: Option<f64>,
}

/// Maps a token count to the canonical `tools/check_matrix_ledger.py` context bucket label.
pub fn ctx_tokens_to_bucket(ctx_tokens: usize) -> &'static str {
    if ctx_tokens <= 2_048 {
        "short"
    } else if ctx_tokens <= 8_192 {
        "4K"
    } else if ctx_tokens <= 24_576 {
        "16K"
    } else if ctx_tokens <= 49_152 {
        "32K"
    } else if ctx_tokens <= 98_304 {
        "64K"
    } else if ctx_tokens <= 196_608 {
        "128K"
    } else if ctx_tokens <= 393_216 {
        "256K"
    } else if ctx_tokens <= 786_432 {
        "512K"
    } else {
        "1M"
    }
}

fn ctx_bucket_rank(bucket: &str) -> Option<usize> {
    match bucket.trim().to_ascii_lowercase().as_str() {
        "short" => Some(0),
        "4k" => Some(1),
        "16k" => Some(2),
        "32k" => Some(3),
        "64k" => Some(4),
        "128k" => Some(5),
        "256k" => Some(6),
        "512k" => Some(7),
        "1m" => Some(8),
        _ => None,
    }
}

fn normalize_lookup_model(model: &str) -> String {
    let trimmed = model.trim().trim_end_matches(['/', '\\']);
    let leaf = trimmed
        .rsplit_once(['/', '\\'])
        .map_or(trimmed, |(_, tail)| tail);
    leaf.chars()
        .map(|c| {
            if c == '-' || c == ' ' {
                '_'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

fn normalize_lookup_topology(topology: &str) -> String {
    topology.trim().to_ascii_lowercase().replace('-', "_")
}

fn default_safe_prefill_chunk(ctx_tokens: usize) -> usize {
    // P6-32 safe fallback: chunk=2048 for <=4K, chunk=1024 for >=8K (avoids SCAL PreparedChain spill).
    if ctx_tokens >= 8_192 { 1024 } else { 2048 }
}

/// Optional parsed `bench_results/auto_profile_lookup.json` table produced by
/// `tools/check_matrix_ledger.py --emit-lookup` (`schema_version = 1`).
#[derive(Debug, Clone, Default)]
pub struct AutoProfileLookup {
    decode_entries: Vec<(String, AutoProfileEntry)>,
    prefill_entries: Vec<(String, AutoProfileEntry)>,
    non_live_skipped: usize,
}

impl AutoProfileLookup {
    /// Parses a `banz_auto_profile_lookup` schema v1 JSON document strictly fail-closed (`P2-10`).
    /// Requires both `schema_version == 1` and `format == "banz_auto_profile_lookup"`.
    /// Entries marked `"live_config": false` are excluded from live selection (`Sweep #3 P2 #15`).
    pub fn load_from_str(raw: &str) -> Result<Self, String> {
        let parsed: RawAutoProfileLookup = serde_json::from_str(raw)
            .map_err(|e| format!("failed to parse auto_profile_lookup JSON: {e}"))?;
        if parsed.schema_version != Some(1) {
            return Err(format!(
                "invalid or missing auto_profile_lookup schema_version {:?}; expected 1",
                parsed.schema_version
            ));
        }
        if parsed.format.as_deref() != Some("banz_auto_profile_lookup") {
            return Err(format!(
                "invalid or missing auto_profile_lookup format {:?}; expected \"banz_auto_profile_lookup\"",
                parsed.format
            ));
        }
        let mut non_live_skipped = 0usize;
        let decode_entries = parsed
            .decode
            .into_iter()
            .filter(|(_, e)| {
                if !e.is_live_verified() {
                    non_live_skipped += 1;
                    return false;
                }
                e.cards > 0
                    && e.users > 0
                    && ctx_bucket_rank(&e.ctx).is_some()
                    && e.tok_s_total.is_none_or(|v| v.is_finite() && v >= 0.0)
            })
            .collect();
        let prefill_entries = parsed
            .prefill
            .into_iter()
            .filter(|(_, e)| {
                if !e.is_live_verified() {
                    non_live_skipped += 1;
                    return false;
                }
                e.cards > 0
                    && e.users > 0
                    && e.prefill_len.is_some_and(|l| l > 0)
                    && e.tok_s_total.is_none_or(|v| v.is_finite() && v >= 0.0)
            })
            .collect();
        Ok(Self {
            decode_entries,
            prefill_entries,
            non_live_skipped,
        })
    }

    /// Loads `auto_profile_lookup.json` from `path` using a bounded streaming read
    /// (`<= 8 MiB`, immune to post-`metadata` file growth, P2-10 / Audit #38b NIT 4).
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        use std::io::Read;
        let p = path.as_ref();
        let file = std::fs::File::open(p)
            .map_err(|e| format!("failed to open auto_profile_lookup {}: {e}", p.display()))?;
        let mut buf = Vec::new();
        file.take(MAX_AUTO_PROFILE_LOOKUP_BYTES.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read auto_profile_lookup {}: {e}", p.display()))?;
        if buf.len() as u64 > MAX_AUTO_PROFILE_LOOKUP_BYTES {
            return Err(format!(
                "auto_profile_lookup {} exceeds {} byte limit",
                p.display(),
                MAX_AUTO_PROFILE_LOOKUP_BYTES
            ));
        }
        let raw = String::from_utf8(buf).map_err(|e| {
            format!(
                "auto_profile_lookup {} is not valid UTF-8: {e}",
                p.display()
            )
        })?;
        Self::load_from_str(&raw)
    }

    /// Loads `auto_profile_lookup.json` if present and valid; returns `None` when absent and logs
    /// a warning to stderr on parse/schema errors (`P2-10`) before falling back to heuristics.
    pub fn load_optional_file(path: impl AsRef<Path>) -> Option<Self> {
        let p = path.as_ref();
        if !p.is_file() {
            return None;
        }
        match Self::load_from_file(p) {
            Ok(table) => Some(table),
            Err(e) => {
                eprintln!("[warn] ignoring invalid auto_profile_lookup {}: {e}", p.display());
                None
            }
        }
    }

    pub fn decode_count(&self) -> usize {
        self.decode_entries.len()
    }

    pub fn prefill_count(&self) -> usize {
        self.prefill_entries.len()
    }

    /// Number of entries excluded because `"live_config": false` (`Sweep #3 P2 #15`).
    pub fn non_live_skipped_count(&self) -> usize {
        self.non_live_skipped
    }

    fn model_matches(entry_model: &str, query_norm: &str, query_kind: SpecModelKind) -> bool {
        let en = normalize_lookup_model(entry_model);
        if en == query_norm {
            return true;
        }
        if !en.is_empty() && query_kind != SpecModelKind::GenericMoe {
            return SpecModelKind::from_model_id(&en) == query_kind;
        }
        false
    }

    /// Selects the optimal `(draft_mode, k, chunk)` for `(model, topology, cards, active_users, ctx_tokens)`
    /// with exact match -> nearest neighbor -> safe built-in heuristic fallback.
    pub fn resolve_decode_profile(
        &self,
        model: &str,
        topology: &str,
        cards: u32,
        active_users: usize,
        ctx_tokens: usize,
        fallback_levers: Option<&SpeedLevers>,
    ) -> AutoProfileSelection {
        let ctx_bucket = ctx_tokens_to_bucket(ctx_tokens);
        let q_model = normalize_lookup_model(model);
        let q_kind = SpecModelKind::from_model_id(model);
        let q_topo = normalize_lookup_topology(topology);
        let q_users = active_users.max(1);
        let q_rank = ctx_bucket_rank(ctx_bucket).unwrap_or(0);
        let fallback_chunk = default_safe_prefill_chunk(ctx_tokens);

        // 1) Exact `(exact normalized model name, topology, cards, users, ctx)` match (`P2-10`).
        let mut exact_best: Option<(&String, &AutoProfileEntry)> = None;
        for (key, entry) in &self.decode_entries {
            if entry.cards == cards
                && entry.users == q_users
                && normalize_lookup_topology(&entry.topology) == q_topo
                && entry.ctx.eq_ignore_ascii_case(ctx_bucket)
                && normalize_lookup_model(&entry.model) == q_model
            {
                let better = match exact_best {
                    None => true,
                    Some((_, prev)) => {
                        entry.tok_s_total.unwrap_or(0.0) > prev.tok_s_total.unwrap_or(0.0)
                    }
                };
                if better {
                    exact_best = Some((key, entry));
                }
            }
        }
        if let Some((key, entry)) = exact_best {
            return selection_from_entry(
                key,
                entry,
                ctx_bucket,
                fallback_chunk,
                AutoProfileSource::ExactLookup,
            );
        }

        // 2) Nearest verified `(ctx_rank_diff, users_diff, family_only_penalty, prefer_higher_users)`
        //    for same `(model or family, topology, cards)`. Entries with unknown `ctx` labels are skipped.
        type NearestProfileCandidate<'a> =
            ((usize, usize, bool, bool), &'a String, &'a AutoProfileEntry);
        let mut nearest: Option<NearestProfileCandidate<'_>> = None;
        for (key, entry) in &self.decode_entries {
            let Some(e_rank) = ctx_bucket_rank(&entry.ctx) else {
                continue;
            };
            if entry.cards != cards
                || normalize_lookup_topology(&entry.topology) != q_topo
                || !Self::model_matches(&entry.model, &q_model, q_kind)
            {
                continue;
            }
            let ctx_diff = e_rank.abs_diff(q_rank);
            let u_diff = entry.users.abs_diff(q_users);
            let family_only = normalize_lookup_model(&entry.model) != q_model;
            // Break user distance ties conservatively toward higher concurrency (`entry.users < q_users` penalized).
            let lower_user_tie = entry.users < q_users;
            let score = (ctx_diff, u_diff, family_only, lower_user_tie);
            let better = match nearest {
                None => true,
                Some((best_score, _, prev)) => {
                    score < best_score
                        || (score == best_score
                            && entry.tok_s_total.unwrap_or(0.0) > prev.tok_s_total.unwrap_or(0.0))
                }
            };
            if better {
                nearest = Some((score, key, entry));
            }
        }
        if let Some((_, key, entry)) = nearest {
            return selection_from_entry(
                key,
                entry,
                ctx_bucket,
                fallback_chunk,
                AutoProfileSource::NearestLookup,
            );
        }

        heuristic_auto_profile(model, cards, active_users, ctx_tokens, fallback_levers)
    }

    /// Resolves optimal prefill chunk size from the `prefill` ledger map, falling back to
    /// nearest `prefill_len` and then `P6-32` safe heuristics (`2048` `<=4K`, `1024` `>=8K`).
    pub fn resolve_prefill_chunk(
        &self,
        model: &str,
        topology: &str,
        cards: u32,
        active_users: usize,
        prefill_len: usize,
        warm_cache: bool,
    ) -> (usize, AutoProfileSource) {
        let q_model = normalize_lookup_model(model);
        let q_kind = SpecModelKind::from_model_id(model);
        let q_topo = normalize_lookup_topology(topology);
        let q_mode = if warm_cache { "warm" } else { "cold" };
        let q_users = active_users.max(1);

        type BestProfileMatch = ((usize, usize, usize, usize), usize, AutoProfileSource);
        let mut best: Option<BestProfileMatch> = None;
        for (_, entry) in &self.prefill_entries {
            let Some(raw_chunk) = entry.chunk.filter(|&c| c > 0) else {
                continue;
            };
            let chunk = raw_chunk.clamp(MIN_AUTO_PROFILE_CHUNK, MAX_AUTO_PROFILE_CHUNK);
            let Some(elen) = entry.prefill_len else {
                continue;
            };
            if entry.cards != cards
                || normalize_lookup_topology(&entry.topology) != q_topo
                || !Self::model_matches(&entry.model, &q_model, q_kind)
            {
                continue;
            }
            let exact_model = normalize_lookup_model(&entry.model) == q_model;
            let model_diff = usize::from(!exact_model);
            let mode_diff = usize::from(!entry.cache_mode.eq_ignore_ascii_case(q_mode));
            let len_diff = elen.abs_diff(prefill_len);
            let u_diff = entry.users.abs_diff(q_users);
            let src = if exact_model && mode_diff == 0 && len_diff == 0 && u_diff == 0 {
                AutoProfileSource::ExactLookup
            } else {
                AutoProfileSource::NearestLookup
            };
            let score = (mode_diff, len_diff, u_diff, model_diff);
            if best.is_none_or(|(bs, _, _)| score < bs) {
                best = Some((score, chunk, src));
            }
        }
        best.map_or(
            (
                default_safe_prefill_chunk(prefill_len),
                AutoProfileSource::HeuristicFallback,
            ),
            |(_, chunk, src)| (chunk, src),
        )
    }
}

fn selection_from_entry(
    key: &str,
    entry: &AutoProfileEntry,
    ctx_bucket: &str,
    fallback_chunk: usize,
    source: AutoProfileSource,
) -> AutoProfileSelection {
    let draft_mode = if entry.draft_mode.trim().is_empty() {
        "off".to_owned()
    } else {
        entry.draft_mode.trim().to_ascii_lowercase()
    };
    let k = if draft_mode == "off" || draft_mode == "none" {
        0
    } else {
        entry.k.unwrap_or(0).min(MAX_AUTO_PROFILE_DRAFT_K)
    };
    let chunk = entry
        .chunk
        .filter(|&c| c > 0)
        .unwrap_or(fallback_chunk)
        .clamp(MIN_AUTO_PROFILE_CHUNK, MAX_AUTO_PROFILE_CHUNK);
    AutoProfileSelection {
        draft_mode,
        k,
        chunk,
        ctx_bucket: ctx_bucket.to_owned(),
        source,
        matched_key: Some(key.to_owned()),
        tok_s_total: entry.tok_s_total,
    }
}

fn heuristic_auto_profile(
    model: &str,
    cards: u32,
    active_users: usize,
    ctx_tokens: usize,
    fallback_levers: Option<&SpeedLevers>,
) -> AutoProfileSelection {
    let kind = SpecModelKind::from_model_id(model);
    let decision = match fallback_levers {
        Some(lv) => select_adaptive_spec_for_levers(active_users, cards, kind, lv),
        None => select_adaptive_spec_policy(active_users, cards, kind, SpecDrafterPreference::Auto),
    };
    let draft_mode = if decision.draft_k == 0 {
        "off".to_owned()
    } else {
        decision.preferred_drafter.as_str().to_owned()
    };
    AutoProfileSelection {
        draft_mode,
        k: decision.draft_k,
        chunk: default_safe_prefill_chunk(ctx_tokens),
        ctx_bucket: ctx_tokens_to_bucket(ctx_tokens).to_owned(),
        source: AutoProfileSource::HeuristicFallback,
        matched_key: None,
        tok_s_total: None,
    }
}

/// Resolves `(draft_mode, k, chunk)` from an optional [`AutoProfileLookup`], falling back cleanly
/// to built-in concurrency heuristics whenever `lookup` is `None` or lacks a matching cell.
pub fn resolve_auto_profile_or_fallback(
    lookup: Option<&AutoProfileLookup>,
    model: &str,
    topology: &str,
    cards: u32,
    active_users: usize,
    ctx_tokens: usize,
    fallback_levers: Option<&SpeedLevers>,
) -> AutoProfileSelection {
    match lookup {
        Some(table) => table.resolve_decode_profile(
            model,
            topology,
            cards,
            active_users,
            ctx_tokens,
            fallback_levers,
        ),
        None => heuristic_auto_profile(model, cards, active_users, ctx_tokens, fallback_levers),
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    fn make_prefix_hashes(seed: u64, num_blocks: usize) -> Vec<u64> {
        let mut h = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            h = h
                .wrapping_add(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(i as u64);
            let mut z = h;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            out.push(z ^ (z >> 31));
        }
        out
    }

    fn make_block_ids(base: u32, count: usize) -> Vec<u32> {
        (0..count).map(|i| base + i as u32).collect()
    }

    #[test]
    fn test_selective_mtp_heterogeneous_tiers_single_weight_read() {
        let planner = PerLaneSelectiveMtp::with_defaults();
        let lanes = vec![
            LaneState::new(1, 0.92), // ultra -> K=3 (JSON/code tool call)
            LaneState::new(2, 0.74), // high  -> K=2
            LaneState::new(3, 0.55), // medium -> K=1
            LaneState::new(4, 0.22), // uncertain -> K=0
        ];
        let plan = planner.plan_batch_drafts(&lanes, 32);
        assert_eq!(plan.active_lanes, 4);
        assert_eq!(plan.effective_global_max_k, 3);
        assert_eq!(plan.shared_target_weight_reads, 1);
        assert_eq!(plan.budget_trimmed_tokens, 0);
        assert!(!plan.budget_exceeded);
        assert_eq!(plan.budget_deficit_tokens, 0);

        let ks: Vec<usize> = plan.assignments.iter().map(|a| a.assigned_k).collect();
        assert_eq!(ks, vec![3, 2, 1, 0]);
        assert_eq!(plan.total_base_tokens, 4);
        assert_eq!(plan.total_draft_tokens, 6);
        assert_eq!(plan.total_verify_tokens, 10);

        let expected_total = expected_emitted_tokens(0.92, 3)
            + expected_emitted_tokens(0.74, 2)
            + expected_emitted_tokens(0.55, 1)
            + 1.0;
        assert!(approx_eq(
            plan.projected_effective_tokens_per_step,
            expected_total,
            1e-9
        ));
        assert!(plan.projected_speedup_vs_ar > 2.0);
    }

    #[test]
    fn test_selective_mtp_tp_tier_presets_and_budget_exceeded_p2_10_p2_12() {
        // Pass-7 Wave 2 #5 TP concurrency matrix: TP1 (C1-4/32), TP2 (C1-6/12), TP4 (C1-9/32), TP8 (C1-16/32).
        for &(tier, tp_sz, nom_max, burst_max) in &[
            (TpTier::Tp1, 1usize, 4usize, 32usize),
            (TpTier::Tp2, 2, 6, 12),
            (TpTier::Tp4, 4, 9, 32),
            (TpTier::Tp8, 8, 16, 32),
        ] {
            let preset = tier.preset();
            assert_eq!(preset.tp_size, tp_sz);
            assert_eq!(preset.nominal_min_c, 1);
            assert_eq!(preset.nominal_max_c, nom_max);
            assert_eq!(preset.burst_max_c, burst_max);

            let nom = PerLaneSelectiveMtp::for_tp_tier(tier, false);
            assert!(nom.effective_batch_max_k(nom_max) >= 1);
            assert_eq!(nom.effective_batch_max_k(nom_max + 1), 0);

            let burst = PerLaneSelectiveMtp::for_tp_tier(tier, true);
            assert!(burst.effective_batch_max_k(burst_max - 1) >= 1);
            assert_eq!(burst.effective_batch_max_k(burst_max), 0);
        }

        // P2-12: verify_token_budget < active_lanes explicitly flags budget_exceeded & deficit.
        let planner = PerLaneSelectiveMtp::for_tp_tier(TpTier::Tp4, false);
        let lanes: Vec<LaneState> = (1..=6).map(|id| LaneState::new(id, 0.95)).collect();
        let over = planner.plan_batch_drafts(&lanes, 4);
        assert!(over.budget_exceeded);
        assert_eq!(over.budget_deficit_tokens, 2);
        assert_eq!(over.total_draft_tokens, 0);
        assert_eq!(over.total_verify_tokens, 6);
        assert!(over.assignments.iter().all(|a| a.assigned_k == 0));
    }

    #[test]
    fn test_selective_mtp_ema_cold_start_and_nan_inf_guards() {
        let mut tracker = PerLaneSelectiveMtp::with_defaults();
        let init = tracker.register_lane(7).ema_accept_rate;
        assert!(approx_eq(init, 0.55, 1e-12));

        assert!(approx_eq(tracker.record_rate_sample(7, f64::NAN), 0.55, 1e-12));
        assert!(approx_eq(
            tracker.record_rate_sample(7, f64::INFINITY),
            0.55,
            1e-12
        ));
        assert!(approx_eq(
            tracker.record_rate_sample(7, f64::NEG_INFINITY),
            0.55,
            1e-12
        ));
        assert_eq!(tracker.lane_state(7).unwrap().observations, 0);

        assert!(approx_eq(tracker.record_step_feedback(7, 0, 5), 0.55, 1e-12));

        let r1 = tracker.record_step_feedback(7, 2, 99);
        assert!(approx_eq(r1, 0.25 * 1.0 + 0.75 * 0.55, 1e-12));

        let bad_lanes = vec![
            LaneState::new(10, f64::NAN),
            LaneState::new(11, f64::INFINITY),
            LaneState::new(12, -5.0),
        ];
        let plan = tracker.plan_batch_drafts(&bad_lanes, 16);
        assert_eq!(plan.assignments[0].assigned_k, 1);
        assert_eq!(plan.assignments[1].assigned_k, 1);
        assert_eq!(plan.assignments[2].assigned_k, 0);
        assert!(plan.projected_effective_tokens_per_step.is_finite());
    }

    #[test]
    fn test_selective_mtp_budget_trimming_and_batch_cutoff() {
        let cfg = SelectiveMtpConfig {
            batch_cutoff: Some(BatchCutoffLadder::from_cutoff(16)),
            ..Default::default()
        };
        let planner = PerLaneSelectiveMtp::new(cfg);

        let lanes = vec![
            LaneState::new(1, 0.95), // marginal: 0.95, 0.9025, 0.857375
            LaneState::new(2, 0.86), // marginal: 0.86, 0.7396, 0.636056
            LaneState::new(3, 0.72), // marginal: 0.72, 0.5184
        ];
        let tight = planner.plan_batch_drafts(&lanes, 7);
        assert!(!tight.budget_exceeded);
        assert_eq!(tight.total_verify_tokens, 7);
        assert_eq!(tight.budget_trimmed_tokens, 4);
        assert_eq!(
            tight
                .assignments
                .iter()
                .map(|a| a.assigned_k)
                .collect::<Vec<_>>(),
            vec![3, 1, 0]
        );

        let mut h_off = LaneState::new(20, 0.37);
        h_off.last_k = 0;
        let mut h_on = LaneState::new(21, 0.37);
        h_on.last_k = 1;
        assert_eq!(planner.desired_k_for_lane(&h_off, 3), 0);
        assert_eq!(planner.desired_k_for_lane(&h_on, 3), 1);

        let full_batch: Vec<LaneState> = (0..16).map(|i| LaneState::new(i, 0.99)).collect();
        let cut = planner.plan_batch_drafts(&full_batch, 128);
        assert_eq!(cut.effective_global_max_k, 0);
        assert_eq!(cut.total_draft_tokens, 0);
        assert_eq!(cut.total_verify_tokens, 16);
    }

    #[test]
    fn test_adaptive_chunker_unified_t1_t3_tiers_and_buckets() {
        let chunker = AdaptivePrefillChunker::with_defaults();
        assert_eq!(EXTENDED_PREFILL_BUCKETS.len(), 10);
        assert_eq!(MAX_EXTENDED_PREFILL_CHUNK, 16_384);
        assert_eq!(PRACTICAL_MAX_CONTEXT_TOKENS, 524_288);

        for c in [0usize, 1, 4, 5, 8, 9, 16, 17, 64] {
            assert_eq!(
                chunker.cap_for_concurrency(c),
                shared_decode_tier_cap(c, 16_384, 0)
            );
        }
        assert_eq!(chunker.cap_for_concurrency(0), 16_384);
        assert_eq!(chunker.cap_for_concurrency(4), 2_048);
        assert_eq!(chunker.cap_for_concurrency(8), 1_024);
        assert_eq!(chunker.cap_for_concurrency(16), 512);
        assert_eq!(chunker.cap_for_concurrency(17), 256);

        // `max_chunk_with_decode > 0` clamps active-decode tiers cleanly (P1-X1).
        let capped = AdaptivePrefillChunker::new(AdaptiveChunkerConfig {
            max_chunk_with_decode: 1_024,
            ..Default::default()
        });
        assert_eq!(capped.cap_for_concurrency(0), 16_384);
        assert_eq!(capped.cap_for_concurrency(2), 1_024);
        assert_eq!(capped.cap_for_concurrency(12), 512);
        assert_eq!(capped.cap_for_concurrency(32), 256);

        // Bucket snap-up returns 0 above top bucket (never silently clamps down).
        assert_eq!(chunker.select_bucket(0), 0);
        assert_eq!(chunker.select_bucket(1), 64);
        assert_eq!(chunker.select_bucket(129), 256);
        assert_eq!(chunker.select_bucket(1025), 1536);
        assert_eq!(chunker.select_bucket(8193), 16_384);
        assert_eq!(chunker.select_bucket(16_385), 0);
        assert_eq!(chunker.largest_bucket_le(63), None);
        assert_eq!(chunker.largest_bucket_le(700), Some(512));
    }

    #[test]
    fn test_adaptive_chunker_padded_bucket_never_exceeds_mixed_cap_p1_t3_1() {
        // Exact vet regression: max_mixed_step_tokens = Some(732), decode_rows = 32 -> free = 700.
        // Default tier table caps C=32 at 256 -> padded 256, total 288 <= 732.
        let default_732 = AdaptivePrefillChunker::new(AdaptiveChunkerConfig {
            max_mixed_step_tokens: Some(732),
            ..Default::default()
        });
        let s_def = default_732.select_chunk(4096, 32);
        assert_eq!(s_def.actual_tokens, 256);
        assert_eq!(s_def.padded_bucket, 256);
        assert_eq!(s_def.padding_tokens, 0);
        assert!(32 + s_def.padded_bucket <= 732);

        // High custom tier so free_rows = 700 is the binding constraint (would have padded to 1024 before!).
        let custom_732 = AdaptivePrefillChunker::new(AdaptiveChunkerConfig {
            tiers: vec![AdaptiveChunkTier {
                max_decode_concurrency: usize::MAX,
                max_chunk_tokens: 4096,
            }],
            max_mixed_step_tokens: Some(732),
            ..Default::default()
        });
        let s_bind = custom_732.select_chunk(4096, 32);
        assert_eq!(s_bind.effective_cap_tokens, 700);
        assert_eq!(s_bind.cap_bucket_tokens, 512);
        assert_eq!(s_bind.actual_tokens, 512);
        assert_eq!(s_bind.padded_bucket, 512);
        assert_eq!(s_bind.padding_tokens, 0);
        assert!(32 + s_bind.padded_bucket <= 732);

        // Remainder < cap_bucket (e.g. 300 < 512) pads to 512, still <= 700 (32 + 512 = 544 <= 732).
        let s_rem = custom_732.select_chunk(300, 32);
        assert_eq!(s_rem.actual_tokens, 300);
        assert_eq!(s_rem.padded_bucket, 512);
        assert!(32 + s_rem.padded_bucket <= 732);

        // Remainder between 512 and 700 (e.g. 650) emits 512 first, NEVER padding 650 -> 1024!
        let s_mid = custom_732.select_chunk(650, 32);
        assert_eq!(s_mid.actual_tokens, 512);
        assert_eq!(s_mid.padded_bucket, 512);
        assert!(32 + s_mid.padded_bucket <= 732);

        // Free budget = 124 (1024 - 900) snaps down to cap_bucket = 64 (900 + 64 = 964 <= 1024).
        let cap_1024 = AdaptivePrefillChunker::new(AdaptiveChunkerConfig {
            max_mixed_step_tokens: Some(1024),
            ..Default::default()
        });
        let s_900 = cap_1024.select_chunk(4096, 900);
        assert_eq!(s_900.actual_tokens, 64);
        assert_eq!(s_900.padded_bucket, 64);
        assert!(900 + s_900.padded_bucket <= 1024);

        // Free budget < 64 defers prefill cleanly without under/overflow.
        let s_defer = cap_1024.select_chunk(4096, 970);
        assert!(s_defer.prefill_deferred);
        assert!(!s_defer.decode_exceeds_mixed_cap);
        assert_eq!(s_defer.actual_tokens, 0);
        assert_eq!(s_defer.padded_bucket, 0);

        // Active decode rows > mixed_cap is honestly tracked in drain report (P2-14).
        let rep = cap_1024.simulate_long_prompt_drain_schedule(256, &[1100, 970], 4);
        assert!(rep.tokens_conserved);
        assert_eq!(rep.prefill_deferred_steps, 2);
        assert_eq!(rep.decode_rows_over_mixed_cap_steps, 1);
    }

    #[test]
    fn test_adaptive_chunker_drain_512k_and_1m_prompts() {
        let chunker = AdaptivePrefillChunker::with_defaults();

        // 512K (within practical cap) idle drain -> exact 32 chunks of 16,384, zero padding waste.
        let idle_512k = chunker.simulate_long_prompt_drain(524_288, 0);
        assert!(idle_512k.tokens_conserved);
        assert!(!idle_512k.exceeds_practical_context_cap);
        assert_eq!(idle_512k.total_tokens_consumed, 524_288);
        assert_eq!(idle_512k.total_steps, 32);
        assert_eq!(idle_512k.total_padding_tokens, 0);
        assert_eq!(idle_512k.prefill_deferred_steps, 0);
        assert_eq!(idle_512k.max_chunk_used, 16_384);
        assert_eq!(idle_512k.bucket_histogram.get(&16_384), Some(&32));

        // 1M stress drain still works cleanly and flags `exceeds_practical_context_cap`.
        let idle_1m = chunker.simulate_long_prompt_drain(1_048_576, 0);
        assert!(idle_1m.tokens_conserved);
        assert!(idle_1m.exceeds_practical_context_cap);
        assert_eq!(idle_1m.total_tokens_consumed, 1_048_576);
        assert_eq!(idle_1m.total_steps, 64);
        assert_eq!(idle_1m.total_padding_tokens, 0);

        // 512K + odd tail under active decode concurrency C = 8 -> 1,024-tok chunks.
        let busy_512k = chunker.simulate_long_prompt_drain(524_288 + 137, 8);
        assert!(busy_512k.tokens_conserved);
        assert_eq!(busy_512k.total_tokens_consumed, 524_425);
        assert_eq!(busy_512k.total_steps, 513);
        assert_eq!(busy_512k.min_chunk_used, 137);
        assert_eq!(busy_512k.total_padding_tokens, 256 - 137);

        // Dynamic concurrency ramp across 1M tokens.
        let mut schedule = Vec::new();
        schedule.extend(std::iter::repeat_n(0usize, 16));
        schedule.extend(std::iter::repeat_n(4usize, 64));
        schedule.extend(std::iter::repeat_n(12usize, 128));
        schedule.extend(std::iter::repeat_n(24usize, 128));
        let dyn_1m = chunker.simulate_long_prompt_drain_schedule(1_048_576, &schedule, 0);
        assert!(dyn_1m.tokens_conserved);
        assert_eq!(dyn_1m.total_tokens_consumed, 1_048_576);
        assert_eq!(dyn_1m.prefill_deferred_steps, 0);
        assert_eq!(dyn_1m.max_chunk_used, 16_384);
        assert_eq!(dyn_1m.min_chunk_used, 256);
    }

    #[test]
    fn test_context_parallel_zigzag_exact_zero_imbalance_cp1_2_4_8() {
        for &cp in &SUPPORTED_CP_SIZES {
            for &seq_len in &[131_072usize, 524_288usize, 1_048_576usize] {
                let plan =
                    ContextParallelPrefillPlan::build(seq_len, cp, DEFAULT_BLOCK_GRAIN_TOKENS)
                        .expect("valid CP plan");
                assert!(plan.verify_bijection(), "bijection failed for cp={cp}");
                assert_eq!(plan.padded_seq_len, seq_len);
                assert_eq!(plan.ring_steps, cp - 1);
                assert_eq!(plan.real_flop_imbalance_pct, 0.0);
                assert_eq!(plan.padded_flop_imbalance_pct, 0.0);

                let expected_per_rank = plan.total_real_causal_pairs / cp as u128;
                for part in &plan.rank_partitions {
                    assert_eq!(part.real_causal_pairs, expected_per_rank);
                    assert_eq!(part.padded_causal_pairs, expected_per_rank);
                    if cp > 1 {
                        assert_eq!(part.spans.len(), 2);
                        assert_eq!(part.spans[0].chunk_index, part.rank);
                        assert_eq!(part.spans[1].chunk_index, 2 * cp - 1 - part.rank);
                    }
                    let (send_to, recv_from) = plan.ring_kv_send_recv_peers(part.rank).unwrap();
                    assert_eq!(send_to, (part.rank + 1) % cp);
                    assert_eq!(recv_from, (part.rank + cp - 1) % cp);
                }
            }
        }
    }

    #[test]
    fn test_context_parallel_unaligned_padding_and_validation() {
        let plan = ContextParallelPrefillPlan::build(10_000, 4, 128).unwrap();
        assert_eq!(plan.padded_seq_len, 10_240);
        assert!(plan.verify_bijection());
        assert_eq!(plan.padded_flop_imbalance_pct, 0.0);
        assert!(approx_eq(plan.real_flop_imbalance_pct, 19.429417, 1e-3));

        let plan_130k = ContextParallelPrefillPlan::build(130_000, 4, 128).unwrap();
        assert_eq!(plan_130k.padded_seq_len, 130_048);
        assert!(plan_130k.verify_bijection());
        assert_eq!(plan_130k.padded_flop_imbalance_pct, 0.0);
        assert!(plan_130k.real_flop_imbalance_pct < 0.5);

        assert!(ContextParallelPrefillPlan::build(4096, 3, 128).is_err());
        assert!(ContextParallelPrefillPlan::build(4096, 16, 128).is_err());
        assert!(ContextParallelPrefillPlan::build(4096, 4, 0).is_err());
    }

    #[test]
    fn test_dfly2_zero_extra_kv_freshness_and_honest_savings_p2_15() {
        let target_layers = 64usize;
        let bytes_per_tok_layer = 20usize;
        // Honest 2-layer baseline standalone drafter (NOT falsely claiming all 64 target layers).
        let drafter_geom = DrafterKvGeometry {
            num_layers: 2,
            bytes_per_token_per_layer: bytes_per_tok_layer,
        };
        for &(ctx, expected_ratio) in &[
            (131_072usize, 64.0f64),
            (524_288usize, 256.0f64),
            (1_048_576usize, 512.0f64),
        ] {
            let plan = DFly2SharedSparseDraftPlan::estimate_for_context(
                42,
                ctx,
                DEFAULT_BLOCK_GRAIN_TOKENS,
                target_layers,
                bytes_per_tok_layer,
                DEFAULT_DSA_SPARSE_TOP_K,
                0xCAFE_BABE,
                17,
                Some(drafter_geom),
            );
            assert_eq!(plan.extra_draft_kv_bytes, 0);
            assert!(plan.shared_block_table_readonly);
            assert_eq!(plan.block_table_generation, 17);
            assert!(plan.is_fresh_for_generation(17));
            assert!(!plan.is_fresh_for_generation(18));
            assert_eq!(plan.dsa_top_k_tokens, 2048);
            assert_eq!(plan.shared_dsa_index_bytes, 2048 * 4);
            assert_eq!(plan.drafter_kv_bytes_avoided, (ctx as u64) * 2 * 20);
            assert!(plan.drafter_kv_bytes_avoided < plan.target_kv_hbm_bytes);
            assert!(approx_eq(
                plan.draft_kv_read_reduction_ratio,
                expected_ratio,
                1e-9
            ));
        }
    }

    #[test]
    fn test_dfly2_exact_dsa_selection_and_bounds_check() {
        let target = TargetKvTableRef {
            seq_id: 9,
            context_len: 1024,
            block_size_tokens: 128,
            num_layers: 32,
            bytes_per_token_per_layer: 16,
            target_block_table_id: 77,
            block_table_generation: 5,
            target_block_ids: vec![100, 101, 202, 203, 304, 305, 406, 407],
        };
        let indices = vec![900, 5, 130, 5, 901, 255];
        let plan =
            DFly2SharedSparseDraftPlan::from_dsa_selection(&target, &indices, 2048, None).unwrap();
        assert_eq!(plan.extra_draft_kv_bytes, 0);
        assert_eq!(plan.drafter_kv_bytes_avoided, 0);
        assert!(plan.is_fresh_for_generation(5));
        assert!(!plan.is_fresh_for_generation(6));
        assert_eq!(plan.selected_token_indices, vec![5, 130, 255, 900, 901]);
        assert_eq!(plan.selected_physical_blocks, vec![100, 101, 407]);

        assert!(
            DFly2SharedSparseDraftPlan::from_dsa_selection(&target, &[1024], 2048, None).is_err()
        );
    }

    #[test]
    fn test_cascade_prefix_12_agent_lanes_80k_of_130k_savings() {
        let planner = CascadePrefixGroupPlanner::with_defaults();
        let shared_blocks = 625; // 625 * 128 = 80,000 shared prefix tokens
        let shared_hashes = make_prefix_hashes(0xA11CE, shared_blocks);
        let shared_ids = make_block_ids(1000, shared_blocks);
        let total_tokens = 130_000usize;
        let suffix_blocks = (total_tokens / 128) - shared_blocks;

        let seqs: Vec<DecodeSequencePrefix> = (0..12u64)
            .map(|lane| {
                let mut hashes = shared_hashes.clone();
                hashes.extend(make_prefix_hashes(0xB000 + lane * 997, suffix_blocks));
                let mut ids = shared_ids.clone();
                ids.extend(make_block_ids(10_000 + (lane as u32) * 1000, suffix_blocks));
                DecodeSequencePrefix::new(lane + 1, total_tokens, hashes, ids)
            })
            .collect();

        let bytes_per_tok = 1_111u64;
        let plan = planner.plan(&seqs, bytes_per_tok);
        assert_eq!(plan.groups.len(), 1);
        assert!(plan.ungrouped_seq_ids.is_empty());
        assert_eq!(plan.mismatched_metadata_seqs, 0);

        let g = &plan.groups[0];
        assert_eq!(g.shared_prefix_tokens, 80_000);
        assert_eq!(g.prefix_tail_block_id, 1000 + shared_blocks as u32 - 1);
        assert_eq!(g.member_seq_ids.len(), 12);
        assert!(approx_eq(g.shared_span_reduction_ratio, 12.0, 1e-12));

        assert_eq!(plan.baseline_kv_tokens_read, 1_560_000);
        assert_eq!(plan.cascade_kv_tokens_read, 680_000);
        assert_eq!(plan.saved_kv_tokens_read, 880_000);
        assert_eq!(plan.saved_kv_bytes_read, 880_000 * bytes_per_tok);
        assert!(plan.total_kv_bandwidth_reduction_ratio > 2.25);
        assert!(plan.total_kv_bandwidth_reduction_ratio < 2.35);
    }

    #[test]
    fn test_cascade_prefix_hash_collision_rejected_by_block_id_p1_t3_2() {
        let planner = CascadePrefixGroupPlanner::with_defaults();
        let colliding_hashes = make_prefix_hashes(0xDEAD_BEEF, 8); // 1,024 tokens

        // Identical 64-bit hashes, DIFFERENT physical KV block IDs -> MUST NOT group!
        let seqs_collide = vec![
            DecodeSequencePrefix::new(1, 1200, colliding_hashes.clone(), make_block_ids(100, 8)),
            DecodeSequencePrefix::new(2, 1200, colliding_hashes.clone(), make_block_ids(500, 8)),
        ];
        let plan = planner.plan(&seqs_collide, 1024);
        assert!(plan.groups.is_empty());
        assert_eq!(plan.ungrouped_seq_ids, vec![1, 2]);
        assert_eq!(plan.saved_kv_tokens_read, 0);

        // Shared physical blocks 0..5, hash collision on block 5..8 with distinct block IDs:
        // stops strictly at block 5 (640 tokens)!
        let mut ids_b = make_block_ids(100, 5);
        ids_b.extend([905, 906, 907]);
        let seqs_partial = vec![
            DecodeSequencePrefix::new(1, 1200, colliding_hashes.clone(), make_block_ids(100, 8)),
            DecodeSequencePrefix::new(2, 1200, colliding_hashes.clone(), ids_b),
        ];
        let p_partial = planner.plan(&seqs_partial, 1024);
        assert_eq!(p_partial.groups.len(), 1);
        assert_eq!(p_partial.groups[0].shared_prefix_blocks, 5);
        assert_eq!(p_partial.groups[0].shared_prefix_tokens, 640);
        assert_eq!(p_partial.groups[0].prefix_tail_block_id, 104);

        // Missing physical block IDs fail closed (never group on hash alone).
        let seqs_missing_ids = vec![
            DecodeSequencePrefix::new(1, 1200, colliding_hashes.clone(), Vec::new()),
            DecodeSequencePrefix::new(2, 1200, colliding_hashes, Vec::new()),
        ];
        let p_missing = planner.plan(&seqs_missing_ids, 1024);
        assert!(p_missing.groups.is_empty());
        assert_eq!(p_missing.mismatched_metadata_seqs, 2);
    }

    #[test]
    fn test_cascade_prefix_max_walk_depth_and_incremental_trie_cache_p1_t3_3() {
        // Walk depth cap stops matching at 4 blocks (512 tokens) even though 10 match.
        let capped = CascadePrefixGroupPlanner::new(CascadePrefixConfig {
            max_walk_depth: Some(4),
            ..Default::default()
        });
        let h10 = make_prefix_hashes(77, 10);
        let id10 = make_block_ids(10, 10);
        let s_pair = vec![
            DecodeSequencePrefix::new(1, 2000, h10.clone(), id10.clone()),
            DecodeSequencePrefix::new(2, 2000, h10.clone(), id10.clone()),
        ];
        let pc = capped.plan(&s_pair, 512);
        assert_eq!(pc.groups.len(), 1);
        assert_eq!(pc.groups[0].shared_prefix_blocks, 4);
        assert_eq!(pc.groups[0].shared_prefix_tokens, 512);

        // Incremental trie cache: step 1 inserts nodes; step 2 (intra-block decode) inserts 0!
        let mut cache = CascadePrefixTrieCache::with_defaults();
        let mut s1 = DecodeSequencePrefix::new(1, 1300, h10.clone(), id10.clone());
        let mut s2 = DecodeSequencePrefix::new(2, 1300, h10.clone(), id10.clone());
        let p1 = cache.plan_cached(&[s1.clone(), s2.clone()], &[1, 1], 1, 512);
        assert_eq!(p1.groups[0].shared_prefix_blocks, 10);
        assert_eq!(cache.stats().last_step_full_inserts, 2);
        assert_eq!(cache.stats().last_step_nodes_inserted, 10); // shared path allocated once!

        // Intra-block decode (+1 token, still 10 full blocks): 100% cache hit, 0 nodes inserted.
        s1.total_tokens = 1301;
        s2.total_tokens = 1301;
        let p2 = cache.plan_cached(&[s1.clone(), s2.clone()], &[1, 1], 2, 512);
        assert_eq!(p2.groups[0].shared_prefix_blocks, 10);
        assert_eq!(cache.stats().last_step_cache_hits, 2);
        assert_eq!(cache.stats().last_step_nodes_inserted, 0);

        // Append 1 new shared full block (block 10): only 1 new trie node allocated!
        s1.total_tokens = 1408;
        s2.total_tokens = 1408;
        s1.prefix_block_hashes.push(0x9999_AAAA);
        s2.prefix_block_hashes.push(0x9999_AAAA);
        s1.prefix_block_ids.push(20);
        s2.prefix_block_ids.push(20);
        let p3 = cache.plan_cached(&[s1.clone(), s2.clone()], &[1, 1], 3, 512);
        assert_eq!(p3.groups[0].shared_prefix_blocks, 11);
        assert_eq!(cache.stats().last_step_incremental_appends, 2);
        assert_eq!(cache.stats().last_step_nodes_inserted, 1);

        // Physical block swap on seq 2 (prefix_version bumped 1 -> 2): group splits cleanly.
        s2.prefix_block_ids = make_block_ids(500, 11);
        let p4 = cache.plan_cached(&[s1.clone(), s2], &[1, 2], 4, 512);
        assert!(p4.groups.is_empty());
        assert_eq!(cache.stats().last_step_cache_hits, 1);
        assert_eq!(cache.stats().last_step_full_inserts, 1);

        // Retiring seq 2 tracks retired count cleanly.
        let p5 = cache.plan_cached(&[s1], &[1], 5, 512);
        assert!(p5.groups.is_empty());
        assert_eq!(cache.stats().last_step_retired_sequences, 1);
        assert_eq!(cache.stats().active_sequences, 1);
    }

    #[test]
    fn test_cascade_prefix_multi_cluster_and_threshold_rejection() {
        let planner = CascadePrefixGroupPlanner::with_defaults();
        let cluster_a = make_prefix_hashes(10, 10); // 1,280 shared tokens
        let ids_a = make_block_ids(100, 10);
        let cluster_b = make_prefix_hashes(20, 6); // 768 shared tokens
        let ids_b = make_block_ids(200, 6);
        let too_short = make_prefix_hashes(30, 3); // 384 tokens < min_shared_tokens (512)
        let ids_short = make_block_ids(300, 3);

        let seqs = vec![
            DecodeSequencePrefix::new(1, 2000, cluster_a.clone(), ids_a.clone()),
            DecodeSequencePrefix::new(2, 2100, cluster_a.clone(), ids_a.clone()),
            DecodeSequencePrefix::new(3, 2200, cluster_a, ids_a),
            DecodeSequencePrefix::new(4, 1500, cluster_b.clone(), ids_b.clone()),
            DecodeSequencePrefix::new(5, 1600, cluster_b, ids_b),
            DecodeSequencePrefix::new(6, 1000, too_short.clone(), ids_short.clone()),
            DecodeSequencePrefix::new(7, 1000, too_short, ids_short),
            DecodeSequencePrefix::new(8, 900, make_prefix_hashes(99, 7), make_block_ids(400, 7)),
        ];

        let plan = planner.plan(&seqs, 1024);
        assert_eq!(plan.groups.len(), 2);
        assert_eq!(plan.groups[0].member_seq_ids, vec![1, 2, 3]);
        assert_eq!(plan.groups[0].shared_prefix_tokens, 1280);
        assert_eq!(plan.groups[1].member_seq_ids, vec![4, 5]);
        assert_eq!(plan.groups[1].shared_prefix_tokens, 768);
        assert_eq!(plan.ungrouped_seq_ids, vec![6, 7, 8]);
        assert_eq!(plan.saved_kv_tokens_read, 2 * 1280 + 768);
    }

    #[test]
    fn test_cascade_prefix_raw_block_hash_mismatch_at_block_zero() {
        let planner = CascadePrefixGroupPlanner::with_defaults();
        let tail = make_prefix_hashes(555, 8);
        let tail_ids = make_block_ids(50, 8);
        let mut h1 = vec![0x1111];
        h1.extend(&tail);
        let mut id1 = vec![1u32];
        id1.extend(&tail_ids);
        let mut h2 = vec![0x2222];
        h2.extend(&tail);
        let mut id2 = vec![2u32];
        id2.extend(&tail_ids);

        let seqs = vec![
            DecodeSequencePrefix::new(1, 1500, h1, id1),
            DecodeSequencePrefix::new(2, 1500, h2, id2),
        ];
        let plan = planner.plan(&seqs, 512);
        assert!(plan.groups.is_empty());
        assert_eq!(plan.ungrouped_seq_ids, vec![1, 2]);
        assert_eq!(plan.saved_kv_tokens_read, 0);
        assert!(approx_eq(plan.total_kv_bandwidth_reduction_ratio, 1.0, 1e-12));
    }

    #[test]
    fn test_cascade_prefix_trie_cache_reclaims_nodes_under_churn() {
        let mut cache = CascadePrefixTrieCache::with_defaults();
        for cycle in 0u64..10_000 {
            let base = cycle.wrapping_mul(17).wrapping_add(1);
            let h = make_prefix_hashes(base, 16);
            let ids = make_block_ids((cycle as u32).wrapping_mul(16), 16);
            let seqs = vec![
                DecodeSequencePrefix::new(cycle * 2 + 1, 2048, h.clone(), ids.clone()),
                DecodeSequencePrefix::new(cycle * 2 + 2, 2048, h, ids),
            ];
            let plan = cache.plan_cached(&seqs, &[1, 1], cycle + 1, 1024);
            assert_eq!(plan.groups.len(), 1);
            assert_eq!(plan.groups[0].shared_prefix_tokens, 2048);
        }
        // Root (1) + at most 16 live nodes (reused every cycle once retired): bounded O(active).
        assert!(
            cache.stats().total_allocated_nodes <= 32,
            "trie arena leaked under 10k churn: total_allocated_nodes={}",
            cache.stats().total_allocated_nodes
        );
        // Retiring everything returns all non-root nodes to free_nodes with zero dangling root edges.
        let empty = cache.plan_cached(&[], &[], 10_001, 1024);
        assert!(empty.groups.is_empty());
        assert_eq!(cache.stats().active_sequences, 0);
        assert_eq!(
            cache.stats().free_list_nodes + 1,
            cache.stats().total_allocated_nodes
        );
    }

    #[test]
    fn test_adaptive_draft_block_size_ladder_and_tp_model_cutoffs() {
        // Canonical TP4 ladder: b=8 (1-4u), b=4 (5-8u), b=2 (9-12u), off (13+u).
        for kind in [
            SpecModelKind::Qwen4,
            SpecModelKind::Glm53Flash,
            SpecModelKind::DeepSeekV4,
            SpecModelKind::GenericMoe,
        ] {
            assert_eq!(adaptive_draft_block_size(0, 4, kind), 0);
            for b in 1..=4 {
                assert_eq!(adaptive_draft_block_size(b, 4, kind), 8, "{kind:?} b={b}");
            }
            for b in 5..=8 {
                assert_eq!(adaptive_draft_block_size(b, 4, kind), 4, "{kind:?} b={b}");
            }
            for b in 9..=12 {
                assert_eq!(adaptive_draft_block_size(b, 4, kind), 2, "{kind:?} b={b}");
            }
            for b in [13, 16, 32, 64] {
                assert_eq!(adaptive_draft_block_size(b, 4, kind), 0, "{kind:?} b={b}");
            }
        }

        // Model-specific TP1 / TP2 / TP8 cutoffs.
        assert_eq!(adaptive_draft_block_size(2, 1, SpecModelKind::Qwen4), 8);
        assert_eq!(adaptive_draft_block_size(4, 1, SpecModelKind::Qwen4), 4);
        assert_eq!(adaptive_draft_block_size(8, 1, SpecModelKind::Qwen4), 2);
        assert_eq!(adaptive_draft_block_size(9, 1, SpecModelKind::Qwen4), 0);

        assert_eq!(adaptive_draft_block_size(1, 1, SpecModelKind::Glm53Flash), 8);
        assert_eq!(adaptive_draft_block_size(2, 1, SpecModelKind::Glm53Flash), 4);
        assert_eq!(adaptive_draft_block_size(5, 1, SpecModelKind::Glm53Flash), 0);

        assert_eq!(adaptive_draft_block_size(6, 2, SpecModelKind::GenericMoe), 4);
        assert_eq!(adaptive_draft_block_size(9, 2, SpecModelKind::GenericMoe), 2);
        assert_eq!(adaptive_draft_block_size(10, 2, SpecModelKind::GenericMoe), 0);

        assert_eq!(adaptive_draft_block_size(8, 8, SpecModelKind::Glm53Flash), 8);
        assert_eq!(adaptive_draft_block_size(16, 8, SpecModelKind::Glm53Flash), 4);
        assert_eq!(adaptive_draft_block_size(28, 8, SpecModelKind::Glm53Flash), 2);
        assert_eq!(adaptive_draft_block_size(29, 8, SpecModelKind::Glm53Flash), 0);

        assert_eq!(adaptive_draft_block_size(6, 8, SpecModelKind::DeepSeekV4), 8);
        assert_eq!(adaptive_draft_block_size(7, 8, SpecModelKind::DeepSeekV4), 4);
        assert_eq!(adaptive_draft_block_size(21, 8, SpecModelKind::DeepSeekV4), 0);

        // Unsupported TP and BlockDiffusion always return 0.
        assert_eq!(adaptive_draft_block_size(1, 3, SpecModelKind::Qwen4), 0);
        assert_eq!(adaptive_draft_block_size(1, 4, SpecModelKind::BlockDiffusion), 0);

        // Model ID classification handles repo-qualified paths case-insensitively.
        assert_eq!(SpecModelKind::from_model_id("Qwen/Qwen4-35B-A3B"), SpecModelKind::Qwen4);
        assert_eq!(SpecModelKind::from_model_id("zai-org/GLM-5.3-Flash/"), SpecModelKind::Glm53Flash);
        assert_eq!(SpecModelKind::from_model_id("deepseek_v4_engram"), SpecModelKind::DeepSeekV4);
        assert_eq!(SpecModelKind::from_model_id("diffusion_gemma"), SpecModelKind::BlockDiffusion);
        assert_eq!(SpecModelKind::from_model_id("mimo_v26_flash"), SpecModelKind::GenericMoe);

        // Drafter preference and lever integration (NativeMtp caps block size at 2).
        let mut levers = SpeedLevers::default();
        let off_dec = select_adaptive_spec_for_levers(2, 4, SpecModelKind::Qwen4, &levers);
        assert_eq!(off_dec.block_size, 0);
        assert_eq!(off_dec.draft_k, 0);

        levers.adaptive_spec_depth = true;
        let auto_dec = select_adaptive_spec_for_levers(2, 4, SpecModelKind::Qwen4, &levers);
        assert_eq!(auto_dec.block_size, 8);
        assert_eq!(auto_dec.draft_k, 7);
        assert_eq!(auto_dec.preferred_drafter, SpecDrafterPreference::Auto);

        levers.prompt_lookup_spec = true;
        let pl_dec = select_adaptive_spec_for_levers(6, 4, SpecModelKind::Qwen4, &levers);
        assert_eq!(pl_dec.block_size, 4);
        assert_eq!(pl_dec.draft_k, 3);
        assert_eq!(pl_dec.preferred_drafter, SpecDrafterPreference::PromptLookup);

        levers.native_mtp_draft = true;
        let mtp_dec = select_adaptive_spec_for_levers(2, 4, SpecModelKind::Glm53Flash, &levers);
        assert_eq!(mtp_dec.block_size, 2);
        assert_eq!(mtp_dec.draft_k, 1);
        assert_eq!(mtp_dec.preferred_drafter, SpecDrafterPreference::NativeMtp);
        let mtp_off = select_adaptive_spec_for_levers(16, 4, SpecModelKind::Glm53Flash, &levers);
        assert_eq!(mtp_off.block_size, 0);
        assert_eq!(mtp_off.draft_k, 0);
    }

    #[test]
    fn test_auto_profile_lookup_exact_nearest_prefill_and_heuristic_fallback() {
        let sample = r#"{
            "schema_version": 1,
            "format": "banz_auto_profile_lookup",
            "levers": {"enforce_4bit_kv_policy": true},
            "decode_count": 2,
            "prefill_count": 2,
            "decode": {
                "glm53_flash|tp4|4|C=4|16K": {
                    "model": "glm53_flash",
                    "topology": "tp4",
                    "cards": 4,
                    "users": 4,
                    "ctx": "16K",
                    "cache_mode": "cold",
                    "draft_mode": "dflash2",
                    "k": 7,
                    "chunk": 2048,
                    "tok_s_total": 312.5
                },
                "glm53_flash|tp4|4|C=8|16K": {
                    "model": "glm53_flash",
                    "topology": "tp4",
                    "cards": 4,
                    "users": 8,
                    "ctx": "16K",
                    "cache_mode": "cold",
                    "draft_mode": "mtp",
                    "k": 2,
                    "chunk": 1024,
                    "tok_s_total": 420.0
                }
            },
            "prefill": {
                "qwen4|tp1|1|C=1|T=4096|cold": {
                    "model": "qwen4",
                    "topology": "tp1",
                    "cards": 1,
                    "users": 1,
                    "ctx": "4K",
                    "prefill_len": 4096,
                    "cache_mode": "cold",
                    "chunk": 2048,
                    "tok_s_total": 3805.0
                },
                "qwen4|tp1|1|C=1|T=16384|cold": {
                    "model": "qwen4",
                    "topology": "tp1",
                    "cards": 1,
                    "users": 1,
                    "ctx": "16K",
                    "prefill_len": 16384,
                    "cache_mode": "cold",
                    "chunk": 1024,
                    "tok_s_total": 2650.0
                }
            }
        }"#;
        let table = AutoProfileLookup::load_from_str(sample).expect("parse sample lookup");
        assert_eq!(table.decode_count(), 2);
        assert_eq!(table.prefill_count(), 2);

        // Exact normalized model name match -> ExactLookup; family-only match -> NearestLookup (P2-10).
        let exact = table.resolve_decode_profile("glm53_flash", "TP4", 4, 4, 16_384, None);
        assert_eq!(exact.source, AutoProfileSource::ExactLookup);
        assert_eq!(exact.draft_mode, "dflash2");
        assert_eq!(exact.k, 7);
        assert_eq!(exact.chunk, 2048);
        let fam = table.resolve_decode_profile("zai-org/GLM-5.3-Flash", "TP4", 4, 4, 16_384, None);
        assert_eq!(fam.source, AutoProfileSource::NearestLookup);
        assert_eq!(fam.draft_mode, "dflash2");

        // Equidistant tie (C=6 between C=4 and C=8) breaks conservatively toward C=8 (lower K).
        let near = table.resolve_decode_profile("glm53_flash", "tp4", 4, 6, 16_000, None);
        assert_eq!(near.source, AutoProfileSource::NearestLookup);
        assert_eq!(near.draft_mode, "mtp");
        assert_eq!(near.k, 2);
        assert_eq!(near.chunk, 1024);

        // Unmatched topology falls back cleanly to built-in adaptive heuristic.
        let lv = SpeedLevers {
            adaptive_spec_depth: true,
            ..SpeedLevers::default()
        };
        let fb = table.resolve_decode_profile("qwen4_35b_a3b", "tp2", 2, 2, 32_768, Some(&lv));
        assert_eq!(fb.source, AutoProfileSource::HeuristicFallback);
        assert_eq!(fb.k, 7);
        assert_eq!(fb.chunk, 1024);

        // Prefill chunk lookup (P6-32 4K->2048, 16K->1024); family match is NearestLookup.
        assert_eq!(
            table.resolve_prefill_chunk("Qwen/Qwen4-35B-A3B", "tp1", 1, 1, 4096, false),
            (2048, AutoProfileSource::NearestLookup)
        );
        assert_eq!(
            table.resolve_prefill_chunk("qwen4", "tp1", 1, 1, 16384, false),
            (1024, AutoProfileSource::ExactLookup)
        );
        assert_eq!(
            table.resolve_prefill_chunk("qwen4", "tp1", 1, 1, 32768, false),
            (1024, AutoProfileSource::NearestLookup)
        );

        // Absent file returns None cleanly & helper uses heuristic fallback.
        assert!(AutoProfileLookup::load_optional_file("nonexistent_auto_profile_lookup_xyz.json").is_none());
        let absent_fb = resolve_auto_profile_or_fallback(None, "glm53_flash", "tp4", 4, 16, 4096, Some(&lv));
        assert_eq!(absent_fb.source, AutoProfileSource::HeuristicFallback);
        assert_eq!(absent_fb.k, 0);
        assert_eq!(absent_fb.chunk, 2048);

        // P2-10 strict schema validation: missing or wrong schema_version/format MUST fail closed;
        // unknown ctx labels skipped; k clamped <=16 and chunk clamped 256..=8192.
        assert!(AutoProfileLookup::load_from_str("{}").is_err());
        assert!(AutoProfileLookup::load_from_str(r#"{"schema_version": 1}"#).is_err());
        assert!(AutoProfileLookup::load_from_str(r#"{"format": "banz_auto_profile_lookup"}"#).is_err());
        assert!(AutoProfileLookup::load_from_str(r#"{"schema_version": 99, "format": "banz_auto_profile_lookup"}"#).is_err());
        assert!(AutoProfileLookup::load_from_str(r#"{"schema_version": 1, "format": "wrong"}"#).is_err());
        let clamped_tbl = AutoProfileLookup::load_from_str(r#"{
            "schema_version": 1,
            "format": "banz_auto_profile_lookup",
            "decode": {
                "bad_ctx": {"model": "glm53_flash", "topology": "tp4", "cards": 4, "users": 1, "ctx": "bogus", "draft_mode": "mtp", "k": 4, "chunk": 512},
                "extreme": {"model": "glm53_flash", "topology": "tp4", "cards": 4, "users": 1, "ctx": "4K", "draft_mode": "dflash2", "k": 999, "chunk": 999999}
            }
        }"#).unwrap();
        assert_eq!(clamped_tbl.decode_count(), 1);
        let csel = clamped_tbl.resolve_decode_profile("glm53_flash", "tp4", 4, 1, 4096, None);
        assert_eq!(csel.k, MAX_AUTO_PROFILE_DRAFT_K);
        assert_eq!(csel.chunk, MAX_AUTO_PROFILE_CHUNK);
    }

    #[test]
    fn test_auto_profile_lookup_skips_non_live_entries_and_real_repo_table() {
        let sample = r#"{
            "schema_version": 1,
            "format": "banz_auto_profile_lookup",
            "decode": {
                "glm53_flash|TP4|4|C=12|short": {
                    "model": "glm53_flash",
                    "topology": "TP4",
                    "cards": 4,
                    "users": 12,
                    "ctx": "short",
                    "draft_mode": "off",
                    "k": 0,
                    "chunk": 2048,
                    "tok_s_total": 265.324,
                    "live_config": true
                },
                "glm53_flash|TP4|4|C=16|short": {
                    "model": "glm53_flash",
                    "topology": "TP4",
                    "cards": 4,
                    "users": 16,
                    "ctx": "short",
                    "draft_mode": "dflash2",
                    "k": 7,
                    "chunk": 2048,
                    "tok_s_total": 540.415,
                    "live_config": false,
                    "non_live_reason": "synthetic 29-token fib prompt with roce_min_bytes=0"
                },
                "qwen4_35b_a3b|TP1|1|C=1|short": {
                    "model": "qwen4_35b_a3b",
                    "topology": "TP1",
                    "cards": 1,
                    "users": 1,
                    "ctx": "short",
                    "draft_mode": "dflash2",
                    "k": 7,
                    "chunk": 1024,
                    "tok_s_total": 999.0,
                    "live_config": false
                }
            },
            "prefill": {
                "glm53_flash|TP4|4|C=1|T=4096|cold": {
                    "model": "glm53_flash",
                    "topology": "TP4",
                    "cards": 4,
                    "users": 1,
                    "ctx": "4K",
                    "prefill_len": 4096,
                    "cache_mode": "cold",
                    "chunk": 4096,
                    "tok_s_total": 9999.0,
                    "live_config": false
                },
                "glm53_flash|TP4|4|C=1|T=8192|cold": {
                    "model": "glm53_flash",
                    "topology": "TP4",
                    "cards": 4,
                    "users": 1,
                    "ctx": "4K",
                    "prefill_len": 8192,
                    "cache_mode": "cold",
                    "chunk": 1024,
                    "tok_s_total": 2000.0
                }
            }
        }"#;

        let table = AutoProfileLookup::load_from_str(sample).expect("parse sample");
        assert_eq!(table.decode_count(), 1);
        assert_eq!(table.prefill_count(), 1);
        assert_eq!(table.non_live_skipped_count(), 3);

        // Synthetic exact match at C=16|short (540.415 t/s) is skipped -> falls back to live C=12|short.
        let sel = table.resolve_decode_profile("glm53_flash", "TP4", 4, 16, 64, None);
        assert_eq!(sel.source, AutoProfileSource::NearestLookup);
        assert_eq!(sel.matched_key.as_deref(), Some("glm53_flash|TP4|4|C=12|short"));
        assert_eq!(sel.tok_s_total, Some(265.324));

        // Model with only non-live entries falls back cleanly to heuristic.
        let qsel = table.resolve_decode_profile("qwen4_35b_a3b", "TP1", 1, 1, 64, None);
        assert_eq!(qsel.source, AutoProfileSource::HeuristicFallback);
        assert_eq!(qsel.matched_key, None);

        // Non-live prefill exact match at T=4096 (chunk=4096) is skipped -> nearest live T=8192 (chunk=1024).
        assert_eq!(
            table.resolve_prefill_chunk("glm53_flash", "TP4", 4, 1, 4096, false),
            (1024, AutoProfileSource::NearestLookup)
        );

        // Validate real repository lookup table excludes the 4 synthetic roce_min_bytes=0 rows.
        let repo_lookup = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("bench_results")
            .join("auto_profile_lookup.json");
        if repo_lookup.is_file() {
            let live_tbl =
                AutoProfileLookup::load_from_file(&repo_lookup).expect("load repo lookup");
            assert!(
                live_tbl.non_live_skipped_count() >= 4,
                "expected at least 4 non-live rows skipped, got {}",
                live_tbl.non_live_skipped_count()
            );
            for (users, blocked_key) in [
                (1, "glm53_flash|TP4|4|C=1|short"),
                (16, "glm53_flash|TP4|4|C=16|short"),
                (24, "glm53_flash|TP4|4|C=24|short"),
                (32, "glm53_flash|TP4|4|C=32|short"),
            ] {
                let r = live_tbl.resolve_decode_profile("glm53_flash", "TP4", 4, users, 64, None);
                assert_ne!(
                    r.matched_key.as_deref(),
                    Some(blocked_key),
                    "non-live row {blocked_key} must not be selected for live C={users}"
                );
            }
        }
    }

    #[test]
    fn r4_01_tp_tier_max_batch_unlocks_qwen4_b32_b64_and_glm_c16_c24_preserving_defaults() {
        // Default presets stay completely unchanged when max_batch is None.
        assert_eq!(TpTier::Tp1.preset_with_max_batch(None).unwrap().burst_max_c, 32);
        assert_eq!(TpTier::Tp2.preset_with_max_batch(None).unwrap().burst_max_c, 12);
        assert_eq!(TpTier::Tp4.preset_with_max_batch(None).unwrap().burst_max_c, 32);
        assert_eq!(TpTier::Tp8.preset_with_max_batch(None).unwrap().burst_max_c, 32);

        // Qwen4 TP1 explicit B=32 and B=64 accepted without artificial clamping.
        let tp1_b32 = TpTier::Tp1.preset_with_max_batch(Some(32)).unwrap();
        assert_eq!(tp1_b32.burst_max_c, 32);
        assert_eq!(tp1_b32.burst_cutoff.cutoff_batch, 32);

        let tp1_b64 = TpTier::Tp1.preset_with_max_batch(Some(64)).unwrap();
        assert_eq!(tp1_b64.burst_max_c, 64);
        assert_eq!(tp1_b64.burst_cutoff.cutoff_batch, 64);
        assert!(tp1_b64.burst_cutoff.max_k_for_batch(63) >= 1);
        assert_eq!(tp1_b64.burst_cutoff.max_k_for_batch(64), 0);

        // GLM-5.3 TP4 C=16 and C=24 accepted cleanly.
        let tp4_c16 = TpTier::Tp4.preset_with_max_batch(Some(16)).unwrap();
        assert_eq!(tp4_c16.burst_max_c, 16);
        let tp4_c24 = TpTier::Tp4.preset_with_max_batch(Some(24)).unwrap();
        assert_eq!(tp4_c24.burst_max_c, 24);
        assert!(tp4_c24.burst_cutoff.max_k_for_batch(23) >= 1);

        // Out-of-range values fail closed.
        assert!(TpTier::Tp1.preset_with_max_batch(Some(0)).is_err());
        assert!(TpTier::Tp1.preset_with_max_batch(Some(65)).is_err());
        assert!(TpTier::Tp2.preset_with_max_batch(Some(33)).is_err());
        assert!(TpTier::Tp4.preset_with_max_batch(Some(65)).is_err());
    }
}
