//! First-Class Block-Diffusion LLM Scheduler for Banz F1 Engine.
//!
//! Serves Diffusion Gemma / LLaDA / Mercury block-diffusion models on Gaudi 2 by:
//! - Managing an active denoising block of `B_diff` tokens (`16, 32, 64, or 128`) that maps
//!   directly onto the exact same MME `R=16..128` descriptor buckets used by `DSpark`/`DFlash2`.
//! - Constructing a bidirectional intra-block attention mask over
//!   `[prefix_kv_len .. prefix_kv_len + B_diff]` while attending causally to the frozen prefix.
//! - Running iterative confidence-threshold unmasking + cosine/linear schedule remasking with
//!   guaranteed `>= 1` token progress per step and early exit when 0 masks remain.
//! - Performing atomic block-causal KV commit ONLY once the active block finalizes.

use std::f64::consts::FRAC_PI_2;
use std::fmt;

use crate::CANONICAL_BLOCK_TOKENS;
use crate::model_registry::{DiffusionConfig, RemaskSchedule, VALID_DIFFUSION_BLOCK_SIZES};

/// Errors produced by Block-Diffusion state transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiffusionError {
    InvalidBlockSize(usize),
    InvalidConfig(String),
    LengthMismatch {
        expected: usize,
        predicted: usize,
        confidences: usize,
    },
    BlockNotFinalized {
        remaining_masks: usize,
    },
    AlreadyFinished,
}

impl fmt::Display for DiffusionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlockSize(b) => {
                write!(
                    f,
                    "invalid diffusion block_size={b}; expected one of {VALID_DIFFUSION_BLOCK_SIZES:?}"
                )
            }
            Self::InvalidConfig(msg) => write!(f, "invalid diffusion config: {msg}"),
            Self::LengthMismatch {
                expected,
                predicted,
                confidences,
            } => write!(
                f,
                "diffusion step slice mismatch: block_size={expected}, predicted={predicted}, confidences={confidences}"
            ),
            Self::BlockNotFinalized { remaining_masks } => write!(
                f,
                "cannot atomically commit KV block while {remaining_masks} masked tokens remain"
            ),
            Self::AlreadyFinished => write!(f, "block-diffusion generation has already finished"),
        }
    }
}

impl std::error::Error for DiffusionError {}

/// Execution plan for a single denoising forward pass over the active block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffusionStepPlan {
    /// Zero-based block index within this generation.
    pub block_index: usize,
    /// Zero-based denoising step index within the active block.
    pub denoise_step: usize,
    /// Frozen causal prefix length already committed in the paged KV cache.
    pub prefix_kv_len: usize,
    /// Active block width `B_diff` (`16, 32, 64, or 128`).
    pub block_size: usize,
    /// MME row bucket executed on Gaudi 2 (`== block_size`, reusing `DSpark`/`DFlash2` MME buckets).
    pub mme_rows: usize,
    /// Inclusive start position of the bidirectional intra-block window (`prefix_kv_len`).
    pub attn_window_start: usize,
    /// Exclusive end position of the bidirectional intra-block window (`prefix_kv_len + block_size`).
    pub attn_window_end: usize,
    /// Current token IDs fed into the denoising pass (`mask_token_id` at still-masked slots).
    pub input_tokens: Vec<u32>,
    /// Intra-block indices in `0..block_size` that are currently masked.
    pub masked_positions: Vec<usize>,
    /// Number of still-masked tokens before this step.
    pub remaining_masks: usize,
    /// Minimum tokens required to unmask on this step according to the schedule + progress floor.
    pub scheduled_min_unmask: usize,
    /// Bidirectional intra-block attention bitmask: one `u128` row per block position (`0..B_diff`),
    /// where bit `j` (`0 <= j < B_diff`) is `1` indicating bidirectional visibility within the block.
    pub bidirectional_block_mask: Vec<u128>,
    /// True only once all masks are resolved and the finalized block should be committed to KV.
    pub ready_for_kv_commit: bool,
}

/// Result of applying one iterative confidence-threshold + schedule-remask step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnmaskStepOutcome {
    pub denoise_step: usize,
    pub unmasked_positions: Vec<usize>,
    pub newly_unmasked: usize,
    pub remaining_masks: usize,
    pub block_finalized: bool,
    /// True if all masks cleared strictly before reaching `max_denoise_steps`.
    pub early_exit: bool,
}

/// Atomic block-causal KV commit record emitted once an active block has 0 remaining masks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockKvCommit {
    pub block_index: usize,
    pub kv_start_pos: usize,
    pub kv_end_pos: usize,
    pub tokens: Vec<u32>,
    pub denoise_steps_used: usize,
    pub early_exited: bool,
    /// True whenever `kv_end_pos` aligns cleanly on a 128-token Gaudi 2 paged-KV block boundary.
    pub kv_page_boundary_aligned: bool,
    pub eos_reached: bool,
}

/// Computes the lower-`block_size`-bits full mask (`(1 << block_size) - 1`, handling `128`).
#[inline]
pub const fn full_block_bitmask(block_size: usize) -> u128 {
    if block_size >= 128 {
        u128::MAX
    } else if block_size == 0 {
        0
    } else {
        (1u128 << block_size) - 1
    }
}

/// Computes the scheduled remaining mask count after completing `denoise_step` (0-indexed)
/// out of `max_denoise_steps` under `Cosine` or `Linear` remasking schedules.
pub fn scheduled_remaining_masks(
    block_size: usize,
    denoise_step: usize,
    max_denoise_steps: usize,
    schedule: RemaskSchedule,
) -> usize {
    if max_denoise_steps == 0 || denoise_step + 1 >= max_denoise_steps {
        return 0;
    }
    let progress = (denoise_step + 1) as f64 / max_denoise_steps as f64;
    let remaining_frac = match schedule {
        RemaskSchedule::Linear => (1.0 - progress).clamp(0.0, 1.0),
        RemaskSchedule::Cosine => (FRAC_PI_2 * progress).cos().clamp(0.0, 1.0),
    };
    ((block_size as f64) * remaining_frac).floor() as usize
}

/// Pure CPU reference kernel for one Block-Diffusion unmasking + remasking step.
///
/// Rules enforced:
/// 1. Early exit immediately if 0 masks remain.
/// 2. Unmasks every currently-masked position whose confidence `>= cfg.confidence_threshold`.
/// 3. Computes schedule target (`Cosine` or `Linear`) and enforces guaranteed
///    `>= max(cfg.min_unmask_per_step, 1)` progress per step (and full unmask on the final step).
/// 4. If threshold-passing tokens are fewer than required, promotes the highest-confidence
///    remaining masked slots (deterministic tie-break by lower position index).
/// 5. Any remaining low-confidence positions stay remasked as `cfg.mask_token_id`.
pub fn unmask_step_cpu_ref(
    current_tokens: &mut [u32],
    is_masked: &mut [bool],
    predicted_tokens: &[u32],
    confidences: &[f32],
    cfg: &DiffusionConfig,
    denoise_step: usize,
) -> Result<UnmaskStepOutcome, DiffusionError> {
    let b = cfg.block_size;
    if !VALID_DIFFUSION_BLOCK_SIZES.contains(&b) {
        return Err(DiffusionError::InvalidBlockSize(b));
    }
    if current_tokens.len() != b
        || is_masked.len() != b
        || predicted_tokens.len() != b
        || confidences.len() != b
    {
        return Err(DiffusionError::LengthMismatch {
            expected: b,
            predicted: predicted_tokens.len(),
            confidences: confidences.len(),
        });
    }

    let mut masked_candidates: Vec<(usize, f32)> = is_masked
        .iter()
        .enumerate()
        .filter_map(|(pos, &masked)| {
            if masked {
                let conf = confidences[pos];
                let sanitized = if conf.is_finite() { conf } else { f32::NEG_INFINITY };
                Some((pos, sanitized))
            } else {
                None
            }
        })
        .collect();

    let initial_remaining = masked_candidates.len();
    if initial_remaining == 0 {
        return Ok(UnmaskStepOutcome {
            denoise_step,
            unmasked_positions: Vec::new(),
            newly_unmasked: 0,
            remaining_masks: 0,
            block_finalized: true,
            early_exit: denoise_step < cfg.max_denoise_steps,
        });
    }

    // Sort descending by confidence, breaking ties deterministically by position ascending.
    masked_candidates.sort_by(|(pos_a, conf_a), (pos_b, conf_b)| {
        conf_b
            .total_cmp(conf_a)
            .then_with(|| pos_a.cmp(pos_b))
    });

    let target_remaining = scheduled_remaining_masks(
        b,
        denoise_step,
        cfg.max_denoise_steps,
        cfg.schedule,
    );
    let schedule_needed = initial_remaining.saturating_sub(target_remaining);
    let min_progress = cfg.min_unmask_per_step.max(1);
    let required_unmask = if denoise_step + 1 >= cfg.max_denoise_steps {
        initial_remaining
    } else {
        schedule_needed.max(min_progress).min(initial_remaining)
    };

    let mut selected = Vec::with_capacity(required_unmask);
    for (idx, &(pos, conf)) in masked_candidates.iter().enumerate() {
        if conf >= cfg.confidence_threshold || idx < required_unmask {
            selected.push(pos);
        }
    }
    selected.sort_unstable();

    for &pos in &selected {
        current_tokens[pos] = predicted_tokens[pos];
        is_masked[pos] = false;
    }

    // Explicitly reinforce mask_token_id at every remasked position.
    for (pos, &masked) in is_masked.iter().enumerate() {
        if masked {
            current_tokens[pos] = cfg.mask_token_id;
        }
    }

    let remaining_masks = initial_remaining - selected.len();
    let block_finalized = remaining_masks == 0;
    let early_exit = block_finalized && (denoise_step + 1 < cfg.max_denoise_steps);

    Ok(UnmaskStepOutcome {
        denoise_step,
        unmasked_positions: selected.clone(),
        newly_unmasked: selected.len(),
        remaining_masks,
        block_finalized,
        early_exit,
    })
}

/// Stateful Block-Diffusion LLM scheduler managing active denoising blocks and atomic KV commits.
#[derive(Debug, Clone)]
pub struct BlockDiffusionState {
    config: DiffusionConfig,
    prefix_kv_len: usize,
    block_index: usize,
    denoise_step: usize,
    active_tokens: Vec<u32>,
    is_masked: Vec<bool>,
    committed_tokens: Vec<u32>,
    total_denoise_steps: usize,
    total_blocks_committed: usize,
    last_block_early_exited: bool,
    eos_reached: bool,
}

impl BlockDiffusionState {
    /// Creates a new Block-Diffusion scheduler initialized after a frozen causal prompt prefix.
    pub fn new(config: DiffusionConfig, initial_prefix_kv_len: usize) -> Result<Self, DiffusionError> {
        if !VALID_DIFFUSION_BLOCK_SIZES.contains(&config.block_size) {
            return Err(DiffusionError::InvalidBlockSize(config.block_size));
        }
        if config.max_denoise_steps == 0 || config.max_denoise_steps > config.block_size {
            return Err(DiffusionError::InvalidConfig(format!(
                "max_denoise_steps={} must be in 1..={}",
                config.max_denoise_steps, config.block_size
            )));
        }
        if !config.confidence_threshold.is_finite()
            || config.confidence_threshold <= 0.0
            || config.confidence_threshold > 1.0
        {
            return Err(DiffusionError::InvalidConfig(format!(
                "confidence_threshold={} must be in (0.0, 1.0]",
                config.confidence_threshold
            )));
        }
        let b = config.block_size;
        Ok(Self {
            active_tokens: vec![config.mask_token_id; b],
            is_masked: vec![true; b],
            config,
            prefix_kv_len: initial_prefix_kv_len,
            block_index: 0,
            denoise_step: 0,
            committed_tokens: Vec::new(),
            total_denoise_steps: 0,
            total_blocks_committed: 0,
            last_block_early_exited: false,
            eos_reached: false,
        })
    }

    pub fn config(&self) -> &DiffusionConfig {
        &self.config
    }

    pub fn prefix_kv_len(&self) -> usize {
        self.prefix_kv_len
    }

    pub fn block_index(&self) -> usize {
        self.block_index
    }

    pub fn denoise_step(&self) -> usize {
        self.denoise_step
    }

    pub fn remaining_masks(&self) -> usize {
        self.is_masked.iter().filter(|&&m| m).count()
    }

    pub fn is_block_finalized(&self) -> bool {
        self.remaining_masks() == 0
    }

    pub fn eos_reached(&self) -> bool {
        self.eos_reached
    }

    pub fn committed_tokens(&self) -> &[u32] {
        &self.committed_tokens
    }

    pub fn total_denoise_steps(&self) -> usize {
        self.total_denoise_steps
    }

    pub fn total_blocks_committed(&self) -> usize {
        self.total_blocks_committed
    }

    /// Produces the execution plan for the next denoising pass over `[prefix_kv_len .. prefix_kv_len + B_diff]`.
    pub fn plan_next_step(&self) -> Result<DiffusionStepPlan, DiffusionError> {
        if self.eos_reached {
            return Err(DiffusionError::AlreadyFinished);
        }
        let b = self.config.block_size;
        let masked_positions: Vec<usize> = self
            .is_masked
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| m.then_some(i))
            .collect();
        let remaining_masks = masked_positions.len();
        let target_rem = scheduled_remaining_masks(
            b,
            self.denoise_step,
            self.config.max_denoise_steps,
            self.config.schedule,
        );
        let scheduled_min_unmask = if remaining_masks == 0 {
            0
        } else if self.denoise_step + 1 >= self.config.max_denoise_steps {
            remaining_masks
        } else {
            remaining_masks
                .saturating_sub(target_rem)
                .max(self.config.min_unmask_per_step.max(1))
                .min(remaining_masks)
        };
        let row_mask = full_block_bitmask(b);
        Ok(DiffusionStepPlan {
            block_index: self.block_index,
            denoise_step: self.denoise_step,
            prefix_kv_len: self.prefix_kv_len,
            block_size: b,
            mme_rows: b,
            attn_window_start: self.prefix_kv_len,
            attn_window_end: self.prefix_kv_len + b,
            input_tokens: self.active_tokens.clone(),
            masked_positions,
            remaining_masks,
            scheduled_min_unmask,
            bidirectional_block_mask: vec![row_mask; b],
            ready_for_kv_commit: remaining_masks == 0,
        })
    }

    /// Applies one denoising step using `unmask_step_cpu_ref`.
    pub fn apply_step_cpu_ref(
        &mut self,
        predicted_tokens: &[u32],
        confidences: &[f32],
    ) -> Result<UnmaskStepOutcome, DiffusionError> {
        if self.eos_reached {
            return Err(DiffusionError::AlreadyFinished);
        }
        let outcome = unmask_step_cpu_ref(
            &mut self.active_tokens,
            &mut self.is_masked,
            predicted_tokens,
            confidences,
            &self.config,
            self.denoise_step,
        )?;
        if outcome.newly_unmasked > 0 {
            self.denoise_step += 1;
            self.total_denoise_steps += 1;
        }
        self.last_block_early_exited = outcome.early_exit;
        Ok(outcome)
    }

    /// Atomically commits a finalized block to the causal KV cache, advancing `prefix_kv_len`
    /// by `finalized_tokens.len()` (exact count on EOS truncation, full `B_diff` otherwise)
    /// and resetting the active denoising buffer for the next block.
    pub fn commit_finalized_block(&mut self) -> Result<BlockKvCommit, DiffusionError> {
        if self.eos_reached {
            return Err(DiffusionError::AlreadyFinished);
        }
        let remaining = self.remaining_masks();
        if remaining > 0 {
            return Err(DiffusionError::BlockNotFinalized {
                remaining_masks: remaining,
            });
        }
        let kv_start_pos = self.prefix_kv_len;
        let mut finalized_tokens = self.active_tokens.clone();
        let mut eos_hit = false;
        if let Some(eos_idx) = finalized_tokens
            .iter()
            .position(|&t| self.config.is_eos_token(t))
        {
            eos_hit = true;
            finalized_tokens.truncate(eos_idx + 1);
        }
        let kv_end_pos = kv_start_pos + finalized_tokens.len();

        // Atomic commit to causal prefix state
        self.prefix_kv_len = kv_end_pos;
        self.committed_tokens.extend_from_slice(&finalized_tokens);
        let commit = BlockKvCommit {
            block_index: self.block_index,
            kv_start_pos,
            kv_end_pos,
            tokens: finalized_tokens,
            denoise_steps_used: self.denoise_step,
            early_exited: self.last_block_early_exited,
            kv_page_boundary_aligned: kv_end_pos.is_multiple_of(CANONICAL_BLOCK_TOKENS),
            eos_reached: eos_hit,
        };

        self.block_index += 1;
        self.total_blocks_committed += 1;
        self.denoise_step = 0;
        self.last_block_early_exited = false;
        self.eos_reached = eos_hit;
        self.active_tokens.fill(self.config.mask_token_id);
        self.is_masked.fill(true);

        Ok(commit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(block_size: usize, max_denoise_steps: usize, schedule: RemaskSchedule) -> DiffusionConfig {
        DiffusionConfig {
            block_size,
            mask_token_id: 999_999,
            eos_token_id: Some(2),
            eos_token_ids: vec![2, 999],
            max_denoise_steps,
            confidence_threshold: 0.85,
            schedule,
            min_unmask_per_step: 1,
            bidirectional_intra_block: true,
        }
    }

    #[test]
    fn bidirectional_mask_and_mme_rows_align_for_16_32_64_128() {
        for b in [16usize, 32, 64, 128] {
            let state = BlockDiffusionState::new(test_cfg(b, 8, RemaskSchedule::Cosine), 256).unwrap();
            let plan = state.plan_next_step().unwrap();
            assert_eq!(plan.block_size, b);
            assert_eq!(plan.mme_rows, b);
            assert_eq!(plan.attn_window_start, 256);
            assert_eq!(plan.attn_window_end, 256 + b);
            assert_eq!(plan.remaining_masks, b);
            assert_eq!(plan.bidirectional_block_mask.len(), b);
            let expected_mask = full_block_bitmask(b);
            assert!(plan.bidirectional_block_mask.iter().all(|&m| m == expected_mask));
            assert_eq!(expected_mask.count_ones() as usize, b);
            assert!(!plan.ready_for_kv_commit);
        }
    }

    #[test]
    fn high_confidence_triggers_early_exit_and_atomic_kv_commit() {
        let mut state =
            BlockDiffusionState::new(test_cfg(32, 16, RemaskSchedule::Cosine), 96).unwrap();

        // Premature commit MUST be rejected while masks remain
        assert!(matches!(
            state.commit_finalized_block(),
            Err(DiffusionError::BlockNotFinalized { remaining_masks: 32 })
        ));

        let preds: Vec<u32> = (100..132).collect();
        let confs = vec![0.95f32; 32]; // all above 0.85 threshold
        let outcome = state.apply_step_cpu_ref(&preds, &confs).unwrap();
        assert_eq!(outcome.newly_unmasked, 32);
        assert_eq!(outcome.remaining_masks, 0);
        assert!(outcome.block_finalized);
        assert!(outcome.early_exit); // exited in 1 step instead of 16!

        let commit = state.commit_finalized_block().unwrap();
        assert_eq!(commit.kv_start_pos, 96);
        assert_eq!(commit.kv_end_pos, 128);
        assert!(commit.kv_page_boundary_aligned); // 96 + 32 = 128!
        assert_eq!(commit.denoise_steps_used, 1);
        assert!(commit.early_exited);
        assert_eq!(commit.tokens, preds);
        assert_eq!(state.prefix_kv_len(), 128);
        assert_eq!(state.remaining_masks(), 32); // reset cleanly for next block!
    }

    #[test]
    fn low_confidence_guarantees_min_progress_and_remasks_rest() {
        // 16 tokens, 16 steps, linear schedule -> at least 1 token per step even when all confidences < threshold
        let mut state =
            BlockDiffusionState::new(test_cfg(16, 16, RemaskSchedule::Linear), 128).unwrap();
        let preds: Vec<u32> = (500..516).collect();
        let mut confs = vec![0.10f32; 16];
        confs[7] = 0.72; // highest, still below 0.85

        let out1 = state.apply_step_cpu_ref(&preds, &confs).unwrap();
        assert_eq!(out1.newly_unmasked, 1);
        assert_eq!(out1.unmasked_positions, vec![7]);
        assert_eq!(out1.remaining_masks, 15);
        assert!(!out1.block_finalized);

        // Verify remasked positions still carry mask_token_id
        let plan2 = state.plan_next_step().unwrap();
        assert_eq!(plan2.input_tokens[7], 507);
        assert_eq!(plan2.input_tokens[0], 999_999);

        // Drive remaining 15 steps to completion
        for step in 1..16 {
            let o = state.apply_step_cpu_ref(&preds, &confs).unwrap();
            assert!(o.newly_unmasked >= 1, "guaranteed progress on step {step}");
        }
        assert!(state.is_block_finalized());
        let commit = state.commit_finalized_block().unwrap();
        assert_eq!(commit.tokens, preds);
        assert_eq!(commit.denoise_steps_used, 16);
        assert!(!commit.early_exited);
    }

    #[test]
    fn cosine_schedule_unmasks_monotonically_and_stops_on_eos() {
        let mut state =
            BlockDiffusionState::new(test_cfg(64, 8, RemaskSchedule::Cosine), 0).unwrap();
        let mut preds: Vec<u32> = (1000..1064).collect();
        preds[12] = 2; // EOS inside finalized block
        let confs = vec![0.30f32; 64]; // below threshold -> pure cosine schedule

        let mut prev_rem = 64;
        let mut steps = 0;
        while !state.is_block_finalized() {
            let o = state.apply_step_cpu_ref(&preds, &confs).unwrap();
            assert!(o.newly_unmasked >= 1);
            assert!(o.remaining_masks < prev_rem);
            prev_rem = o.remaining_masks;
            steps += 1;
        }
        assert!(steps <= 8);
        let commit = state.commit_finalized_block().unwrap();
        assert!(commit.eos_reached);
        assert_eq!(commit.tokens.len(), 13); // truncated cleanly at EOS
        assert_eq!(commit.kv_end_pos, 13); // kv_end_pos matches finalized_tokens.len(), NOT 64!
        assert_eq!(state.prefix_kv_len(), 13);
        assert!(matches!(
            state.plan_next_step(),
            Err(DiffusionError::AlreadyFinished)
        ));
        // Second commit after EOS MUST fail with AlreadyFinished
        assert!(matches!(
            state.commit_finalized_block(),
            Err(DiffusionError::AlreadyFinished)
        ));
    }

    #[test]
    fn supports_multi_eos_token_ids_and_advances_kv_by_truncated_len() {
        let mut cfg = test_cfg(32, 8, RemaskSchedule::Cosine);
        cfg.eos_token_ids = vec![1, 106];
        let mut state = BlockDiffusionState::new(cfg, 100).unwrap();
        let mut preds: Vec<u32> = (500..532).collect();
        preds[5] = 106; // secondary EOS in eos_token_ids (e.g. Gemma <end_of_turn>)
        let confs = vec![0.99f32; 32];
        state.apply_step_cpu_ref(&preds, &confs).unwrap();
        let commit = state.commit_finalized_block().unwrap();
        assert!(commit.eos_reached);
        assert_eq!(commit.tokens.len(), 6);
        assert_eq!(commit.kv_start_pos, 100);
        assert_eq!(commit.kv_end_pos, 106);
        assert_eq!(state.prefix_kv_len(), 106);
        assert!(matches!(
            state.commit_finalized_block(),
            Err(DiffusionError::AlreadyFinished)
        ));
    }
}
