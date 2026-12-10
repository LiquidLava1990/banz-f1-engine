//! CurveK (Dec 2026) — Zero-training online throughput-curve estimator for batched speculative decoding.
//!
//! Tracks exponential moving averages of accepted tokens `E[accept | k]` and step latency
//! `step_ms(B, k)` directly from verifier feedback, picking `k*` that maximizes live
//! `tokens_per_sec = B * (1 + E[accept | k]) / step_ms(B, k)` without static lookup tables.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::ContextRegime;

/// Default concurrency cutoff (`active_b >= cutoff` disables speculation) for unlisted models.
pub const DEFAULT_MTP_CUTOFF_BATCH: usize = 24;

/// JSON-serializable summary of a model's [`MtpCutoffTable`] concurrency policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpCutoffSummary {
    pub model_id: String,
    pub speculation_enabled: bool,
    pub cutoff_batch: usize,
    pub k3_max_batch: usize,
    pub k2_max_batch: usize,
    pub k1_max_batch: usize,
    pub ladder: String,
}

/// Per-model MTP auto-cutoff concurrency policy (`O_WRIGHT_AUTHOR_REPLY2_1206`,
/// `K_PLAN21_FACT_CHECK_1203`).
///
/// Steps speculative draft width smoothly `K=3 -> K=2 -> K=1 -> K=0` once `active_b >= cutoff`
/// so speculative verification never drags down high-batch compute-bound throughput.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpCutoffTable {
    pub model_id: String,
    pub cutoff_batch: usize,
    pub k3_max_batch: usize,
    pub k2_max_batch: usize,
    pub k1_max_batch: usize,
}

impl MtpCutoffTable {
    /// Builds a smooth `K=3 -> K=2 -> K=1 -> K=0` step-down table that shuts off speculation
    /// at `active_b >= cutoff_batch` (`cutoff_batch <= 1` disables speculation entirely).
    pub fn from_cutoff(model_id: impl Into<String>, cutoff_batch: usize) -> Self {
        let model_id = model_id.into();
        let (k3_max_batch, k2_max_batch, k1_max_batch) = match cutoff_batch {
            0 | 1 => (0, 0, 0),
            2 => (0, 0, 1),
            3 => (0, 1, 2),
            c => (c / 4, c / 2, c - 1),
        };
        Self {
            model_id,
            cutoff_batch,
            k3_max_batch,
            k2_max_batch,
            k1_max_batch,
        }
    }

    /// Builds a table with explicit monotonic thresholds clamped so `k3 <= k2 < cutoff_batch`.
    pub fn custom(
        model_id: impl Into<String>,
        k3_max_batch: usize,
        k2_max_batch: usize,
        cutoff_batch: usize,
    ) -> Self {
        let model_id = model_id.into();
        if cutoff_batch <= 1 {
            return Self::disabled(model_id);
        }
        let k1 = cutoff_batch - 1;
        let k2 = k2_max_batch.min(k1);
        let k3 = k3_max_batch.min(k2);
        Self {
            model_id,
            cutoff_batch,
            k3_max_batch: k3,
            k2_max_batch: k2,
            k1_max_batch: k1,
        }
    }

    /// Returns a table that always caps `K = 0` (for pure autoregressive or block-diffusion models).
    pub fn disabled(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            cutoff_batch: 0,
            k3_max_batch: 0,
            k2_max_batch: 0,
            k1_max_batch: 0,
        }
    }

    /// Returns the calibrated, silicon-validated Gaudi 2 MTP concurrency cutoff table for a model ID.
    ///
    /// For `glm53_flash` (`O_MTP_AT_CONCURRENCY_RECHECK_1205`), only `K = 1` is validated on live
    /// Gaudi 2 cards until the multi-token recurrent conv-state CoW layout defect is cleared, so
    /// the default table conservatively caps `max_k = 1` (`K=1(B<=31) -> K=0(B>=32)`).
    /// Call [`Self::for_model_unvalidated_aggressive`] or [`Self::custom`] only after the live
    /// multi-token conv-state CoW gate passes on card.
    pub fn for_model(model_id: &str) -> Self {
        match model_id {
            "glm53_flash" | "glm-5.3-flash" | "glm_5.3_flash" => Self::custom(model_id, 0, 0, 32),
            "qwen4_35b_a3b" | "qwen4-35b-a3b" => Self::from_cutoff(model_id, 24),
            "deepseek_v4_engram" | "deepseek-v4-engram" => Self::from_cutoff(model_id, 32),
            "ernie55_flash" | "ernie-5.5-flash" | "ernie_5.5_flash" => {
                Self::from_cutoff(model_id, 32)
            }
            "mimo_v26_flash" | "mimo-v2.6-flash" | "mimo_v2.6_flash" => {
                Self::from_cutoff(model_id, 24)
            }
            "minimax_m3" | "minimax-m3" => Self::from_cutoff(model_id, 24),
            "qwen_engram" | "qwen-engram" => Self::from_cutoff(model_id, 24),
            "diffusion_gemma" | "diffusion-gemma" => Self::disabled(model_id),
            _ => Self::from_cutoff(model_id, DEFAULT_MTP_CUTOFF_BATCH),
        }
    }

    /// Unvalidated aggressive `K=3 -> K=2 -> K=1 -> K=0` cutoff table retained strictly for
    /// future silicon benchmarking once multi-token conv-state CoW passes live card verification.
    pub fn for_model_unvalidated_aggressive(model_id: &str) -> Self {
        match model_id {
            "glm53_flash" | "glm-5.3-flash" | "glm_5.3_flash" => Self::from_cutoff(model_id, 32),
            other => Self::for_model(other),
        }
    }

    /// Returns the maximum allowed MTP draft width `K` for exact active batch `active_b`,
    /// stepping smoothly `3 -> 2 -> 1 -> 0` and returning `0` whenever `active_b == 0` or
    /// `active_b >= cutoff_batch`.
    pub fn max_k_for_batch(&self, active_b: usize) -> usize {
        if active_b == 0 || self.cutoff_batch <= 1 || active_b >= self.cutoff_batch {
            return 0;
        }
        if self.k3_max_batch > 0 && active_b <= self.k3_max_batch {
            3
        } else if self.k2_max_batch > 0 && active_b <= self.k2_max_batch {
            2
        } else if self.k1_max_batch > 0 && active_b <= self.k1_max_batch {
            1
        } else {
            0
        }
    }

    /// Returns a compact, JSON-serializable summary for `/v1/engine/status`.
    pub fn summary(&self) -> MtpCutoffSummary {
        let speculation_enabled = self.cutoff_batch > 1;
        let ladder = if !speculation_enabled {
            "K=0 (disabled)".to_string()
        } else {
            let mut parts = Vec::with_capacity(4);
            if self.k3_max_batch > 0 {
                parts.push(format!("K=3(B<={})", self.k3_max_batch));
            }
            if self.k2_max_batch > self.k3_max_batch {
                parts.push(format!("K=2(B<={})", self.k2_max_batch));
            }
            if self.k1_max_batch > self.k2_max_batch {
                parts.push(format!("K=1(B<={})", self.k1_max_batch));
            }
            parts.push(format!("K=0(B>={})", self.cutoff_batch));
            parts.join(" -> ")
        };
        MtpCutoffSummary {
            model_id: self.model_id.clone(),
            speculation_enabled,
            cutoff_batch: self.cutoff_batch,
            k3_max_batch: self.k3_max_batch,
            k2_max_batch: self.k2_max_batch,
            k1_max_batch: self.k1_max_batch,
            ladder,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CurveBucket {
    ema_accept: f64,
    ema_step_ms: f64,
    samples: u64,
    last_seen_step: u64,
}

pub struct CurveKEstimator {
    alpha: f64,
    candidates: Vec<u32>,
    explore_interval: u64,
    bucket_steps: HashMap<(usize, ContextRegime), u64>,
    stats: HashMap<(usize, ContextRegime, u32), CurveBucket>,
    mtp_cutoff: Option<MtpCutoffTable>,
}

impl CurveKEstimator {
    pub fn new(candidates: Vec<u32>, alpha: f64) -> Self {
        let mut cands = if candidates.is_empty() {
            vec![0, 1, 3, 7, 15]
        } else {
            candidates
        };
        cands.sort_unstable();
        cands.dedup();
        let clean_alpha = if alpha.is_finite() {
            alpha.clamp(0.05, 0.8)
        } else {
            0.35
        };
        Self {
            alpha: clean_alpha,
            candidates: cands,
            explore_interval: 16,
            bucket_steps: HashMap::new(),
            stats: HashMap::new(),
            mtp_cutoff: None,
        }
    }

    pub fn with_explore_interval(mut self, interval: u64) -> Self {
        self.explore_interval = interval.max(2);
        self
    }

    /// Attaches a per-model [`MtpCutoffTable`] capping speculative width `K` by exact `active_b`.
    pub fn with_mtp_cutoff(mut self, table: MtpCutoffTable) -> Self {
        self.mtp_cutoff = Some(table);
        self
    }

    /// Returns the attached [`MtpCutoffTable`], if configured.
    pub fn mtp_cutoff(&self) -> Option<&MtpCutoffTable> {
        self.mtp_cutoff.as_ref()
    }

    fn effective_max_k(&self, active_b: usize, max_allowed_k: u32) -> u32 {
        match &self.mtp_cutoff {
            Some(table) => {
                let cap = table.max_k_for_batch(active_b).min(u32::MAX as usize) as u32;
                max_allowed_k.min(cap)
            }
            None => max_allowed_k,
        }
    }

    /// Quantize active batch `B` into a coarse bucket so statistics stay warm across slight batch jitter.
    fn batch_bucket(b: usize) -> usize {
        match b {
            0..=2 => 2,
            3..=4 => 4,
            5..=8 => 8,
            9..=16 => 16,
            17..=32 => 32,
            _ => 64,
        }
    }

    /// Records one measured verifier step in the default [`ContextRegime::Short`] bucket
    /// (V1 backward-compatible wrapper around [`Self::record_with_regime`]).
    pub fn observe(&mut self, active_b: usize, k: u32, mean_accepted_drafts: f64, step_ms: f64) {
        self.record_with_regime(active_b, ContextRegime::Short, k, mean_accepted_drafts, step_ms);
    }

    /// Records one measured verifier step keyed by `(batch_bucket, ContextRegime, k)` so
    /// Short (2K), Medium (16K), and Long (130K+) context timings never blend (`P1-21`).
    pub fn record_with_regime(
        &mut self,
        active_b: usize,
        regime: ContextRegime,
        k: u32,
        mean_accepted_drafts: f64,
        step_ms: f64,
    ) {
        if active_b == 0
            || !step_ms.is_finite()
            || step_ms <= 0.0
            || !mean_accepted_drafts.is_finite()
        {
            return;
        }
        let bb = Self::batch_bucket(active_b);
        let step_ref = self.bucket_steps.entry((bb, regime)).or_insert(0);
        *step_ref = step_ref.saturating_add(1);
        let step_num = *step_ref;

        let clamped_acc = mean_accepted_drafts.clamp(0.0, k as f64);
        let entry = self.stats.entry((bb, regime, k)).or_insert(CurveBucket {
            ema_accept: clamped_acc,
            ema_step_ms: step_ms,
            samples: 0,
            last_seen_step: step_num,
        });
        if entry.samples == 0 {
            entry.ema_accept = clamped_acc;
            entry.ema_step_ms = step_ms;
        } else {
            entry.ema_accept = self.alpha * clamped_acc + (1.0 - self.alpha) * entry.ema_accept;
            entry.ema_step_ms = self.alpha * step_ms + (1.0 - self.alpha) * entry.ema_step_ms;
        }
        entry.samples += 1;
        entry.last_seen_step = step_num;
    }

    /// Selects the candidate `k` in [`ContextRegime::Short`] (V1 backward-compatible wrapper
    /// around [`Self::select_k_with_regime`]).
    pub fn select_k(&self, active_b: usize, max_allowed_k: u32, prior_k: u32) -> u32 {
        self.select_k_with_regime(active_b, ContextRegime::Short, max_allowed_k, prior_k)
    }

    /// Selects the candidate `k` for `(active_b, regime)`, capped by both `max_allowed_k` and any
    /// attached [`MtpCutoffTable`] concurrency policy.
    pub fn select_k_with_regime(
        &self,
        active_b: usize,
        regime: ContextRegime,
        max_allowed_k: u32,
        prior_k: u32,
    ) -> u32 {
        let cap = self.effective_max_k(active_b, max_allowed_k);
        self.recommend_with_regime(active_b, regime, cap, prior_k.min(cap))
    }

    /// Selects the candidate `k <= max_allowed_k` in [`ContextRegime::Short`] maximizing live
    /// aggregate throughput (tok/s) (V1 wrapper around [`Self::recommend_with_regime`]).
    pub fn recommend(&self, active_b: usize, max_allowed_k: u32, prior_k: u32) -> u32 {
        self.recommend_with_regime(active_b, ContextRegime::Short, max_allowed_k, prior_k)
    }

    /// Selects the candidate `k <= max_allowed_k` for `(active_b, regime)` maximizing live
    /// aggregate throughput (tok/s), with lightweight cold-start and periodic stale-candidate
    /// exploration isolated per [`ContextRegime`] (`P1-21`).
    pub fn recommend_with_regime(
        &self,
        active_b: usize,
        regime: ContextRegime,
        max_allowed_k: u32,
        prior_k: u32,
    ) -> u32 {
        let max_allowed_k = self.effective_max_k(active_b, max_allowed_k);
        if active_b == 0 || max_allowed_k == 0 {
            return 0;
        }
        let bb = Self::batch_bucket(active_b);
        let clamped_prior = prior_k.min(max_allowed_k);
        let allowed: Vec<u32> = self
            .candidates
            .iter()
            .copied()
            .filter(|&k| k <= max_allowed_k)
            .collect();
        if allowed.is_empty() {
            return clamped_prior;
        }

        let mut observed = 0usize;
        let mut best_k = clamped_prior;
        let mut best_tps = -1.0f64;
        let mut first_unobserved: Option<u32> = None;
        let mut stalest: Option<(u64, u32)> = None;

        for &k in &allowed {
            if let Some(st) = self.stats.get(&(bb, regime, k)) {
                observed += 1;
                if st.ema_step_ms.is_finite() && st.ema_step_ms > 0.0 && st.ema_accept.is_finite() {
                    let tps = (active_b as f64) * (1.0 + st.ema_accept) * 1000.0 / st.ema_step_ms;
                    if tps.is_finite() && tps > best_tps {
                        best_tps = tps;
                        best_k = k;
                    }
                }
                match stalest {
                    None => stalest = Some((st.last_seen_step, k)),
                    Some((old_step, _)) if st.last_seen_step < old_step => {
                        stalest = Some((st.last_seen_step, k));
                    }
                    _ => {}
                }
            } else if first_unobserved.is_none() {
                first_unobserved = Some(k);
            }
        }

        if observed == 0 {
            return clamped_prior;
        }
        // Cold-start exploration: if only 1 candidate has been observed, probe an unobserved
        // candidate (preferring nearest neighbor to prior_k) so we never stick at observed == 1!
        if observed == 1 {
            if let Some(probe) = allowed
                .iter()
                .copied()
                .filter(|k| !self.stats.contains_key(&(bb, regime, *k)))
                .min_by_key(|&k| (k.abs_diff(clamped_prior), k))
            {
                return probe;
            }
            return best_k;
        }

        // Periodic exploration over unobserved or stale candidates prevents permanent lock-in.
        let total_steps = self.bucket_steps.get(&(bb, regime)).copied().unwrap_or(0);
        if total_steps > 0 && total_steps.is_multiple_of(self.explore_interval) {
            if let Some(unobs) = first_unobserved {
                return unobs;
            }
            if let Some((last_step, stale_k)) = stalest
                && total_steps.saturating_sub(last_step) >= self.explore_interval
            {
                return stale_k;
            }
        }

        best_k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_k_picks_higher_k_when_verify_is_cheap_and_drops_k_when_acceptance_collapses() {
        let mut ck = CurveKEstimator::new(vec![0, 1, 3, 7], 0.5);
        // C8 TP4 sweet spot: K=7 accepts 4.2 drafts in 31 ms (1341 tok/s) vs K=0 19 ms (421 tok/s)
        ck.observe(8, 0, 0.0, 19.0);
        ck.observe(8, 3, 2.1, 24.0);
        ck.observe(8, 7, 4.2, 31.0);
        assert_eq!(ck.recommend(8, 7, 3), 7);

        // Hard random-entropy workload: K=7 acceptance crashes to 0.3 while step costs 35 ms -> drops to K=0!
        for _ in 0..8 {
            ck.observe(8, 7, 0.3, 35.0);
            ck.observe(8, 3, 0.2, 26.0);
        }
        assert_eq!(ck.recommend(8, 7, 3), 0);
    }

    #[test]
    fn rejects_non_finite_inputs_and_zero_active_batch() {
        let mut ck = CurveKEstimator::new(vec![0, 1, 3, 7], f64::NAN);
        assert_eq!(ck.recommend(0, 7, 3), 0);
        // NaN/Inf observations must be ignored without poisoning stats
        ck.observe(4, 7, f64::NAN, 20.0);
        ck.observe(4, 7, 3.0, f64::INFINITY);
        ck.observe(4, 7, f64::NEG_INFINITY, 20.0);
        ck.observe(4, 7, 3.0, -5.0);
        assert_eq!(ck.recommend(4, 7, 3), 3);

        ck.observe(4, 0, 0.0, 20.0);
        ck.observe(4, 7, 5.0, 25.0);
        // Poison attempt on already-warm bucket must not corrupt EMA
        ck.observe(4, 7, f64::NAN, 25.0);
        ck.observe(4, 7, 5.0, f64::NAN);
        assert_eq!(ck.recommend(4, 7, 3), 7);
    }

    #[test]
    fn escapes_cold_start_and_periodically_reprobes_stale_high_k() {
        let mut ck = CurveKEstimator::new(vec![0, 3, 7], 0.5).with_explore_interval(4);
        // Step 1: cold-start recommends prior_k=3
        assert_eq!(ck.recommend(8, 7, 3), 3);
        ck.observe(8, 3, 2.0, 25.0);
        // With observed == 1, MUST probe an unobserved candidate instead of repeating 3 forever!
        let second = ck.recommend(8, 7, 3);
        assert_ne!(second, 3);
        ck.observe(8, second, 0.0, 15.0);

        // Make K=0 temporarily beat K=3 & K=7, then drive K=0 until periodic exploration fires
        ck.observe(8, 0, 0.0, 10.0);
        ck.observe(8, 7, 0.1, 40.0);
        let mut explored_higher = false;
        for _ in 0..8 {
            let k = ck.recommend(8, 7, 3);
            if k > 0 {
                explored_higher = true;
                ck.observe(8, k, 5.5, 22.0);
            } else {
                ck.observe(8, 0, 0.0, 10.0);
            }
        }
        assert!(explored_higher, "periodic exploration must re-probe stale candidates");
    }

    #[test]
    fn mtp_cutoff_table_steps_smoothly_for_glm53_and_qwen4() {
        // P1-20: Default GLM-5.3-Flash table enforces conservative silicon-validated max_k = 1 cap.
        let glm = MtpCutoffTable::for_model("glm53_flash");
        assert_eq!(glm.cutoff_batch, 32);
        assert_eq!(glm.k3_max_batch, 0);
        assert_eq!(glm.k2_max_batch, 0);
        assert_eq!(glm.k1_max_batch, 31);
        assert_eq!(glm.max_k_for_batch(0), 0);
        assert_eq!(glm.max_k_for_batch(1), 1);
        assert_eq!(glm.max_k_for_batch(8), 1);
        assert_eq!(glm.max_k_for_batch(16), 1);
        assert_eq!(glm.max_k_for_batch(31), 1);
        assert_eq!(glm.max_k_for_batch(32), 0);
        assert_eq!(glm.max_k_for_batch(64), 0);
        let glm_sum = glm.summary();
        assert!(glm_sum.speculation_enabled);
        assert_eq!(glm_sum.ladder, "K=1(B<=31) -> K=0(B>=32)");

        // Opt-in aggressive table preserves smooth K=3 -> K=2 -> K=1 -> K=0 once CoW gate passes.
        let glm_agg = MtpCutoffTable::for_model_unvalidated_aggressive("glm53_flash");
        assert_eq!(glm_agg.max_k_for_batch(1), 3);
        assert_eq!(glm_agg.max_k_for_batch(8), 3);
        assert_eq!(glm_agg.max_k_for_batch(9), 2);
        assert_eq!(glm_agg.max_k_for_batch(16), 2);
        assert_eq!(glm_agg.max_k_for_batch(17), 1);
        assert_eq!(glm_agg.max_k_for_batch(31), 1);
        assert_eq!(glm_agg.max_k_for_batch(32), 0);
        assert_eq!(
            glm_agg.summary().ladder,
            "K=3(B<=8) -> K=2(B<=16) -> K=1(B<=31) -> K=0(B>=32)"
        );

        let qwen = MtpCutoffTable::for_model("qwen4_35b_a3b");
        assert_eq!(qwen.cutoff_batch, 24);
        assert_eq!(qwen.max_k_for_batch(0), 0);
        assert_eq!(qwen.max_k_for_batch(1), 3);
        assert_eq!(qwen.max_k_for_batch(6), 3);
        assert_eq!(qwen.max_k_for_batch(7), 2);
        assert_eq!(qwen.max_k_for_batch(12), 2);
        assert_eq!(qwen.max_k_for_batch(13), 1);
        assert_eq!(qwen.max_k_for_batch(23), 1);
        assert_eq!(qwen.max_k_for_batch(24), 0);
        assert_eq!(qwen.max_k_for_batch(32), 0);

        // Monotonic non-increasing across B = 1..=128
        for b in 2..=128 {
            assert!(glm.max_k_for_batch(b) <= glm.max_k_for_batch(b - 1));
            assert!(qwen.max_k_for_batch(b) <= qwen.max_k_for_batch(b - 1));
        }

        // Block-diffusion disables MTP speculation completely
        let diff = MtpCutoffTable::for_model("diffusion_gemma");
        assert_eq!(diff.max_k_for_batch(1), 0);
        assert!(!diff.summary().speculation_enabled);

        // Edge cutoffs 0..=4 stay monotonic and well-defined
        assert_eq!(MtpCutoffTable::from_cutoff("c1", 1).max_k_for_batch(1), 0);
        assert_eq!(MtpCutoffTable::from_cutoff("c2", 2).max_k_for_batch(1), 1);
        assert_eq!(MtpCutoffTable::from_cutoff("c2", 2).max_k_for_batch(2), 0);
        assert_eq!(MtpCutoffTable::from_cutoff("c3", 3).max_k_for_batch(1), 2);
        assert_eq!(MtpCutoffTable::from_cutoff("c3", 3).max_k_for_batch(2), 1);
        assert_eq!(MtpCutoffTable::from_cutoff("c3", 3).max_k_for_batch(3), 0);
        let c4 = MtpCutoffTable::from_cutoff("c4", 4);
        assert_eq!(
            (1..=4).map(|b| c4.max_k_for_batch(b)).collect::<Vec<_>>(),
            vec![3, 2, 1, 0]
        );
    }

    #[test]
    fn curve_k_select_k_caps_by_exact_batch_even_inside_shared_bucket() {
        let mut ck = CurveKEstimator::new(vec![0, 1, 2, 3, 7], 0.5)
            .with_mtp_cutoff(MtpCutoffTable::for_model("qwen4_35b_a3b"));
        assert_eq!(ck.mtp_cutoff().unwrap().cutoff_batch, 24);

        // Seed every batch bucket with optimistic high-K throughput so only the cutoff caps K.
        for &b in &[4usize, 10, 20, 48] {
            ck.observe(b, 0, 0.0, 20.0);
            ck.observe(b, 1, 0.9, 21.0);
            ck.observe(b, 2, 1.8, 22.0);
            ck.observe(b, 3, 2.7, 23.0);
            ck.observe(b, 7, 6.0, 25.0);
        }

        assert_eq!(ck.select_k(6, 7, 3), 3);
        assert_eq!(ck.select_k(10, 7, 3), 2);
        // B=20 and B=24 both map to coarse batch_bucket 32; exact cutoff at B=24 MUST still yield 0!
        assert_eq!(ck.select_k(20, 7, 3), 1);
        assert_eq!(ck.select_k(23, 7, 3), 1);
        assert_eq!(ck.select_k(24, 7, 3), 0);
        assert_eq!(ck.select_k(48, 7, 3), 0);
    }

    #[test]
    fn curve_k_isolates_short_medium_and_long_context_regimes() {
        let mut ck = CurveKEstimator::new(vec![0, 1, 3, 7], 0.5);

        // Short context (2K): K=7 is much faster per token (high acceptance, low verify cost).
        ck.record_with_regime(8, ContextRegime::Short, 0, 0.0, 20.0);
        ck.record_with_regime(8, ContextRegime::Short, 7, 5.0, 26.0);

        // Long context (130K): KV bandwidth dominates verify, so K=0 beats K=7 decisively.
        ck.record_with_regime(8, ContextRegime::Long, 0, 0.0, 90.0);
        ck.record_with_regime(8, ContextRegime::Long, 7, 0.5, 280.0);

        // Unobserved Medium regime still falls back cleanly to prior_k without blending.
        assert_eq!(ck.select_k_with_regime(8, ContextRegime::Short, 7, 1), 7);
        assert_eq!(ck.select_k_with_regime(8, ContextRegime::Long, 7, 3), 0);
        assert_eq!(ck.select_k_with_regime(8, ContextRegime::Medium, 7, 3), 3);
        // V1 wrapper defaults to Short.
        assert_eq!(ck.select_k(8, 7, 1), 7);
    }
}
