// SPDX-License-Identifier: Apache-2.0
//! Concurrent Short-Tail Warm-Prefix Batch Prefill Coalescer.
//!
//! Coalesces concurrently-arriving warm-prefix requests with short uncached tails
//! (`<= BANZ_SHORT_TAIL_MAX_TOKENS`, default `256`) — including guided-decoding / JSON-schema
//! requests — into a single `stdin_coalesced_batch` flush so multi-turn and agent workloads
//! execute their uncached tails in ONE batched GPU prefill step instead of serializing
//! one-by-one.
//!
//! Safety & latency invariants:
//! - Fail-closed OFF by default (`BANZ_SHORT_TAIL_BATCH_PREFILL=0`): zero behavior change.
//! - Zero-delay solo `B=1` fast bypass: when no peer request is pending/queued, emits
//!   immediately with `0 us` coalesce delay so single-user TTFT is completely unaffected.
//! - Long or cold prefills bypass short-tail coalescing cleanly without blocking or mixing
//!   into short-tail groups.
//! - Deterministic arrival ordering with strict `max_batch_tokens` and `max_slots` caps.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

/// Opt-in feature flag (`"0"` = disabled / fail-closed default, `"1"` = enabled).
pub const ENV_SHORT_TAIL_BATCH_PREFILL: &str = "BANZ_SHORT_TAIL_BATCH_PREFILL";

/// Maximum uncached tail tokens eligible for short-tail coalescing (clamped `[8 .. 1024]`).
pub const ENV_SHORT_TAIL_MAX_TOKENS: &str = "BANZ_SHORT_TAIL_MAX_TOKENS";

/// Coalesce micro-window in microseconds when `>= 1` peer is queued/active (clamped `[0 .. 5000]`).
pub const ENV_SHORT_TAIL_COALESCE_US: &str = "BANZ_SHORT_TAIL_COALESCE_US";

pub const DEFAULT_SHORT_TAIL_MAX_TOKENS: usize = 256;
pub const MIN_SHORT_TAIL_MAX_TOKENS: usize = 8;
pub const MAX_SHORT_TAIL_MAX_TOKENS: usize = 1024;

pub const DEFAULT_SHORT_TAIL_COALESCE_US: u64 = 500;
pub const MIN_SHORT_TAIL_COALESCE_US: u64 = 0;
pub const MAX_SHORT_TAIL_COALESCE_US: u64 = 5000;

pub const DEFAULT_SHORT_TAIL_MAX_BATCH_TOKENS: usize = 2048;
pub const DEFAULT_SHORT_TAIL_MAX_SLOTS: usize = 24;

/// Parses a boolean env flag cleanly (fail-closed `false` on unset/unknown values).
pub fn parse_env_flag(raw: Option<&str>) -> bool {
    let Some(val) = raw else {
        return false;
    };
    let trimmed = val.trim();
    trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
}

/// Parses and clamps `BANZ_SHORT_TAIL_MAX_TOKENS` to `[8 ..= 1024]`.
pub fn parse_max_short_tail_tokens(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_SHORT_TAIL_MAX_TOKENS)
        .clamp(MIN_SHORT_TAIL_MAX_TOKENS, MAX_SHORT_TAIL_MAX_TOKENS)
}

/// Parses and clamps `BANZ_SHORT_TAIL_COALESCE_US` to `[0 ..= 5000]`.
pub fn parse_short_tail_coalesce_us(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_SHORT_TAIL_COALESCE_US)
        .clamp(MIN_SHORT_TAIL_COALESCE_US, MAX_SHORT_TAIL_COALESCE_US)
}

/// Policy controlling short-tail warm-prefix batch prefill coalescing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortTailBatchPolicy {
    /// Fail-closed default `false` (`BANZ_SHORT_TAIL_BATCH_PREFILL`).
    pub enabled: bool,
    /// Maximum uncached tail length eligible for coalescing (`[8 ..= 1024]`).
    pub max_short_tail_tokens: usize,
    /// Micro-window in microseconds when `>= 1` peer is pending (`[0 ..= 5000]`).
    pub coalesce_window_us: u64,
    /// Maximum combined uncached tail tokens packed into a single coalesced batch.
    pub max_batch_tokens: usize,
    /// Maximum number of requests packed into a single coalesced batch.
    pub max_slots: usize,
}

impl Default for ShortTailBatchPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            max_short_tail_tokens: DEFAULT_SHORT_TAIL_MAX_TOKENS,
            coalesce_window_us: DEFAULT_SHORT_TAIL_COALESCE_US,
            max_batch_tokens: DEFAULT_SHORT_TAIL_MAX_BATCH_TOKENS,
            max_slots: DEFAULT_SHORT_TAIL_MAX_SLOTS,
        }
    }
}

impl ShortTailBatchPolicy {
    /// Reads policy from `BANZ_SHORT_TAIL_*` environment variables with safe clamping.
    pub fn from_env() -> Self {
        let enabled = parse_env_flag(std::env::var(ENV_SHORT_TAIL_BATCH_PREFILL).ok().as_deref());
        let max_short_tail_tokens =
            parse_max_short_tail_tokens(std::env::var(ENV_SHORT_TAIL_MAX_TOKENS).ok().as_deref());
        let coalesce_window_us =
            parse_short_tail_coalesce_us(std::env::var(ENV_SHORT_TAIL_COALESCE_US).ok().as_deref());
        Self {
            enabled,
            max_short_tail_tokens,
            coalesce_window_us,
            max_batch_tokens: DEFAULT_SHORT_TAIL_MAX_BATCH_TOKENS,
            max_slots: DEFAULT_SHORT_TAIL_MAX_SLOTS,
        }
        .clamped()
    }

    /// Constructs a policy with explicit parameters, clamped to valid operating ranges.
    pub fn from_raw(
        enabled: bool,
        max_short_tail_tokens: usize,
        coalesce_window_us: u64,
        max_batch_tokens: usize,
        max_slots: usize,
    ) -> Self {
        Self {
            enabled,
            max_short_tail_tokens,
            coalesce_window_us,
            max_batch_tokens,
            max_slots,
        }
        .clamped()
    }

    /// Returns a copy with all fields clamped to documented safe bounds.
    #[must_use]
    pub const fn clamped(self) -> Self {
        let max_short_tail_tokens = if self.max_short_tail_tokens < MIN_SHORT_TAIL_MAX_TOKENS {
            MIN_SHORT_TAIL_MAX_TOKENS
        } else if self.max_short_tail_tokens > MAX_SHORT_TAIL_MAX_TOKENS {
            MAX_SHORT_TAIL_MAX_TOKENS
        } else {
            self.max_short_tail_tokens
        };
        let coalesce_window_us = if self.coalesce_window_us > MAX_SHORT_TAIL_COALESCE_US {
            MAX_SHORT_TAIL_COALESCE_US
        } else {
            self.coalesce_window_us
        };
        let max_batch_tokens = if self.max_batch_tokens == 0 {
            1
        } else {
            self.max_batch_tokens
        };
        let max_slots = if self.max_slots == 0 {
            1
        } else {
            self.max_slots
        };
        Self {
            enabled: self.enabled,
            max_short_tail_tokens,
            coalesce_window_us,
            max_batch_tokens,
            max_slots,
        }
    }

    /// Classifies an incoming request as `ShortTail`, `ColdOrLongPrefill`, or `Disabled`.
    ///
    /// A request is `ShortTail` when `enabled == true`, it has a warm prefix hit
    /// (`cached_prefix_tokens > 0 || resume_pos > 0`), and `uncached_tail_tokens <= max_short_tail_tokens`.
    /// Guided-decoding / JSON-schema requests (`has_guided_decoding == true`) are fully eligible.
    pub fn classify(&self, meta: &ShortTailRequestMeta) -> ShortTailClass {
        if !self.enabled {
            return ShortTailClass::Disabled;
        }
        let policy = self.clamped();
        let prefix_tokens = meta.effective_prefix_tokens();
        let uncached_tail_tokens = meta.uncached_tail_tokens();
        if prefix_tokens > 0 && uncached_tail_tokens <= policy.max_short_tail_tokens {
            ShortTailClass::ShortTail {
                uncached_tail_tokens,
                prefix_tokens,
                guided: meta.has_guided_decoding,
            }
        } else {
            ShortTailClass::ColdOrLongPrefill {
                uncached_tail_tokens,
                has_warm_prefix: prefix_tokens > 0,
            }
        }
    }

    /// Decides whether an incoming request should coalesce or flush immediately.
    ///
    /// - When `enabled == false`: returns [`CoalesceDecision::Disabled`].
    /// - When the request is not a warm short-tail: returns [`CoalesceDecision::BypassNonShortTail`].
    /// - When `peer_queue_depth == 0` (queue empty / solo `B=1`): returns
    ///   [`CoalesceDecision::SoloFastBypass`] (`0 us` delay!).
    /// - Otherwise (`peer_queue_depth >= 1`): returns [`CoalesceDecision::Coalesce`] with
    ///   the clamped `coalesce_window_us`.
    pub fn coalesce_decision(
        &self,
        meta: &ShortTailRequestMeta,
        peer_queue_depth: usize,
    ) -> CoalesceDecision {
        match self.classify(meta) {
            ShortTailClass::Disabled => CoalesceDecision::Disabled,
            ShortTailClass::ColdOrLongPrefill { .. } => CoalesceDecision::BypassNonShortTail,
            ShortTailClass::ShortTail {
                uncached_tail_tokens,
                guided,
                ..
            } => {
                if peer_queue_depth == 0 {
                    CoalesceDecision::SoloFastBypass
                } else {
                    CoalesceDecision::Coalesce {
                        window_us: self.clamped().coalesce_window_us,
                        uncached_tail_tokens,
                        guided,
                    }
                }
            }
        }
    }
}

/// Request metadata used for short-tail warm-prefix classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShortTailRequestMeta {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub resume_pos: usize,
    pub has_guided_decoding: bool,
}

impl ShortTailRequestMeta {
    /// Effective warm prefix length (`max(cached_prefix_tokens, resume_pos)` bounded by `prompt_tokens`).
    #[inline]
    pub fn effective_prefix_tokens(&self) -> usize {
        self.cached_prefix_tokens
            .max(self.resume_pos)
            .min(self.prompt_tokens)
    }

    /// True if this request reuses a warm prefix via either block cache or checkpoint resume.
    #[inline]
    pub fn has_warm_prefix(&self) -> bool {
        self.effective_prefix_tokens() > 0
    }

    /// Number of uncached prompt tail tokens that must be prefilled.
    #[inline]
    pub fn uncached_tail_tokens(&self) -> usize {
        self.prompt_tokens
            .saturating_sub(self.effective_prefix_tokens())
    }
}

/// Classification outcome for a request under [`ShortTailBatchPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortTailClass {
    Disabled,
    ShortTail {
        uncached_tail_tokens: usize,
        prefix_tokens: usize,
        guided: bool,
    },
    ColdOrLongPrefill {
        uncached_tail_tokens: usize,
        has_warm_prefix: bool,
    },
}

/// Coalescing decision combining request classification and live peer queue depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoalesceDecision {
    Disabled,
    /// Queue empty / solo `B=1`: immediate flush with `0 us` delay.
    SoloFastBypass,
    /// Cold or long prefill (`uncached > max_short_tail` or no warm prefix): bypasses coalescer.
    BypassNonShortTail,
    /// Concurrent warm short-tail with `>= 1` peer: eligible for micro-window batching.
    Coalesce {
        window_us: u64,
        uncached_tail_tokens: usize,
        guided: bool,
    },
}

/// An incoming item queued in [`ShortTailCoalescer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortTailQueuedItem<T> {
    pub seq_id: u64,
    pub meta: ShortTailRequestMeta,
    pub payload: T,
}

/// A single flushed `stdin_coalesced_batch` ready to be written to the runner in arrival order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StdinCoalescedBatch<T> {
    pub items: Vec<ShortTailQueuedItem<T>>,
    pub total_uncached_tail_tokens: usize,
    pub guided_count: usize,
    pub solo_fast_bypass: bool,
    pub was_split_by_budget: bool,
}

impl<T> StdinCoalescedBatch<T> {
    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Result of pushing one item into [`ShortTailCoalescer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortTailPushOutcome<T> {
    /// Immediate batch to flush now (if solo bypass, disabled, cold/long bypass, or capacity split).
    pub flush_now: Option<StdinCoalescedBatch<T>>,
    /// Number of short-tail items currently buffered after this push.
    pub buffered_count: usize,
    /// Coalesce micro-window in microseconds (`0` whenever `flush_now` bypassed buffering).
    pub window_us: u64,
    /// Exact classification/coalesce decision taken for this item.
    pub decision: CoalesceDecision,
}

/// Observability counters tracked by [`ShortTailCoalescer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShortTailCoalescerStats {
    pub solo_fast_bypasses: u64,
    pub cold_or_long_bypasses: u64,
    pub disabled_bypasses: u64,
    pub coalesced_batches: u64,
    pub coalesced_requests: u64,
    pub coalesced_guided_requests: u64,
    pub coalesced_tail_tokens: u64,
    pub budget_splits: u64,
}

/// Deterministic coalescer grouping concurrent warm-prefix short-tail requests into bounded
/// `stdin_coalesced_batch` flushes while guaranteeing `0 us` delay for solo `B=1` traffic.
#[derive(Debug, Clone)]
pub struct ShortTailCoalescer<T> {
    policy: ShortTailBatchPolicy,
    pending: VecDeque<ShortTailQueuedItem<T>>,
    pending_tail_tokens: usize,
    stats: ShortTailCoalescerStats,
}

impl<T> ShortTailCoalescer<T> {
    pub fn new(policy: ShortTailBatchPolicy) -> Self {
        Self {
            policy: policy.clamped(),
            pending: VecDeque::new(),
            pending_tail_tokens: 0,
            stats: ShortTailCoalescerStats::default(),
        }
    }

    pub fn policy(&self) -> ShortTailBatchPolicy {
        self.policy
    }

    pub fn stats(&self) -> ShortTailCoalescerStats {
        self.stats
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn pending_tail_tokens(&self) -> usize {
        self.pending_tail_tokens
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Submits one arriving request with `external_peer_count` indicating how many other requests
    /// are already queued or active outside this coalescer.
    ///
    /// - When `policy.enabled == false`: fails closed and returns `flush_now` immediately.
    /// - When the request is cold or long (`uncached > max_short_tail_tokens`): bypasses
    ///   coalescing and returns `flush_now` immediately without disturbing buffered short-tails.
    /// - When `pending.is_empty() && external_peer_count == 0` (solo `B=1`): triggers
    ///   `solo_fast_bypass` (`window_us = 0`) and returns `flush_now` immediately.
    /// - Otherwise, appends the short-tail item in deterministic arrival order; if adding it
    ///   would exceed `max_batch_tokens` or `max_slots`, flushes the already-buffered batch first
    ///   (`was_split_by_budget = true`) and retains the new item for the next batch.
    pub fn push(
        &mut self,
        item: ShortTailQueuedItem<T>,
        external_peer_count: usize,
    ) -> ShortTailPushOutcome<T> {
        let total_peers = self.pending.len().saturating_add(external_peer_count);
        let decision = self.policy.coalesce_decision(&item.meta, total_peers);

        match decision {
            CoalesceDecision::Disabled => {
                self.stats.disabled_bypasses += 1;
                let batch = Self::single_bypass_batch(item, false);
                ShortTailPushOutcome {
                    flush_now: Some(batch),
                    buffered_count: self.pending.len(),
                    window_us: 0,
                    decision,
                }
            }
            CoalesceDecision::BypassNonShortTail => {
                self.stats.cold_or_long_bypasses += 1;
                let batch = Self::single_bypass_batch(item, false);
                ShortTailPushOutcome {
                    flush_now: Some(batch),
                    buffered_count: self.pending.len(),
                    window_us: 0,
                    decision,
                }
            }
            CoalesceDecision::SoloFastBypass => {
                self.stats.solo_fast_bypasses += 1;
                let batch = Self::single_bypass_batch(item, true);
                ShortTailPushOutcome {
                    flush_now: Some(batch),
                    buffered_count: self.pending.len(),
                    window_us: 0,
                    decision,
                }
            }
            CoalesceDecision::Coalesce {
                window_us,
                uncached_tail_tokens,
                ..
            } => {
                let effective_tail = uncached_tail_tokens.max(1);
                let mut flush_now = None;
                let exceeds_tokens = !self.pending.is_empty()
                    && self
                        .pending_tail_tokens
                        .saturating_add(effective_tail)
                        > self.policy.max_batch_tokens;
                let exceeds_slots = !self.pending.is_empty()
                    && self.pending.len() >= self.policy.max_slots;

                if exceeds_tokens || exceeds_slots {
                    self.stats.budget_splits += 1;
                    flush_now = self.drain_current_pending(true);
                }

                self.pending_tail_tokens = self
                    .pending_tail_tokens
                    .saturating_add(effective_tail);
                self.pending.push_back(item);

                // If the batch is already full after inserting this item and nothing else was
                // flushed on this call, flush immediately without waiting out the micro-window.
                if flush_now.is_none()
                    && (self.pending.len() >= self.policy.max_slots
                        || self.pending_tail_tokens >= self.policy.max_batch_tokens)
                {
                    flush_now = self.drain_current_pending(false);
                }

                ShortTailPushOutcome {
                    flush_now,
                    buffered_count: self.pending.len(),
                    window_us: if self.pending.is_empty() { 0 } else { window_us },
                    decision,
                }
            }
        }
    }

    /// Flushes all currently buffered short-tail items into one `stdin_coalesced_batch`
    /// preserving exact deterministic arrival order.
    pub fn flush_pending(&mut self) -> Option<StdinCoalescedBatch<T>> {
        self.drain_current_pending(false)
    }

    /// Processes a concurrent wave of items in exact arrival order and returns all resulting
    /// `stdin_coalesced_batch` flushes (respecting `max_batch_tokens` and `max_slots`).
    pub fn coalesce_wave<I>(&mut self, items: I, external_peer_count: usize) -> Vec<StdinCoalescedBatch<T>>
    where
        I: IntoIterator<Item = ShortTailQueuedItem<T>>,
    {
        let vec_items: Vec<ShortTailQueuedItem<T>> = items.into_iter().collect();
        let total = vec_items.len();
        let mut out = Vec::new();
        for (idx, item) in vec_items.into_iter().enumerate() {
            let remaining_peers = total.saturating_sub(idx + 1);
            let peers = external_peer_count.saturating_add(remaining_peers);
            let outcome = self.push(item, peers);
            if let Some(batch) = outcome.flush_now {
                out.push(batch);
            }
        }
        if let Some(tail_batch) = self.flush_pending() {
            out.push(tail_batch);
        }
        out
    }

    fn single_bypass_batch(item: ShortTailQueuedItem<T>, solo_fast_bypass: bool) -> StdinCoalescedBatch<T> {
        let tail = item.meta.uncached_tail_tokens();
        let guided = usize::from(item.meta.has_guided_decoding);
        StdinCoalescedBatch {
            items: vec![item],
            total_uncached_tail_tokens: tail,
            guided_count: guided,
            solo_fast_bypass,
            was_split_by_budget: false,
        }
    }

    fn drain_current_pending(&mut self, was_split_by_budget: bool) -> Option<StdinCoalescedBatch<T>> {
        if self.pending.is_empty() {
            self.pending_tail_tokens = 0;
            return None;
        }
        let mut items = Vec::with_capacity(self.pending.len());
        let mut total_uncached_tail_tokens = 0usize;
        let mut guided_count = 0usize;
        while let Some(item) = self.pending.pop_front() {
            total_uncached_tail_tokens = total_uncached_tail_tokens
                .saturating_add(item.meta.uncached_tail_tokens());
            if item.meta.has_guided_decoding {
                guided_count += 1;
            }
            items.push(item);
        }
        self.pending_tail_tokens = 0;

        self.stats.coalesced_batches += 1;
        self.stats.coalesced_requests += items.len() as u64;
        self.stats.coalesced_guided_requests += guided_count as u64;
        self.stats.coalesced_tail_tokens += total_uncached_tail_tokens as u64;

        Some(StdinCoalescedBatch {
            items,
            total_uncached_tail_tokens,
            guided_count,
            solo_fast_bypass: false,
            was_split_by_budget,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn warm_item(seq_id: u64, cached_prefix: usize, tail: usize, guided: bool) -> ShortTailQueuedItem<String> {
        ShortTailQueuedItem {
            seq_id,
            meta: ShortTailRequestMeta {
                prompt_tokens: cached_prefix + tail,
                cached_prefix_tokens: cached_prefix,
                resume_pos: 0,
                has_guided_decoding: guided,
            },
            payload: format!("req-{seq_id}"),
        }
    }

    fn resumed_item(seq_id: u64, resume_pos: usize, tail: usize, guided: bool) -> ShortTailQueuedItem<String> {
        ShortTailQueuedItem {
            seq_id,
            meta: ShortTailRequestMeta {
                prompt_tokens: resume_pos + tail,
                cached_prefix_tokens: 0,
                resume_pos,
                has_guided_decoding: guided,
            },
            payload: format!("resume-{seq_id}"),
        }
    }

    fn cold_item(seq_id: u64, prompt_tokens: usize, guided: bool) -> ShortTailQueuedItem<String> {
        ShortTailQueuedItem {
            seq_id,
            meta: ShortTailRequestMeta {
                prompt_tokens,
                cached_prefix_tokens: 0,
                resume_pos: 0,
                has_guided_decoding: guided,
            },
            payload: format!("cold-{seq_id}"),
        }
    }

    #[test]
    fn solo_b1_fast_bypass_has_zero_delay() {
        let policy = ShortTailBatchPolicy::from_raw(true, 256, 500, 2048, 24);
        let mut coalescer = ShortTailCoalescer::new(policy);

        // Solo warm-prefix request on an empty queue: 0 us delay, immediate flush!
        let outcome = coalescer.push(warm_item(1, 4096, 48, false), 0);
        assert_eq!(outcome.decision, CoalesceDecision::SoloFastBypass);
        assert_eq!(outcome.window_us, 0, "solo B=1 must incur 0 us delay");
        assert_eq!(outcome.buffered_count, 0);
        let batch = outcome.flush_now.expect("solo request must flush immediately");
        assert!(batch.solo_fast_bypass);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.items[0].seq_id, 1);
        assert_eq!(batch.total_uncached_tail_tokens, 48);
        assert_eq!(coalescer.stats().solo_fast_bypasses, 1);
        assert_eq!(coalescer.stats().coalesced_batches, 0);

        // Solo guided-decoding warm-prefix request on empty queue also bypasses with 0 us delay.
        let outcome_g = coalescer.push(resumed_item(2, 2048, 32, true), 0);
        assert_eq!(outcome_g.decision, CoalesceDecision::SoloFastBypass);
        assert_eq!(outcome_g.window_us, 0);
        let batch_g = outcome_g.flush_now.expect("solo guided request flushes immediately");
        assert!(batch_g.solo_fast_bypass);
        assert_eq!(batch_g.guided_count, 1);
        assert_eq!(coalescer.stats().solo_fast_bypasses, 2);
    }

    #[test]
    fn multi_user_b2_to_b24_warm_prefix_and_guided_coalesce_into_one_batch() {
        for batch_size in [2usize, 4, 8, 16, 24] {
            let policy = ShortTailBatchPolicy::from_raw(true, 256, 500, 4096, 24);
            let mut coalescer = ShortTailCoalescer::new(policy);

            let items: Vec<_> = (0..batch_size)
                .map(|i| {
                    let seq_id = (i + 1) as u64;
                    let tail = 24 + (i % 5) * 16; // 24..88 <= 256
                    let guided = i % 2 == 1;
                    if i % 3 == 0 {
                        resumed_item(seq_id, 4096, tail, guided)
                    } else {
                        warm_item(seq_id, 2048, tail, guided)
                    }
                })
                .collect();

            let batches = coalescer.coalesce_wave(items, 0);
            assert_eq!(
                batches.len(),
                1,
                "B={batch_size} concurrent warm short-tails must coalesce into 1 batch"
            );
            let b = &batches[0];
            assert!(!b.solo_fast_bypass);
            assert!(!b.was_split_by_budget);
            assert_eq!(b.len(), batch_size);
            assert_eq!(b.guided_count, batch_size / 2);
            let ids: Vec<u64> = b.items.iter().map(|it| it.seq_id).collect();
            let expected_ids: Vec<u64> = (1..=batch_size as u64).collect();
            assert_eq!(ids, expected_ids, "deterministic arrival order preserved for B={batch_size}");
            assert_eq!(coalescer.stats().coalesced_batches, 1);
            assert_eq!(coalescer.stats().coalesced_requests, batch_size as u64);
            assert_eq!(coalescer.stats().coalesced_guided_requests, (batch_size / 2) as u64);
        }
    }

    #[test]
    fn long_and_cold_prefills_bypass_coalescing_cleanly() {
        let policy = ShortTailBatchPolicy::from_raw(true, 256, 500, 2048, 24);
        let mut coalescer = ShortTailCoalescer::new(policy);

        // Cold short prompt (cached_prefix=0, resume_pos=0): bypasses cleanly!
        let cold_short = coalescer.push(cold_item(10, 64, false), 3);
        assert_eq!(cold_short.decision, CoalesceDecision::BypassNonShortTail);
        assert_eq!(cold_short.window_us, 0);
        assert_eq!(cold_short.flush_now.as_ref().map(StdinCoalescedBatch::len), Some(1));

        // Warm prefix, but uncached tail > 256 (long tail = 257): bypasses cleanly!
        let warm_long = coalescer.push(warm_item(11, 4096, 257, true), 3);
        assert_eq!(warm_long.decision, CoalesceDecision::BypassNonShortTail);
        assert_eq!(warm_long.window_us, 0);
        assert_eq!(warm_long.flush_now.as_ref().map(StdinCoalescedBatch::len), Some(1));

        // Interleave a cold long prefill between two warm short-tail arrivals:
        // short-tail 12 & 14 coalesce together while cold 13 flushes immediately without mixing.
        let o12 = coalescer.push(warm_item(12, 4096, 64, false), 2);
        assert!(o12.flush_now.is_none());
        assert_eq!(o12.buffered_count, 1);
        assert_eq!(o12.window_us, 500);

        let o13 = coalescer.push(cold_item(13, 1024, false), 1);
        assert_eq!(o13.decision, CoalesceDecision::BypassNonShortTail);
        assert_eq!(o13.flush_now.as_ref().unwrap().items[0].seq_id, 13);
        assert_eq!(o13.buffered_count, 1, "cold bypass must not disturb buffered short-tails");

        let o14 = coalescer.push(resumed_item(14, 4096, 96, true), 0);
        assert!(o14.flush_now.is_none());
        assert_eq!(o14.buffered_count, 2);

        let flushed = coalescer.flush_pending().expect("2 coalesced short-tails");
        let ids: Vec<u64> = flushed.items.iter().map(|it| it.seq_id).collect();
        assert_eq!(ids, vec![12, 14]);
        assert_eq!(flushed.total_uncached_tail_tokens, 160);
        assert_eq!(flushed.guided_count, 1);
        assert_eq!(coalescer.stats().cold_or_long_bypasses, 3);
    }

    #[test]
    fn respects_max_batch_tokens_and_max_slots_split_in_arrival_order() {
        // Token-budget split: max_batch_tokens=200, 5 short-tail items of 80 tokens each ->
        // [1,2] (160), [3,4] (160), [5] (80).
        let policy_tok = ShortTailBatchPolicy::from_raw(true, 256, 500, 200, 24);
        let mut c_tok = ShortTailCoalescer::new(policy_tok);
        let items: Vec<_> = (1..=5).map(|id| warm_item(id, 4096, 80, id % 2 == 0)).collect();
        let batches = c_tok.coalesce_wave(items, 0);

        assert_eq!(batches.len(), 3);
        assert_eq!(
            batches[0].items.iter().map(|i| i.seq_id).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(batches[0].total_uncached_tail_tokens, 160);
        assert!(batches[0].was_split_by_budget);

        assert_eq!(
            batches[1].items.iter().map(|i| i.seq_id).collect::<Vec<_>>(),
            vec![3, 4]
        );
        assert_eq!(batches[1].total_uncached_tail_tokens, 160);
        assert!(batches[1].was_split_by_budget);

        assert_eq!(
            batches[2].items.iter().map(|i| i.seq_id).collect::<Vec<_>>(),
            vec![5]
        );
        assert_eq!(batches[2].total_uncached_tail_tokens, 80);
        assert!(!batches[2].was_split_by_budget);
        assert_eq!(c_tok.stats().budget_splits, 2);

        // Slot-cap split: max_slots=3, 7 short-tail items of 32 tokens each ->
        // [1,2,3], [4,5,6], [7].
        let policy_slot = ShortTailBatchPolicy::from_raw(true, 256, 500, 4096, 3);
        let mut c_slot = ShortTailCoalescer::new(policy_slot);
        let items2: Vec<_> = (1..=7).map(|id| warm_item(id, 1024, 32, false)).collect();
        let batches2 = c_slot.coalesce_wave(items2, 0);
        assert_eq!(batches2.len(), 3);
        assert_eq!(
            batches2.iter().map(StdinCoalescedBatch::len).collect::<Vec<_>>(),
            vec![3, 3, 1]
        );
        let flattened: Vec<u64> = batches2
            .iter()
            .flat_map(|b| b.items.iter().map(|i| i.seq_id))
            .collect();
        assert_eq!(flattened, vec![1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn fail_closed_when_disabled() {
        let policy = ShortTailBatchPolicy::default();
        assert!(!policy.enabled, "default policy must be fail-closed OFF");
        let mut coalescer = ShortTailCoalescer::new(policy);

        let items: Vec<_> = (1..=6).map(|id| warm_item(id, 4096, 48, true)).collect();
        let batches = coalescer.coalesce_wave(items, 4);
        assert_eq!(batches.len(), 6, "disabled policy must flush each item individually");
        for (i, b) in batches.iter().enumerate() {
            assert_eq!(b.len(), 1);
            assert_eq!(b.items[0].seq_id, (i + 1) as u64);
            assert!(!b.solo_fast_bypass);
        }
        assert_eq!(coalescer.stats().disabled_bypasses, 6);
        assert_eq!(coalescer.stats().coalesced_batches, 0);
    }

    #[test]
    fn env_parsing_and_clamping_bounds() {
        assert!(!parse_env_flag(None));
        assert!(!parse_env_flag(Some("")));
        assert!(!parse_env_flag(Some("0")));
        assert!(!parse_env_flag(Some("false")));
        assert!(parse_env_flag(Some("1")));
        assert!(parse_env_flag(Some("true")));
        assert!(parse_env_flag(Some("YES")));
        assert!(parse_env_flag(Some(" on ")));

        assert_eq!(parse_max_short_tail_tokens(None), 256);
        assert_eq!(parse_max_short_tail_tokens(Some("2")), 8);
        assert_eq!(parse_max_short_tail_tokens(Some("8")), 8);
        assert_eq!(parse_max_short_tail_tokens(Some("512")), 512);
        assert_eq!(parse_max_short_tail_tokens(Some("4096")), 1024);
        assert_eq!(parse_max_short_tail_tokens(Some("invalid")), 256);

        assert_eq!(parse_short_tail_coalesce_us(None), 500);
        assert_eq!(parse_short_tail_coalesce_us(Some("0")), 0);
        assert_eq!(parse_short_tail_coalesce_us(Some("750")), 750);
        assert_eq!(parse_short_tail_coalesce_us(Some("99999")), 5000);
        assert_eq!(parse_short_tail_coalesce_us(Some("bad")), 500);

        let clamped = ShortTailBatchPolicy::from_raw(true, 1, 99_999, 0, 0);
        assert_eq!(clamped.max_short_tail_tokens, MIN_SHORT_TAIL_MAX_TOKENS);
        assert_eq!(clamped.coalesce_window_us, MAX_SHORT_TAIL_COALESCE_US);
        assert_eq!(clamped.max_batch_tokens, 1);
        assert_eq!(clamped.max_slots, 1);
    }
}
