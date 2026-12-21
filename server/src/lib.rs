// SPDX-License-Identifier: Apache-2.0
//! Apache-2.0 Rust Control Plane for `gaudi-engine` (inspired by `ekzhang/resin`).
//!
//! Encodes all non-negotiable Gaudi 2 scheduling, prefix-cache, fairness, and
//! Depth-2 Async + Adaptive MTP/DSpine contracts across Short (<=4K), Medium (4K-32K),
//! and Long (32K-500K) context regimes:
//! - Jointly-evicted Attention KV (128-token grain) + Recurrent State (KDA/GDN/Conv1d,
//!   4,096-token checkpoint grain per `K_WRIGHT_CACHE_AUTOPSY_1204`) rolling prefix cache
//!   with exact token verification, Prompt-End-Only, End-of-Gen Tail-Fuse snapshots, and
//!   One-Row-Per-Session Supersede.
//! - Fair-Aging Admission (`FAIR_ADMIT_S`) that never resets wait age when slots fill.
//! - True Mixed Prefill + Decode with two-prompt filling and regime-aware dispatch:
//!   Short (<=4K) / Medium (4K-32K tiled MLA) / Long (>32K CP4/CP8 + sparse/absorbed MLA).
//! - Depth-2 Async flight alternation + Adaptive K(B) ladder scaling MTP/DSpine to C8 (TP4) & C16 (TP8).

#[forbid(unsafe_code)]
pub mod concurrency_turbo;
pub mod curve_k;
pub mod dsv41_dsml;
pub mod dsv41_media;
#[cfg(test)]
mod dsv41_hook_tests;
pub mod dsv41_serve;
pub mod dsv41_vision;
pub mod diffusion_loop;
pub mod engram_prefetch;
pub mod ffi;
#[forbid(unsafe_code)]
pub mod host_kv_offload;
#[forbid(unsafe_code)]
pub mod http_server;
pub mod model_registry;
pub mod nanoflow_scheduler;
pub mod prompt_lookup;
#[forbid(unsafe_code)]
pub mod radix_prefix;
#[forbid(unsafe_code)]
pub mod runner_bridge;
#[forbid(unsafe_code)]
pub mod short_tail_batch;
#[forbid(unsafe_code)]
pub mod speed_levers;
pub mod stop_holdback;
pub mod supervisor;
#[forbid(unsafe_code)]
pub mod vocab_bitmask;

pub use concurrency_turbo::{
    AdaptiveSpecDecision, AutoProfileEntry, AutoProfileLookup, AutoProfileSelection,
    AutoProfileSource, DEFAULT_AUTO_PROFILE_LOOKUP_PATH, SpecDrafterPreference, SpecModelKind,
    adaptive_draft_block_size, ctx_tokens_to_bucket, resolve_auto_profile_or_fallback,
    select_adaptive_spec_for_levers, select_adaptive_spec_policy,
};
pub use curve_k::{CurveKEstimator, MtpCutoffSummary, MtpCutoffTable};
pub use diffusion_loop::{BlockDiffusionState, DiffusionStepPlan, unmask_step_cpu_ref};
pub use engram_prefetch::{
    DEFAULT_PAD_TOKEN_SENTINEL, EngramPrefetchPlan, EngramTableLayout, PlePrimeLayout,
    PleStorageDtype,
};
pub use host_kv_offload::{
    AllocatedSeqKv, CompressedKvBlock, HostKvCacheKey, HostKvOffloadCache, HostKvOffloadError,
    HostKvOffloadMetrics, HostKvOffloadSnapshot, HostOffloadPayload, KvAllocError,
    NVME_PREFIX_HEADER_BYTES, NVME_PREFIX_MAGIC, NvmePrefixError, NvmePrefixL2Metrics,
    NvmePrefixL2Snapshot, NvmePrefixL2Store, NvmeStoreOutcome, PagedKvBlockAllocator,
    RecurrentStateKind, RecurrentStateSnapshot, compute_model_topology_fingerprint, ieee_crc32,
};
pub use model_registry::{
    AttentionKind, DecodeLoopMode, DiffusionConfig, EngramConfig, FfnKind, ModelRegistry,
    ModelSpec, RecurrentKind, ShardingPolicy, SparseIndexerConfig,
};
pub use radix_prefix::{
    DEFAULT_RADIX_MAX_BYTES, DEFAULT_RADIX_MAX_ENTRIES, EvictedCheckpoint, IdleOffloadCandidate,
    RadixCheckpointMeta, RadixInsertRequest, RadixInsertResult, RadixPrefixMatch,
    RadixPrefixStats, RadixPrefixTree,
};
pub use runner_bridge::{
    DEFAULT_ADMIT_COALESCE_US, DEFAULT_MAX_REPEAT_WINDOW, DEFAULT_PREFILL_BUDGET_CONCURRENT_TOKENS,
    DEFAULT_PREFILL_BUDGET_SOLO_TOKENS, DEFAULT_PREFILL_BUDGET_TOKENS,
    DEFAULT_RUNNER_PREFILL_TIMEOUT_SECS, DEFAULT_RUNNER_STARTUP_TIMEOUT_SECS,
    DEFAULT_RUNNER_WATCHDOG_TIMEOUT_SECS, RunnerBridge, RunnerBridgeConfig, RunnerBridgeSnapshot,
    RunnerEventStats, RunnerGenerateRequest, RunnerProtocolCaps, RunnerStreamHandle,
    RunnerTokenEvent, RunnerToolCallEvent, StreamingTagParser, TokenGuardAbort, TokenStreamGuard,
    ToolCallFormat, compute_prefill_budget_tokens, compute_wire_prefill_budget_override,
    default_admit_coalesce_us, is_valid_tool_call_id, next_unique_tool_call_id,
    resolve_prefill_budget_tokens,
};
pub use short_tail_batch::{
    CoalesceDecision, DEFAULT_SHORT_TAIL_COALESCE_US, DEFAULT_SHORT_TAIL_MAX_BATCH_TOKENS,
    DEFAULT_SHORT_TAIL_MAX_SLOTS, DEFAULT_SHORT_TAIL_MAX_TOKENS, ENV_SHORT_TAIL_BATCH_PREFILL,
    ENV_SHORT_TAIL_COALESCE_US, ENV_SHORT_TAIL_MAX_TOKENS, MAX_SHORT_TAIL_COALESCE_US,
    MAX_SHORT_TAIL_MAX_TOKENS, MIN_SHORT_TAIL_COALESCE_US, MIN_SHORT_TAIL_MAX_TOKENS,
    ShortTailBatchPolicy, ShortTailClass, ShortTailCoalescer, ShortTailCoalescerStats,
    ShortTailPushOutcome, ShortTailQueuedItem, ShortTailRequestMeta, StdinCoalescedBatch,
};
pub use speed_levers::{
    ApplyOptions, Fp6WeightUnpack, LeverError, LeverSafety, LeverSource, SpeedLevers,
};
pub use stop_holdback::{FilterStep, StopHoldbackFilter, StopReason};
pub use supervisor::{
    ClusterLaunchPlan, DpPrefixRouter, DpRouterTelemetry, HostTopology, RankPlacement,
    ReplicaLaunchPlan, Supervisor,
};
pub use vocab_bitmask::{
    APPLY_VOCAB_BITMASK_KERNEL, JsonGrammarState, JsonPhase, StructuredOutputConstraint,
    VocabBitmaskMetadata,
};

use std::collections::{HashMap, VecDeque};

pub const CANONICAL_BLOCK_TOKENS: usize = 128;

/// Attention KV paged-block reuse grain in tokens (`128`), locked to [`CANONICAL_BLOCK_TOKENS`].
pub const KV_GRAIN_TOKENS: usize = CANONICAL_BLOCK_TOKENS;

/// Backward-compatible alias for [`KV_GRAIN_TOKENS`] (`128` tokens).
pub const PREFIX_BLOCK_GRAIN_TOKENS: usize = KV_GRAIN_TOKENS;

/// Recurrent STATE (KDA/GDN/Conv1d) checkpoint grain in tokens (`4096`).
///
/// Per `K_WRIGHT_CACHE_AUTOPSY_1204`, 128-token state snapshots diverge on the 1- and 2-page
/// STATE ring (`6 of 6 diverged`); recurrent state must only be checkpointed at 4,096-token
/// boundaries while attention KV continues reusing at 128-token [`KV_GRAIN_TOKENS`] grain (`P1-18`).
pub const STATE_CHECKPOINT_GRAIN_TOKENS: usize = 4_096;

/// Floors `tokens` to the canonical `4,096`-token recurrent STATE checkpoint grain (`P1-18`).
#[inline]
pub const fn align_state_checkpoint_tokens(tokens: usize) -> usize {
    (tokens / STATE_CHECKPOINT_GRAIN_TOKENS) * STATE_CHECKPOINT_GRAIN_TOKENS
}

/// 128-bit rolling prefix digest `(lo, hi)` over canonical 128-token KV blocks (`P1-16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PrefixDigest128 {
    pub lo: u64,
    pub hi: u64,
}

impl PrefixDigest128 {
    /// Folds the 128-bit digest into a single well-mixed `u64` routing key (e.g., for `DpPrefixRouter`).
    #[inline]
    pub const fn derive_u64_key(self) -> u64 {
        splitmix64(self.lo ^ self.hi.rotate_left(31))
    }
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
const fn sip_arx_mix(s0: &mut u64, s1: &mut u64, m: u64) {
    *s0 = s0.wrapping_add(m);
    *s1 ^= *s0;
    *s1 = s1.rotate_left(17);
    *s0 = s0.rotate_left(32);
    *s0 = s0.wrapping_add(*s1);
    *s1 ^= m;
    *s1 = s1.rotate_left(21);
}

/// Computes chained 128-bit rolling prefix hashes for every complete [`KV_GRAIN_TOKENS`] (`128`)
/// block in `tokens`: `out[k] = H(out[k - 1], block_k)` (`P1-16`).
///
/// Uses dual cross-coupled SplitMix64 + SipHash-style ARX mixing (zero external crates required
/// for `--offline` builds). Callers performing prefix reuse MUST still verify exact token
/// equality on hit via [`JointPrefixCache::lookup_longest_prefix`].
pub fn compute_rolling_block_hashes(tokens: &[u32]) -> Vec<PrefixDigest128> {
    let num_blocks = tokens.len() / KV_GRAIN_TOKENS;
    let mut out = Vec::with_capacity(num_blocks);
    // Distinct SipHash/irrational initialization vectors for the two 64-bit lanes.
    let mut s0: u64 = 0x736F_6D65_7073_6575;
    let mut s1: u64 = 0x646F_7261_6E64_6F6D;
    let mut s2: u64 = 0x6C79_6765_6E65_7261;
    let mut s3: u64 = 0x7465_6462_7974_6573;

    for block_idx in 0..num_blocks {
        let base = block_idx * KV_GRAIN_TOKENS;
        let block = &tokens[base..base + KV_GRAIN_TOKENS];
        let tag = (block_idx as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        sip_arx_mix(&mut s0, &mut s1, tag);
        sip_arx_mix(&mut s2, &mut s3, tag ^ 0x517C_C1B7_2722_0A95);

        // Pack pairs of u32 tokens into u64 words for fast, order-sensitive avalanche mixing.
        for pair in block.as_chunks::<2>().0 {
            let word = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
            sip_arx_mix(&mut s0, &mut s1, word);
            sip_arx_mix(&mut s2, &mut s3, word.rotate_left(29) ^ 0xD6E8_FEB8_6659_FD93);
        }
        // Cross-couple both lanes before finalizing this block's chained digest.
        let lo = splitmix64(s0 ^ s2.rotate_left(13) ^ (block_idx as u64));
        let hi = splitmix64(s1 ^ s3.rotate_left(41) ^ 0xA5A3_564E_27F8_862D);
        s0 ^= hi;
        s2 ^= lo;
        out.push(PrefixDigest128 { lo, hi });
    }
    out
}

/// Derives a stable non-request-counter `u64` session key from the first two canonical
/// 128-token blocks (`256` tokens, covering system prompt + first user turn) or all tokens
/// when the prompt is shorter than 256 tokens (`P1-17`).
pub fn hash_session_prefix(tokens: &[u32]) -> u64 {
    let span = &tokens[..tokens.len().min(2 * KV_GRAIN_TOKENS)];
    let mut s0: u64 = 0x243F_6A88_85A3_08D3;
    let mut s1: u64 = 0x1319_8A2E_0370_7344;
    sip_arx_mix(&mut s0, &mut s1, span.len() as u64);
    for &t in span {
        sip_arx_mix(&mut s0, &mut s1, u64::from(t).wrapping_add(1));
    }
    splitmix64(s0 ^ s1.rotate_left(23))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContextRegime {
    /// <= 4K tokens: flat unpadded pack, zero tile split, aggressive K(B) spec, Streaming TPC/Rolling-SRAM MoE.
    Short,
    /// 4K..=32K tokens: fused prefill select + 512-row MLA prefill tiles (our proven mid-context win).
    Medium,
    /// > 32K..500K tokens: CP4/CP8 macro-chunk prefill + sparse indexer + absorbed INT4 MLA + Host-RAM swap.
    Long,
}

impl ContextRegime {
    pub fn classify(context_tokens: usize) -> Self {
        if context_tokens <= 4_096 {
            Self::Short
        } else if context_tokens <= 32_768 {
            Self::Medium
        } else {
            Self::Long
        }
    }
}

/// Jointly-evicted KV + Recurrent State entry keyed by 128-token prefix hash.
///
/// Entries inserted via [`JointPrefixCache::insert_prefix_tokens`] retain both the 128-bit
/// rolling digest and the exact token span so [`JointPrefixCache::lookup_longest_prefix`]
/// guarantees exact token equality with zero hash-collision aliasing (`P1-16`).
#[derive(Debug, Clone)]
pub struct JointPrefixEntry {
    pub prefix_hash: u64,
    pub aligned_tokens: usize,
    pub session_id: u64,
    pub kv_logical_block_id: u64,
    pub recurrent_state_row_id: u64,
    pub is_junction_or_shared: bool,
    pub last_touch: u64,
    /// Optional 128-bit rolling prefix digest for longest-prefix matching.
    pub digest_128: Option<PrefixDigest128>,
    /// Optional exact aligned prefix token IDs verified on longest-prefix hits.
    pub tokens: Option<Vec<u32>>,
    /// True iff `aligned_tokens` lands on a [`STATE_CHECKPOINT_GRAIN_TOKENS`] (`4096`) boundary.
    pub has_state_checkpoint: bool,
}

/// Snapshot of prefix/radix KV cache lookup, hit, and matched-token counters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefixCacheStats {
    pub entries: usize,
    pub capacity: usize,
    pub total_lookups: u64,
    pub total_hits: u64,
    pub total_misses: u64,
    pub total_matched_tokens: u64,
    pub total_evictions: u64,
    pub total_supersedes: u64,
    pub hit_rate: f64,
}

/// Jointly-evicted prefix cache implementing:
/// - Split grains: `128`-token KV reuse ([`KV_GRAIN_TOKENS`]) and `4,096`-token recurrent
///   STATE checkpoints ([`STATE_CHECKPOINT_GRAIN_TOKENS`])
/// - Rolling per-128-block 128-bit longest-prefix lookup with exact token verification
/// - Prompt-End-Only & End-of-Gen Tail-Fuse snapshot insertion
/// - One-Row-Per-Session Supersede (demotes session's previous non-shared row so 304 rows
///   hold 304 idle sessions instead of 304 turns)
/// - Joint eviction: Attention KV block and Recurrent State row always evict atomically.
pub struct JointPrefixCache {
    capacity: usize,
    clock: u64,
    entries: HashMap<u64, JointPrefixEntry>,
    digest_index: HashMap<PrefixDigest128, Vec<u64>>,
    session_latest_hash: HashMap<u64, u64>,
    pub total_evictions: u64,
    pub total_supersedes: u64,
    pub total_lookups: u64,
    pub total_hits: u64,
    pub total_matched_tokens: u64,
}

impl JointPrefixCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            clock: 0,
            entries: HashMap::new(),
            digest_index: HashMap::new(),
            session_latest_hash: HashMap::new(),
            total_evictions: 0,
            total_supersedes: 0,
            total_lookups: 0,
            total_hits: 0,
            total_matched_tokens: 0,
        }
    }

    /// Floors `tokens` to the canonical `128`-token KV prefix-cache reuse grain.
    pub const fn align_prefix_tokens(tokens: usize) -> usize {
        (tokens / KV_GRAIN_TOKENS) * KV_GRAIN_TOKENS
    }

    /// Floors `tokens` to the canonical `4,096`-token recurrent STATE checkpoint grain (`P1-18`).
    pub const fn align_state_checkpoint_tokens(tokens: usize) -> usize {
        align_state_checkpoint_tokens(tokens)
    }

    /// Returns `true` iff `tokens` is a non-zero multiple of [`STATE_CHECKPOINT_GRAIN_TOKENS`].
    pub const fn is_state_checkpoint_boundary(tokens: usize) -> bool {
        tokens > 0 && tokens.is_multiple_of(STATE_CHECKPOINT_GRAIN_TOKENS)
    }

    /// Returns the enforced KV prefix-cache block grain (`128` tokens).
    pub const fn block_grain_tokens(&self) -> usize {
        KV_GRAIN_TOKENS
    }

    /// Returns the enforced recurrent STATE checkpoint grain (`4096` tokens).
    pub const fn state_checkpoint_grain_tokens(&self) -> usize {
        STATE_CHECKPOINT_GRAIN_TOKENS
    }

    /// Returns the maximum number of resident entries held by this cache.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn remove_from_digest_index(&mut self, digest: PrefixDigest128, key: u64) {
        if let Some(bucket) = self.digest_index.get_mut(&digest) {
            bucket.retain(|&k| k != key);
            if bucket.is_empty() {
                self.digest_index.remove(&digest);
            }
        }
    }

    fn evict_lru_if_full(&mut self, incoming_key: u64) -> Option<JointPrefixEntry> {
        if self.entries.contains_key(&incoming_key) || self.entries.len() < self.capacity {
            return None;
        }
        let (&victim_hash, _) = self
            .entries
            .iter()
            .min_by_key(|(hash, e)| (e.last_touch, **hash))?;
        let victim = self.entries.remove(&victim_hash)?;
        self.total_evictions += 1;
        if let Some(d) = victim.digest_128 {
            self.remove_from_digest_index(d, victim_hash);
        }
        if victim.is_junction_or_shared {
            self.session_latest_hash.retain(|_, h| *h != victim_hash);
        } else if self.session_latest_hash.get(&victim.session_id) == Some(&victim_hash) {
            self.session_latest_hash.remove(&victim.session_id);
        }
        Some(victim)
    }

    fn apply_session_supersede(&mut self, session_id: u64, incoming_key: u64) {
        if let Some(prev_hash) = self.session_latest_hash.insert(session_id, incoming_key)
            && prev_hash != incoming_key
            && let Some(prev) = self.entries.get_mut(&prev_hash)
            && prev.session_id == session_id
            && !prev.is_junction_or_shared
        {
            prev.last_touch = 0; // Demote straight to LRU head for immediate reuse
            self.total_supersedes += 1;
        }
    }

    /// Snapshots a prompt-end or end-of-gen boundary aligned to 128 tokens (legacy `u64` hash API).
    /// Automatically supersedes the session's previous non-shared row so idle sessions survive
    /// without per-entry STATE pins causing LRU thrash.
    pub fn insert_snapshot(
        &mut self,
        session_id: u64,
        prefix_hash: u64,
        tokens: usize,
        kv_logical_block_id: u64,
        recurrent_state_row_id: u64,
        is_junction_or_shared: bool,
    ) -> Option<JointPrefixEntry> {
        let aligned = Self::align_prefix_tokens(tokens);
        if aligned == 0 {
            return None;
        }
        self.clock += 1;
        self.apply_session_supersede(session_id, prefix_hash);
        let evicted = self.evict_lru_if_full(prefix_hash);

        // Promote duplicate cross-session hits to shared/junction so neither session can demote it.
        let effective_shared = is_junction_or_shared
            || self
                .entries
                .get(&prefix_hash)
                .is_some_and(|e| e.is_junction_or_shared || e.session_id != session_id);

        let displaced = self.entries.insert(
            prefix_hash,
            JointPrefixEntry {
                prefix_hash,
                aligned_tokens: aligned,
                session_id,
                kv_logical_block_id,
                recurrent_state_row_id,
                is_junction_or_shared: effective_shared,
                last_touch: self.clock,
                digest_128: None,
                tokens: None,
                has_state_checkpoint: Self::is_state_checkpoint_boundary(aligned),
            },
        );
        if let Some(ref old) = displaced
            && let Some(old_digest) = old.digest_128
        {
            self.remove_from_digest_index(old_digest, prefix_hash);
        }
        evicted.or(displaced)
    }

    /// Inserts a token-backed prefix snapshot aligned to [`KV_GRAIN_TOKENS`] (`128`), indexed
    /// by its chained 128-bit rolling block digest so follow-up turns match via
    /// [`Self::lookup_longest_prefix`] with exact token-equality verification (`P1-16`).
    pub fn insert_prefix_tokens(
        &mut self,
        session_id: u64,
        tokens: &[u32],
        kv_logical_block_id: u64,
        recurrent_state_row_id: u64,
        is_junction_or_shared: bool,
    ) -> Option<JointPrefixEntry> {
        let aligned = Self::align_prefix_tokens(tokens.len());
        if aligned == 0 {
            return None;
        }
        let span = &tokens[..aligned];
        let rolling = compute_rolling_block_hashes(span);
        let digest = *rolling.last()?;

        // Reuse the existing slot only if exact tokens match; otherwise probe a distinct key
        // so hash collisions can never overwrite or alias another session's prefix.
        let existing_exact_key = self.digest_index.get(&digest).and_then(|keys| {
            keys.iter()
                .copied()
                .find(|k| self.entries.get(k).is_some_and(|e| e.tokens.as_deref() == Some(span)))
        });
        let entry_key = if let Some(k) = existing_exact_key {
            k
        } else {
            let mut candidate = digest.derive_u64_key();
            while self.entries.contains_key(&candidate) {
                candidate = candidate.wrapping_add(1);
            }
            candidate
        };

        self.clock += 1;
        self.apply_session_supersede(session_id, entry_key);
        let evicted = self.evict_lru_if_full(entry_key);

        let effective_shared = is_junction_or_shared
            || self
                .entries
                .get(&entry_key)
                .is_some_and(|e| e.is_junction_or_shared || e.session_id != session_id);

        let displaced = self.entries.insert(
            entry_key,
            JointPrefixEntry {
                prefix_hash: entry_key,
                aligned_tokens: aligned,
                session_id,
                kv_logical_block_id,
                recurrent_state_row_id,
                is_junction_or_shared: effective_shared,
                last_touch: self.clock,
                digest_128: Some(digest),
                tokens: Some(span.to_vec()),
                has_state_checkpoint: Self::is_state_checkpoint_boundary(aligned),
            },
        );
        let bucket = self.digest_index.entry(digest).or_default();
        if !bucket.contains(&entry_key) {
            bucket.push(entry_key);
        }
        evicted.or(displaced)
    }

    /// Finds the longest cached 128-token-aligned prefix matching `tokens`, walking from the
    /// deepest complete block down to block 0 and verifying **exact token equality** on hit
    /// to eliminate both follow-up misses and 64-bit collision aliasing (`P1-16`).
    pub fn lookup_longest_prefix(&mut self, tokens: &[u32]) -> Option<&JointPrefixEntry> {
        self.total_lookups = self.total_lookups.saturating_add(1);
        let rolling = compute_rolling_block_hashes(tokens);
        let mut matched_key: Option<u64> = None;
        for (block_idx, digest) in rolling.iter().enumerate().rev() {
            let match_len = (block_idx + 1) * KV_GRAIN_TOKENS;
            let needle = &tokens[..match_len];
            if let Some(candidates) = self.digest_index.get(digest)
                && let Some(&key) = candidates.iter().find(|&&k| {
                    self.entries.get(&k).is_some_and(|e| {
                        e.aligned_tokens == match_len && e.tokens.as_deref() == Some(needle)
                    })
                })
            {
                matched_key = Some(key);
                break;
            }
        }
        let key = matched_key?;
        self.clock += 1;
        let entry = self.entries.get_mut(&key)?;
        entry.last_touch = self.clock;
        self.total_hits = self.total_hits.saturating_add(1);
        self.total_matched_tokens = self
            .total_matched_tokens
            .saturating_add(entry.aligned_tokens as u64);
        Some(entry)
    }

    pub fn lookup(&mut self, prefix_hash: u64) -> Option<&JointPrefixEntry> {
        self.total_lookups = self.total_lookups.saturating_add(1);
        self.clock += 1;
        if let Some(e) = self.entries.get_mut(&prefix_hash) {
            e.last_touch = self.clock;
            self.total_hits = self.total_hits.saturating_add(1);
            self.total_matched_tokens = self
                .total_matched_tokens
                .saturating_add(e.aligned_tokens as u64);
            return Some(e);
        }
        None
    }

    /// Returns cumulative lookup hit ratio in `[0.0, 1.0]` (`0.0` before any lookup).
    pub fn hit_rate(&self) -> f64 {
        if self.total_lookups == 0 {
            0.0
        } else {
            (self.total_hits as f64) / (self.total_lookups as f64)
        }
    }

    /// Returns a point-in-time telemetry snapshot of radix/prefix KV cache hit stats.
    pub fn prefix_stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            entries: self.entries.len(),
            capacity: self.capacity,
            total_lookups: self.total_lookups,
            total_hits: self.total_hits,
            total_misses: self.total_lookups.saturating_sub(self.total_hits),
            total_matched_tokens: self.total_matched_tokens,
            total_evictions: self.total_evictions,
            total_supersedes: self.total_supersedes,
            hit_rate: self.hit_rate(),
        }
    }

    pub fn tracked_sessions(&self) -> usize {
        self.session_latest_hash.len()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct PendingRequest {
    pub req_id: u64,
    pub prompt_tokens: usize,
    pub uncached_tokens: usize,
    pub arrival_ms: u64,
}

#[derive(Debug, Clone)]
pub struct StepPlan {
    pub step_id: u64,
    pub flight_slot: u32,
    pub decode_seqs: usize,
    pub prefill_reqs: Vec<u64>,
    pub prefill_tokens: usize,
    pub regime: ContextRegime,
    pub draft_k: u32,
}

/// Fair-Aging + Two-Prompt Mixed-Step + Depth-2 Async + Adaptive K(B) Scheduler.
pub struct GaudiScheduler {
    pub world_size: u32,
    pub max_draft_k: u32,
    pub is_dspine: bool,
    pub fair_admit_ms: u64,
    pub max_prefill_tokens_per_step: usize,
    pub step_id: u64,
    waiting: VecDeque<PendingRequest>,
}

impl GaudiScheduler {
    pub fn new(world_size: u32, max_draft_k: u32, is_dspine: bool, fair_admit_ms: u64) -> Self {
        Self {
            world_size,
            max_draft_k,
            is_dspine,
            fair_admit_ms,
            max_prefill_tokens_per_step: 4_096,
            step_id: 0,
            waiting: VecDeque::new(),
        }
    }

    pub fn enqueue(&mut self, req: PendingRequest) {
        if req.uncached_tokens > 0 {
            self.waiting.push_back(req);
        }
    }

    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    /// Adaptive draft width K(B) matching engine/include/banz/contracts.hpp across TP1/TP2/TP4/TP8.
    pub fn select_draft_k(&self, active_decode_seqs: usize) -> u32 {
        if self.max_draft_k == 0 || active_decode_seqs == 0 || !matches!(self.world_size, 1 | 2 | 4 | 8) {
            return 0;
        }
        let cap_rows: usize = match self.world_size {
            8 => 128,
            4 => 64,
            2 => 48,
            _ => 32,
        };
        let high_b: usize = match self.world_size {
            8 => 32,
            4 => 16,
            2 => 12,
            _ => 8,
        };
        if active_decode_seqs > high_b {
            return 0;
        }
        let sweet_b: usize = match self.world_size {
            8 => 16,
            4 => 8,
            2 => 6,
            _ => 4,
        };
        let target_k: u32 = if active_decode_seqs <= 2 {
            if self.is_dspine { 15 } else { 3 }
        } else if active_decode_seqs <= sweet_b {
            if self.is_dspine { 7 } else { 3 }
        } else if self.world_size <= 2 && self.is_dspine {
            3
        } else {
            1
        };
        let max_by_rows = (cap_rows / active_decode_seqs).saturating_sub(1) as u32;
        target_k.min(self.max_draft_k).min(max_by_rows)
    }

    /// Plans the next Depth-2 async step:
    /// - Never resets wait-age on waiting prompts (FAIR_ADMIT_S guarantees long prompts admit first once aged).
    /// - Fills up to 2 prompts per mixed step (lifts 28-lane slot cap to ~56) within token budget.
    pub fn plan_step(&mut self, now_ms: u64, active_decode_seqs: usize, max_active_ctx: usize) -> StepPlan {
        self.step_id += 1;
        let flight_slot = (self.step_id % 2) as u32;

        // Sort waiting queue so aged requests (>= fair_admit_ms) ALWAYS preempt short newcomers.
        let fair_ms = self.fair_admit_ms;
        let mut queue: Vec<PendingRequest> = self.waiting.drain(..).collect();
        queue.sort_by_key(|r| {
            let aged = now_ms.saturating_sub(r.arrival_ms) >= fair_ms;
            (!aged, r.arrival_ms, r.uncached_tokens)
        });

        let mut admitted_ids = Vec::new();
        let mut admitted_toks = 0usize;
        let mut max_ctx = max_active_ctx;
        let mut remaining = VecDeque::new();

        for req in queue {
            if req.uncached_tokens == 0 {
                continue;
            }
            if self.max_prefill_tokens_per_step > 0
                && admitted_ids.len() < 2
                && (admitted_toks == 0
                    || admitted_toks + req.uncached_tokens <= self.max_prefill_tokens_per_step)
            {
                let chunk = req
                    .uncached_tokens
                    .min(self.max_prefill_tokens_per_step.saturating_sub(admitted_toks));
                if chunk == 0 {
                    remaining.push_back(req);
                    continue;
                }
                admitted_ids.push(req.req_id);
                admitted_toks += chunk;
                max_ctx = max_ctx.max(req.prompt_tokens);
                if chunk < req.uncached_tokens {
                    // Keep original arrival_ms untouched so chunked long prompt NEVER loses age!
                    remaining.push_back(PendingRequest {
                        req_id: req.req_id,
                        prompt_tokens: req.prompt_tokens,
                        uncached_tokens: req.uncached_tokens - chunk,
                        arrival_ms: req.arrival_ms,
                    });
                }
            } else {
                remaining.push_back(req);
            }
        }
        self.waiting = remaining;

        let draft_k = if admitted_ids.is_empty() {
            self.select_draft_k(active_decode_seqs)
        } else {
            // Keep mixed-step verify lean when carrying a large prefill chunk
            if admitted_toks > 1_024 { 0 } else { self.select_draft_k(active_decode_seqs).min(3) }
        };

        StepPlan {
            step_id: self.step_id,
            flight_slot,
            decode_seqs: active_decode_seqs,
            prefill_reqs: admitted_ids,
            prefill_tokens: admitted_toks,
            regime: ContextRegime::classify(max_ctx),
            draft_k,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_cache_supersedes_same_session_keeps_other_sessions() {
        let mut cache = JointPrefixCache::new(2);
        cache.insert_snapshot(1, 0xA1, 4096, 10, 100, false);
        cache.insert_snapshot(2, 0xB1, 4096, 20, 200, false);
        // Session 1 advances to turn 2 -> supersedes 0xA1 so session 2 (0xB1) is NOT evicted!
        let evicted = cache.insert_snapshot(1, 0xA2, 5120, 11, 101, false);
        assert_eq!(evicted.unwrap().prefix_hash, 0xA1);
        assert!(cache.lookup(0xB1).is_some());
        assert!(cache.lookup(0xA2).is_some());
        assert_eq!(cache.total_supersedes, 1);
    }

    #[test]
    fn fair_aging_prevents_300k_starvation_and_fills_two_prompts() {
        let mut sched = GaudiScheduler::new(8, 15, true, 5_000);
        // Long 300K prompt arrived at t=0; short prompt arrived at t=6000
        sched.enqueue(PendingRequest { req_id: 99, prompt_tokens: 300_000, uncached_tokens: 8_192, arrival_ms: 0 });
        sched.enqueue(PendingRequest { req_id: 1, prompt_tokens: 1_024, uncached_tokens: 512, arrival_ms: 6_000 });
        sched.enqueue(PendingRequest { req_id: 2, prompt_tokens: 1_024, uncached_tokens: 512, arrival_ms: 6_100 });

        let p1 = sched.plan_step(6_200, 16, 130_000);
        assert_eq!(p1.prefill_reqs, vec![99]); // Aged 300K admitted first!
        assert_eq!(p1.regime, ContextRegime::Long);

        // Next step fills 2 short prompts together once 300K finishes
        let p2 = sched.plan_step(6_300, 16, 130_000);
        assert_eq!(p2.prefill_reqs, vec![99]); // Remaining chunk keeps original arrival_ms=0!
        let p3 = sched.plan_step(6_400, 16, 16_000);
        assert_eq!(p3.prefill_reqs, vec![1, 2]); // Two-prompt mixed-step filling!
        assert_eq!(p3.regime, ContextRegime::Medium);
    }

    #[test]
    fn adaptive_k_scales_tp1_tp2_tp4_tp8() {
        let tp1 = GaudiScheduler::new(1, 15, true, 5_000);
        assert_eq!(tp1.select_draft_k(1), 15);
        assert_eq!(tp1.select_draft_k(4), 7);  // 4 * 8 = 32 rows (zero collectives)
        assert_eq!(tp1.select_draft_k(8), 3);  // 8 * 4 = 32 rows
        assert_eq!(tp1.select_draft_k(12), 0);

        let tp2 = GaudiScheduler::new(2, 15, true, 5_000);
        assert_eq!(tp2.select_draft_k(1), 15);
        assert_eq!(tp2.select_draft_k(6), 7);  // 6 * 8 = 48 rows
        assert_eq!(tp2.select_draft_k(12), 3); // 12 * 4 = 48 rows
        assert_eq!(tp2.select_draft_k(16), 0);

        let tp4 = GaudiScheduler::new(4, 15, true, 5_000);
        assert_eq!(tp4.select_draft_k(1), 15);
        assert_eq!(tp4.select_draft_k(8), 7);  // 8 * 8 = 64 rows
        assert_eq!(tp4.select_draft_k(16), 1);

        let tp8 = GaudiScheduler::new(8, 15, true, 5_000);
        assert_eq!(tp8.select_draft_k(1), 15);
        assert_eq!(tp8.select_draft_k(16), 7); // 16 * 8 = 128 rows
        assert_eq!(tp8.select_draft_k(32), 1);
        assert_eq!(tp8.select_draft_k(48), 0);
    }

    #[test]
    fn joint_cache_protects_shared_entries_returns_displaced_and_prunes_evicted_sessions() {
        let mut cache = JointPrefixCache::new(2);
        assert!(cache.insert_snapshot(1, 0xAAAA, 256, 10, 100, false).is_none());
        // Session 2 inserts the same prefix hash -> returns displaced entry AND promotes to shared!
        let displaced = cache
            .insert_snapshot(2, 0xAAAA, 256, 20, 200, false)
            .expect("displaced entry returned");
        assert_eq!(displaced.kv_logical_block_id, 10);
        assert!(cache.lookup(0xAAAA).unwrap().is_junction_or_shared);

        // Session 1 moves to a new hash -> MUST NOT demote shared 0xAAAA!
        cache.insert_snapshot(1, 0xBBBB, 512, 11, 101, false);
        assert_eq!(cache.total_supersedes, 0);
        assert!(cache.lookup(0xAAAA).unwrap().last_touch > 0);

        // Evict across many distinct sessions -> session_latest_hash stays bounded (no unbounded leak!)
        for s in 10..50u64 {
            cache.insert_snapshot(s, 0x1000 + s, 256, s, s, false);
        }
        assert!(cache.tracked_sessions() <= 2);
    }

    #[test]
    fn scheduler_guards_zero_uncached_and_zero_prefill_budget() {
        let mut sched = GaudiScheduler::new(4, 7, true, 5_000);
        sched.enqueue(PendingRequest {
            req_id: 1,
            prompt_tokens: 128,
            uncached_tokens: 0,
            arrival_ms: 0,
        });
        assert_eq!(sched.waiting_len(), 0);

        sched.max_prefill_tokens_per_step = 0;
        sched.enqueue(PendingRequest {
            req_id: 2,
            prompt_tokens: 256,
            uncached_tokens: 128,
            arrival_ms: 0,
        });
        let plan = sched.plan_step(100, 1, 256);
        assert!(plan.prefill_reqs.is_empty());
        assert_eq!(plan.prefill_tokens, 0);
        assert_eq!(sched.waiting_len(), 1);
    }

    #[test]
    fn joint_cache_enforces_128_token_grain_and_hits_27_of_27_multisession_followups() {
        assert_eq!(PREFIX_BLOCK_GRAIN_TOKENS, 128);
        assert_eq!(JointPrefixCache::align_prefix_tokens(0), 0);
        assert_eq!(JointPrefixCache::align_prefix_tokens(64), 0);
        assert_eq!(JointPrefixCache::align_prefix_tokens(127), 0);
        assert_eq!(JointPrefixCache::align_prefix_tokens(128), 128);
        assert_eq!(JointPrefixCache::align_prefix_tokens(129), 128);
        assert_eq!(JointPrefixCache::align_prefix_tokens(255), 128);
        assert_eq!(JointPrefixCache::align_prefix_tokens(256), 256);
        assert_eq!(JointPrefixCache::align_prefix_tokens(15_433), 15_360);

        // Modeled on K_WRIGHT_CACHE_AUTOPSY_1204 (W9): 9 active sessions + 1 shared system prefix
        // junction = 10-entry exact active working set across 27 multi-session follow-up turns
        // (3 follow-ups per session). With zero per-entry STATE pins + one-row-per-session
        // supersede, ALL 27/27 follow-ups MUST hit without LRU eviction thrash!
        const NUM_SESSIONS: usize = 9;
        const SHARED_JUNCTIONS: usize = 1;
        const ACTIVE_WORKING_SET: usize = NUM_SESSIONS + SHARED_JUNCTIONS;
        const SHARED_HASH: u64 = 0x5157_0000_0000_0001;

        let mut cache = JointPrefixCache::new(ACTIVE_WORKING_SET);
        assert_eq!(cache.block_grain_tokens(), 128);
        assert_eq!(cache.capacity(), ACTIVE_WORKING_SET);

        // Sub-128-token prompts must be rejected without consuming slots or mutating state.
        for sub in [0usize, 1, 64, 127] {
            assert!(cache.insert_snapshot(1, 0xBAD0 + sub as u64, sub, 1, 1, false).is_none());
        }
        assert!(cache.is_empty());

        // Seed shared system prompt junction (non-128-multiple length floors to 4096).
        assert!(cache.insert_snapshot(0, SHARED_HASH, 4_096 + 73, 1, 1, true).is_none());
        assert_eq!(cache.lookup(SHARED_HASH).unwrap().aligned_tokens, 4_096);

        // Turn 0 (cold): establish 1 private KV+STATE snapshot per session for all 9 sessions.
        let mut session_hash = [0u64; NUM_SESSIONS];
        let mut session_tokens = [0usize; NUM_SESSIONS];
        let mut next_block_id = 10u64;
        for s in 0..NUM_SESSIONS {
            let sid = (s + 1) as u64;
            let raw_toks = 8_192 + s * 512 + (s * 19 + 7) % 127;
            let h = sid << 32;
            assert!(
                cache
                    .insert_snapshot(sid, h, raw_toks, next_block_id, next_block_id, false)
                    .is_none()
            );
            next_block_id += 1;
            session_hash[s] = h;
            session_tokens[s] = raw_toks;
        }
        assert_eq!(cache.len(), ACTIVE_WORKING_SET);

        // Skewed + interleaved 27-turn follow-up schedule (hot sessions advance back-to-back while
        // cold session 8 waits across many turns; stresses LRU far harder than pure round-robin).
        let schedule: [usize; 27] = [
            0, 1, 0, 2, 3, 1, 0, 4, 5, 2, 6, 3, 7, 1, 4, 2, 8, 5, 6, 3, 7, 4, 8, 5, 6, 7, 8,
        ];
        let mut turn_counter = [0u64; NUM_SESSIONS];
        let mut followup_hits = 0usize;

        for (step_idx, &s) in schedule.iter().enumerate() {
            let sid = (s + 1) as u64;
            let prev_h = session_hash[s];
            let expected_aligned = JointPrefixCache::align_prefix_tokens(session_tokens[s]);

            // 1) Follow-up turn looks up the session's previous snapshot -> MUST HIT!
            let hit = cache
                .lookup(prev_h)
                .unwrap_or_else(|| panic!("turn {step_idx} session {sid} missed prefix cache"));
            assert_eq!(hit.aligned_tokens, expected_aligned);
            assert_eq!(hit.aligned_tokens % PREFIX_BLOCK_GRAIN_TOKENS, 0);
            assert!(hit.aligned_tokens >= PREFIX_BLOCK_GRAIN_TOKENS);
            followup_hits += 1;

            // 2) Insert new turn snapshot (odd non-128-multiple length); supersedes ONLY `prev_h`.
            turn_counter[s] += 1;
            let new_h = (sid << 32) | turn_counter[s];
            let new_raw_toks = session_tokens[s] + 1_024 + (step_idx * 31 + 13) % 127;
            let evicted = cache
                .insert_snapshot(sid, new_h, new_raw_toks, next_block_id, next_block_id, false)
                .expect("exact working-set pool reclaims superseded previous turn");
            assert_eq!(
                evicted.prefix_hash, prev_h,
                "must evict ONLY session {sid}'s superseded row, never another live session or shared junction"
            );
            next_block_id += 1;
            session_hash[s] = new_h;
            session_tokens[s] = new_raw_toks;
        }

        // Exact 27/27 prefix hits, 1-for-1 supersede replacement, zero thrash!
        assert_eq!(followup_hits, 27);
        assert_eq!(cache.total_supersedes, 27);
        assert_eq!(cache.total_evictions, 27);
        assert_eq!(cache.len(), ACTIVE_WORKING_SET);
        // Shared system prompt survived all 27 turns without even being re-touched!
        assert_eq!(cache.lookup(SHARED_HASH).unwrap().aligned_tokens, 4_096);
        // Every single session's latest snapshot is still warm and 128-token aligned.
        for s in 0..NUM_SESSIONS {
            let entry = cache.lookup(session_hash[s]).expect("session latest warm");
            assert_eq!(entry.aligned_tokens % PREFIX_BLOCK_GRAIN_TOKENS, 0);
            assert_eq!(
                entry.aligned_tokens,
                JointPrefixCache::align_prefix_tokens(session_tokens[s])
            );
        }
    }

    #[test]
    fn split_kv_and_state_grains_and_rolling_longest_prefix_verify_exact_tokens() {
        assert_eq!(KV_GRAIN_TOKENS, 128);
        assert_eq!(PREFIX_BLOCK_GRAIN_TOKENS, KV_GRAIN_TOKENS);
        assert_eq!(STATE_CHECKPOINT_GRAIN_TOKENS, 4_096);
        assert_eq!(align_state_checkpoint_tokens(0), 0);
        assert_eq!(align_state_checkpoint_tokens(128), 0);
        assert_eq!(align_state_checkpoint_tokens(4_095), 0);
        assert_eq!(align_state_checkpoint_tokens(4_096), 4_096);
        assert_eq!(align_state_checkpoint_tokens(8_191), 4_096);
        assert_eq!(align_state_checkpoint_tokens(12_288), 12_288);
        assert!(!JointPrefixCache::is_state_checkpoint_boundary(128));
        assert!(JointPrefixCache::is_state_checkpoint_boundary(4_096));

        let mut cache = JointPrefixCache::new(8);
        assert_eq!(cache.state_checkpoint_grain_tokens(), 4_096);

        // Turn 1: 300 tokens -> aligns to 256 KV tokens (NOT a 4096 STATE checkpoint boundary).
        let turn1: Vec<u32> = (1..=300u32).collect();
        assert!(cache.insert_prefix_tokens(42, &turn1, 10, 100, false).is_none());

        // Turn 2 extends turn 1 to 450 tokens -> MUST hit longest prefix (256 tokens)!
        let mut turn2 = turn1.clone();
        turn2.extend(301..=450u32);
        let hit = cache
            .lookup_longest_prefix(&turn2)
            .expect("follow-up turn hits 256-tok prefix");
        assert_eq!(hit.aligned_tokens, 256);
        assert!(!hit.has_state_checkpoint);

        // Stable session key derived from first 2 blocks matches between turn 1 and turn 2!
        assert_eq!(hash_session_prefix(&turn1), hash_session_prefix(&turn2));

        // Flipping a single token in block 0 causes a clean miss (zero aliasing).
        let mut altered = turn2.clone();
        altered[17] ^= 1;
        assert!(cache.lookup_longest_prefix(&altered).is_none());

        // Inserting a 4096-token shared system prompt flags `has_state_checkpoint = true`.
        let sys4k: Vec<u32> = (10_000..14_200u32).collect();
        cache.insert_prefix_tokens(1, &sys4k, 20, 200, true);
        let hit_4k = cache.lookup_longest_prefix(&sys4k).expect("4K hit");
        assert_eq!(hit_4k.aligned_tokens, 4_096);
        assert!(hit_4k.has_state_checkpoint);

        // Simulate forced digest collision: mutate stored tokens of an entry under the same digest
        // and confirm exact token verification rejects the mismatched probe!
        let probe: Vec<u32> = (500..628u32).collect();
        cache.insert_prefix_tokens(99, &probe, 30, 300, false);
        let probe_digest = compute_rolling_block_hashes(&probe)[0];
        let key = cache.digest_index[&probe_digest][0];
        cache.entries.get_mut(&key).unwrap().tokens.as_mut().unwrap()[0] = 999_999;
        assert!(
            cache.lookup_longest_prefix(&probe).is_none(),
            "exact token check must reject hash-colliding entry"
        );

        let st = cache.prefix_stats();
        assert_eq!(st.total_lookups, 4);
        assert_eq!(st.total_hits, 2);
        assert_eq!(st.total_misses, 2);
        assert_eq!(st.total_matched_tokens, 256 + 4_096);
        assert!((st.hit_rate - 0.5).abs() < 1e-12);
    }
}
