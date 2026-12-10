// SPDX-License-Identifier: Apache-2.0
//! Zero-weight Day-1 suffix/n-gram speculative drafter (`prompt_lookup.rs`).
//!
//! Provides:
//! - [`PromptLookupDrafter`]: bounded `O(1)` rolling n-gram suffix lookup over BOTH the active
//!   sequence (`prompt + accepted output`, up to `524_288` tokens matching the 512K context cap)
//!   and an optional cross-turn session / tool-call ring buffer. Deterministic tie-breaking selects
//!   the **longest** matching suffix `n` (`max_ngram` down to `min_ngram`), preferring the active
//!   sequence on equal `n`, and strictly preferring the **most recent** match within each buffer.
//! - [`TopKExpertSelfDraftPolicy`]: clean-room Day-1 lossless MoE expert self-drafting policy
//!   recommending top-2 / top-4 active expert drafting when no external `DFlash2`, `DSpine`, or
//!   native MTP checkpoint is armed.
//!
//! Pure `std`, zero external crate dependencies, zero-allocation hot path via [`PromptLookupDrafter::draft_into`].

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

/// Minimum allowed n-gram lookup length.
pub const MIN_ALLOWED_NGRAM: usize = 2;
/// Maximum allowed n-gram lookup length.
pub const MAX_ALLOWED_NGRAM: usize = 8;
/// Minimum allowed speculative draft length `K`.
pub const MIN_DRAFT_K: usize = 1;
/// Maximum allowed speculative draft length `K`.
pub const MAX_DRAFT_K: usize = 16;
/// Hard upper bound for explicit opt-in ring capacity (512K tokens matching Banz F1's cap).
pub const MAX_SUPPORTED_INDEXED_TOKENS: usize = 524_288;
/// Default per-sequence ring capacity (64K tokens -> ~16 MiB/slot instead of ~130 MiB/slot at 512K;
/// callers may opt up to [`MAX_SUPPORTED_INDEXED_TOKENS`] and MUST index long prompts in chunks off
/// the scheduler hot path per Opus B1 P1-1/P1-2).
pub const DEFAULT_MAX_INDEXED_TOKENS: usize = 65_536;
/// Default cross-turn session / tool-call ring buffer capacity.
pub const DEFAULT_SESSION_RING_CAPACITY: usize = 16_384;

const EMPTY_POS: u64 = u64::MAX;

/// Deterministic SplitMix64 mixing step (bijective on `u64`).
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic 64-bit hash of a short token slice (`len <= 8`), seeded by width `n`.
#[inline]
fn hash_ngram_slice(tokens: &[u32]) -> u64 {
    let mut h = splitmix64((tokens.len() as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    for &tok in tokens {
        h = splitmix64(h ^ (tok as u64));
    }
    h
}

/// Deterministic pass-through `Hasher` for pre-mixed `u64` n-gram fingerprints.
#[derive(Default)]
struct PreHashedU64Hasher {
    state: u64,
}

impl Hasher for PreHashedU64Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut acc = self.state;
        for &b in bytes {
            acc = splitmix64(acc ^ (b as u64));
        }
        self.state = acc;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.state = i;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct PreHashedBuildHasher;

impl BuildHasher for PreHashedBuildHasher {
    type Hasher = PreHashedU64Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        PreHashedU64Hasher { state: 0 }
    }
}

/// Two-slot recency record (`newest`, `prev`) storing monotonic start positions.
/// Keeping 2 slots preserves `O(1)` lookup while guarding against rare 64-bit hash collisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RecencyPair {
    newest: u64,
    prev: u64,
}

impl RecencyPair {
    #[inline]
    const fn single(pos: u64) -> Self {
        Self {
            newest: pos,
            prev: EMPTY_POS,
        }
    }

    #[inline]
    fn push(&mut self, pos: u64) {
        if self.newest != pos {
            self.prev = self.newest;
            self.newest = pos;
        }
    }

    /// Removes `pos` if present; returns `true` when both slots are now empty.
    #[inline]
    fn remove(&mut self, pos: u64) -> bool {
        if self.newest == pos {
            self.newest = self.prev;
            self.prev = EMPTY_POS;
        } else if self.prev == pos {
            self.prev = EMPTY_POS;
        }
        self.newest == EMPTY_POS
    }
}

/// Bounded ring buffer + exact-eviction `O(1)` n-gram index.
///
/// Invariant: an n-gram starting at monotonic position `s` is inserted ONLY once token `s + n`
/// arrives, guaranteeing every indexed entry has **at least one** continuation token (so querying
/// the active sequence's own tip never self-matches a zero-continuation suffix!).
#[derive(Debug, Clone)]
struct RingTokenIndex {
    capacity: usize,
    min_ngram: usize,
    max_ngram: usize,
    tokens: Vec<u32>,
    total_pushed: u64,
    /// `tables[n - min_ngram]` maps pre-mixed n-gram hash -> `RecencyPair` of monotonic start positions.
    tables: Vec<HashMap<u64, RecencyPair, PreHashedBuildHasher>>,
}

impl RingTokenIndex {
    fn new(capacity: usize, min_ngram: usize, max_ngram: usize) -> Self {
        let width_count = if capacity > min_ngram {
            max_ngram.saturating_sub(min_ngram) + 1
        } else {
            0
        };
        let mut tables = Vec::with_capacity(width_count);
        for _ in 0..width_count {
            tables.push(HashMap::with_hasher(PreHashedBuildHasher));
        }
        Self {
            capacity,
            min_ngram,
            max_ngram,
            tokens: Vec::new(),
            total_pushed: 0,
            tables,
        }
    }

    #[inline]
    fn live_start(&self) -> u64 {
        self.total_pushed.saturating_sub(self.capacity as u64)
    }

    #[inline]
    fn live_len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    fn get_token(&self, pos: u64) -> u32 {
        debug_assert!(pos >= self.live_start() && pos < self.total_pushed);
        let idx = (pos % (self.capacity as u64)) as usize;
        self.tokens[idx]
    }

    #[inline]
    fn hash_at(&self, start_pos: u64, n: usize) -> u64 {
        let mut buf = [0u32; MAX_ALLOWED_NGRAM];
        for (i, slot) in buf.iter_mut().take(n).enumerate() {
            *slot = self.get_token(start_pos + (i as u64));
        }
        hash_ngram_slice(&buf[..n])
    }

    #[inline]
    fn matches_at(&self, start_pos: u64, needle: &[u32]) -> bool {
        let n = needle.len();
        if start_pos < self.live_start() || start_pos + (n as u64) >= self.total_pushed {
            return false;
        }
        for (i, &want) in needle.iter().enumerate() {
            if self.get_token(start_pos + (i as u64)) != want {
                return false;
            }
        }
        true
    }

    fn clear(&mut self) {
        self.tokens.clear();
        self.total_pushed = 0;
        for tbl in &mut self.tables {
            tbl.clear();
        }
    }

    fn total_indexed_entries(&self) -> usize {
        self.tables.iter().map(HashMap::len).sum()
    }

    fn max_table_len(&self) -> usize {
        self.tables.iter().map(HashMap::len).max().unwrap_or(0)
    }

    /// Appends one token in `O(max_ngram - min_ngram + 1)` amortized time, evicting any n-gram
    /// whose first token is overwritten when the ring wraps.
    fn push(&mut self, token: u32) {
        if self.capacity == 0 {
            return;
        }
        let cap_u64 = self.capacity as u64;
        if self.total_pushed >= cap_u64 {
            // Evict indexed n-grams starting at `evict_pos` BEFORE overwriting `tokens[evict_slot]`.
            let evict_pos = self.total_pushed - cap_u64;
            for (ti, tbl) in self.tables.iter_mut().enumerate() {
                let n = self.min_ngram + ti;
                if n >= self.capacity {
                    break;
                }
                let h = {
                    let mut buf = [0u32; MAX_ALLOWED_NGRAM];
                    for (i, slot) in buf.iter_mut().take(n).enumerate() {
                        let idx = ((evict_pos + (i as u64)) % cap_u64) as usize;
                        *slot = self.tokens[idx];
                    }
                    hash_ngram_slice(&buf[..n])
                };
                if let Some(pair) = tbl.get_mut(&h)
                    && pair.remove(evict_pos)
                {
                    tbl.remove(&h);
                }
            }
            let slot = (self.total_pushed % cap_u64) as usize;
            self.tokens[slot] = token;
        } else {
            self.tokens.push(token);
        }

        let cur_pos = self.total_pushed;
        self.total_pushed = cur_pos + 1;

        // Now token `cur_pos` serves as the continuation for every n-gram ending at `cur_pos - 1`.
        let live_start = self.live_start();
        let live_avail = self.total_pushed - live_start;
        for ti in 0..self.tables.len() {
            let n = self.min_ngram + ti;
            if n >= self.capacity || (n as u64) >= live_avail {
                break;
            }
            let start_pos = cur_pos - (n as u64);
            let h = self.hash_at(start_pos, n);
            let tbl = &mut self.tables[ti];
            tbl.entry(h)
                .and_modify(|pair| pair.push(start_pos))
                .or_insert_with(|| RecencyPair::single(start_pos));
        }
    }

    fn push_slice(&mut self, tokens: &[u32]) {
        if self.capacity == 0 || tokens.is_empty() {
            return;
        }
        // If `tokens` alone exceeds capacity, only the final `capacity` tokens remain live;
        // skipping overwritten leading tokens saves linear work on giant prompts while
        // preserving identical ring contents and monotonic positions.
        if tokens.len() > self.capacity {
            let skip = tokens.len() - self.capacity;
            self.clear();
            self.total_pushed = skip as u64;
            let keep = &tokens[skip..];
            self.tokens.resize(self.capacity, 0);
            let cap_u64 = self.capacity as u64;
            for (i, &tok) in keep.iter().enumerate() {
                let p = (skip + i) as u64;
                self.tokens[(p % cap_u64) as usize] = tok;
                self.total_pushed = p + 1;
                let live_avail = (i + 1) as u64;
                for ti in 0..self.tables.len() {
                    let n = self.min_ngram + ti;
                    if n >= self.capacity || (n as u64) >= live_avail {
                        break;
                    }
                    let start_pos = p - (n as u64);
                    let h = self.hash_at(start_pos, n);
                    let tbl = &mut self.tables[ti];
                    tbl.entry(h)
                        .and_modify(|pair| pair.push(start_pos))
                        .or_insert_with(|| RecencyPair::single(start_pos));
                }
            }
            return;
        }
        let target_len = (self.tokens.len() + tokens.len()).min(self.capacity);
        if self.tokens.capacity() < target_len {
            self.tokens.reserve(target_len - self.tokens.len());
        }
        for &tok in tokens {
            self.push(tok);
        }
    }

    /// Looks up the **most recent** match for an exact suffix `needle` of length `n`.
    #[inline]
    fn find_most_recent(&self, needle: &[u32]) -> Option<u64> {
        let n = needle.len();
        if n < self.min_ngram || n > self.max_ngram || self.tables.is_empty() {
            return None;
        }
        let ti = n - self.min_ngram;
        let pair = self.tables[ti].get(&hash_ngram_slice(needle))?;
        // `newest` is strictly > `prev`, so checking `newest` first deterministically picks most recent.
        if pair.newest != EMPTY_POS && self.matches_at(pair.newest, needle) {
            return Some(pair.newest);
        }
        if pair.prev != EMPTY_POS && self.matches_at(pair.prev, needle) {
            return Some(pair.prev);
        }
        None
    }

    /// Copies up to `max_k` continuation tokens immediately after `start_pos + n` into `out`.
    #[inline]
    fn copy_continuation(&self, start_pos: u64, n: usize, max_k: usize, out: &mut Vec<u32>) -> usize {
        let cont_start = start_pos + (n as u64);
        let avail = self.total_pushed.saturating_sub(cont_start) as usize;
        let take = avail.min(max_k);
        out.clear();
        for i in 0..take {
            out.push(self.get_token(cont_start + (i as u64)));
        }
        take
    }

    /// Copies up to `max_n` most recent tokens into `dst` (returns slice length).
    #[inline]
    fn copy_tail(&self, dst: &mut [u32; MAX_ALLOWED_NGRAM], max_n: usize) -> usize {
        let take = self.live_len().min(max_n).min(MAX_ALLOWED_NGRAM);
        let base = self.total_pushed - (take as u64);
        for (i, slot) in dst.iter_mut().take(take).enumerate() {
            *slot = self.get_token(base + (i as u64));
        }
        take
    }
}

/// Configuration for [`PromptLookupDrafter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptLookupConfig {
    /// Shortest suffix length considered (clamped to `2..=8`).
    pub min_ngram: usize,
    /// Longest suffix length considered (clamped to `min_ngram..=8`).
    pub max_ngram: usize,
    /// Default maximum number of speculative continuation tokens proposed (`1..=16`).
    pub max_draft_k: usize,
    /// Maximum live tokens indexed per active sequence (default `524_288`, 512K cap).
    pub max_indexed_tokens: usize,
    /// Cross-turn session / tool-call ring buffer capacity (`0` disables session matching).
    pub session_ring_capacity: usize,
}

impl Default for PromptLookupConfig {
    fn default() -> Self {
        Self {
            min_ngram: 2,
            max_ngram: 6,
            max_draft_k: 8,
            max_indexed_tokens: DEFAULT_MAX_INDEXED_TOKENS,
            session_ring_capacity: DEFAULT_SESSION_RING_CAPACITY,
        }
    }
}

impl PromptLookupConfig {
    /// Returns a normalized copy with all bounds clamped into safe ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let min_ngram = self.min_ngram.clamp(MIN_ALLOWED_NGRAM, MAX_ALLOWED_NGRAM);
        let max_ngram = self.max_ngram.clamp(min_ngram, MAX_ALLOWED_NGRAM);
        let max_draft_k = self.max_draft_k.clamp(MIN_DRAFT_K, MAX_DRAFT_K);
        let max_indexed_tokens = self.max_indexed_tokens.min(MAX_SUPPORTED_INDEXED_TOKENS);
        let session_ring_capacity = self.session_ring_capacity.min(MAX_SUPPORTED_INDEXED_TOKENS);
        Self {
            min_ngram,
            max_ngram,
            max_draft_k,
            max_indexed_tokens,
            session_ring_capacity,
        }
    }
}

/// Buffer from which a speculative suffix draft originated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchSource {
    /// Matched inside the current sequence's `prompt + accepted output`.
    Sequence,
    /// Matched inside the cross-turn session / tool-call ring buffer.
    SessionRing,
}

/// Owned speculative draft result returned by [`PromptLookupDrafter::draft`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftMatch {
    /// Speculative continuation token IDs (`1 <= tokens.len() <= max_draft_k`).
    pub tokens: Vec<u32>,
    /// Length `n` of the suffix n-gram that matched.
    pub matched_ngram: usize,
    /// Whether the match came from the active sequence or session ring buffer.
    pub source: MatchSource,
    /// Monotonic token position in the source buffer where the matched n-gram started.
    pub match_pos: u64,
}

/// Metadata returned by the zero-allocation [`PromptLookupDrafter::draft_into`] method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftHitMeta {
    pub drafted_len: usize,
    pub matched_ngram: usize,
    pub source: MatchSource,
    pub match_pos: u64,
}

/// Live hit-rate and acceptance telemetry for [`PromptLookupDrafter`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PromptLookupStats {
    pub lookups: u64,
    pub hits: u64,
    pub sequence_hits: u64,
    pub session_hits: u64,
    pub tokens_drafted: u64,
    pub tokens_accepted: u64,
}

impl PromptLookupStats {
    /// Fraction of lookups that produced at least 1 draft token (`0.0` when no lookups yet).
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.lookups == 0 {
            0.0
        } else {
            (self.hits as f64) / (self.lookups as f64)
        }
    }

    /// Fraction of drafted tokens accepted by the target verifier (`0.0` when none drafted yet).
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        if self.tokens_drafted == 0 {
            0.0
        } else {
            (self.tokens_accepted as f64) / (self.tokens_drafted as f64)
        }
    }
}

/// Bounded `O(1)` zero-weight suffix/n-gram speculative drafter.
#[derive(Debug, Clone)]
pub struct PromptLookupDrafter {
    config: PromptLookupConfig,
    sequence: RingTokenIndex,
    session: Option<RingTokenIndex>,
    stats: PromptLookupStats,
}

impl PromptLookupDrafter {
    /// Constructs a new drafter with sanitized [`PromptLookupConfig`].
    #[must_use]
    pub fn new(config: PromptLookupConfig) -> Self {
        let cfg = config.sanitized();
        let sequence = RingTokenIndex::new(cfg.max_indexed_tokens, cfg.min_ngram, cfg.max_ngram);
        let session = (cfg.session_ring_capacity > 0).then(|| {
            RingTokenIndex::new(cfg.session_ring_capacity, cfg.min_ngram, cfg.max_ngram)
        });
        Self {
            config: cfg,
            sequence,
            session,
            stats: PromptLookupStats::default(),
        }
    }

    /// Returns the active sanitized configuration.
    #[must_use]
    pub const fn config(&self) -> PromptLookupConfig {
        self.config
    }

    /// Returns cumulative lookup / verification statistics.
    #[must_use]
    pub const fn stats(&self) -> PromptLookupStats {
        self.stats
    }

    /// Number of live tokens currently retained in the per-sequence ring buffer.
    #[must_use]
    pub fn sequence_len(&self) -> usize {
        self.sequence.live_len()
    }

    /// Number of live tokens currently retained in the cross-turn session ring buffer.
    #[must_use]
    pub fn session_len(&self) -> usize {
        self.session.as_ref().map_or(0, RingTokenIndex::live_len)
    }

    /// Total hash-map keys across all n-gram widths in the per-sequence index.
    #[must_use]
    pub fn sequence_indexed_entries(&self) -> usize {
        self.sequence.total_indexed_entries()
    }

    /// Maximum single-width hash-map length in the per-sequence index (guaranteed `<= capacity`).
    #[must_use]
    pub fn sequence_max_width_entries(&self) -> usize {
        self.sequence.max_table_len()
    }

    /// Maximum single-width hash-map length in the session ring index (guaranteed `<= session_cap`).
    #[must_use]
    pub fn session_max_width_entries(&self) -> usize {
        self.session.as_ref().map_or(0, RingTokenIndex::max_table_len)
    }

    /// Resets the per-sequence index for a new request while preserving the cross-turn session ring.
    pub fn reset_sequence(&mut self) {
        self.sequence.clear();
    }

    /// Clears the cross-turn session / tool-call ring buffer.
    pub fn clear_session(&mut self) {
        if let Some(sess) = &mut self.session {
            sess.clear();
        }
    }

    /// Ingests initial prompt tokens into the active sequence (resets prior sequence state).
    pub fn ingest_prompt(&mut self, prompt_tokens: &[u32]) {
        self.sequence.clear();
        self.sequence.push_slice(prompt_tokens);
    }

    /// Appends a single accepted token to the active sequence.
    #[inline]
    pub fn push_token(&mut self, token: u32) {
        self.sequence.push(token);
    }

    /// Appends newly accepted token(s) to the active sequence.
    #[inline]
    pub fn push_tokens(&mut self, tokens: &[u32]) {
        self.sequence.push_slice(tokens);
    }

    /// Appends tokens (e.g. tool-call JSON payloads, prior assistant turns, edited file chunks)
    /// into the cross-turn session ring buffer.
    pub fn ingest_session_tokens(&mut self, tokens: &[u32]) {
        if let Some(sess) = &mut self.session {
            sess.push_slice(tokens);
        }
    }

    /// Convenience helper mirroring completed turn tokens into the session ring buffer.
    pub fn commit_turn_to_session(&mut self, turn_tokens: &[u32]) {
        self.ingest_session_tokens(turn_tokens);
    }

    /// Zero-allocation speculative lookup matching the tail of `context_tail` against the active
    /// sequence and (if configured) session ring buffer.
    ///
    /// Deterministic tie-break order:
    /// 1. Longest matched `n` (`max_ngram` down to `min_ngram`).
    /// 2. On equal `n`, [`MatchSource::Sequence`] before [`MatchSource::SessionRing`].
    /// 3. Within a buffer, strictly most recent monotonic start position (`newest`).
    pub fn draft_into(
        &mut self,
        context_tail: &[u32],
        max_k: usize,
        out: &mut Vec<u32>,
    ) -> Option<DraftHitMeta> {
        out.clear();
        self.stats.lookups += 1;
        let k_limit = max_k.min(self.config.max_draft_k);
        if k_limit == 0 || context_tail.len() < self.config.min_ngram {
            return None;
        }

        let hi_n = self.config.max_ngram.min(context_tail.len());
        let len = context_tail.len();
        for n in (self.config.min_ngram..=hi_n).rev() {
            let needle = &context_tail[len - n..];
            if let Some(pos) = self.sequence.find_most_recent(needle) {
                let got = self.sequence.copy_continuation(pos, n, k_limit, out);
                if got > 0 {
                    self.stats.hits += 1;
                    self.stats.sequence_hits += 1;
                    return Some(DraftHitMeta {
                        drafted_len: got,
                        matched_ngram: n,
                        source: MatchSource::Sequence,
                        match_pos: pos,
                    });
                }
            }
            if let Some(sess) = &self.session
                && let Some(pos) = sess.find_most_recent(needle)
            {
                let got = sess.copy_continuation(pos, n, k_limit, out);
                if got > 0 {
                    self.stats.hits += 1;
                    self.stats.session_hits += 1;
                    return Some(DraftHitMeta {
                        drafted_len: got,
                        matched_ngram: n,
                        source: MatchSource::SessionRing,
                        match_pos: pos,
                    });
                }
            }
        }
        None
    }

    /// Zero-allocation lookup using the current active sequence's own tail tokens.
    pub fn draft_current_into(&mut self, max_k: usize, out: &mut Vec<u32>) -> Option<DraftHitMeta> {
        let mut tail = [0u32; MAX_ALLOWED_NGRAM];
        let tail_len = self.sequence.copy_tail(&mut tail, self.config.max_ngram);
        self.draft_into(&tail[..tail_len], max_k, out)
    }

    /// Read-only lookup without mutating telemetry counters (useful for lock-free previews).
    #[must_use]
    pub fn peek_draft(&self, context_tail: &[u32], max_k: Option<usize>) -> Option<DraftMatch> {
        let k_limit = max_k.unwrap_or(self.config.max_draft_k).min(self.config.max_draft_k);
        if k_limit == 0 || context_tail.len() < self.config.min_ngram {
            return None;
        }
        let hi_n = self.config.max_ngram.min(context_tail.len());
        let len = context_tail.len();
        let mut buf = Vec::with_capacity(k_limit);
        for n in (self.config.min_ngram..=hi_n).rev() {
            let needle = &context_tail[len - n..];
            if let Some(pos) = self.sequence.find_most_recent(needle) {
                let got = self.sequence.copy_continuation(pos, n, k_limit, &mut buf);
                if got > 0 {
                    return Some(DraftMatch {
                        tokens: buf,
                        matched_ngram: n,
                        source: MatchSource::Sequence,
                        match_pos: pos,
                    });
                }
            }
            if let Some(sess) = &self.session
                && let Some(pos) = sess.find_most_recent(needle)
            {
                let got = sess.copy_continuation(pos, n, k_limit, &mut buf);
                if got > 0 {
                    return Some(DraftMatch {
                        tokens: buf,
                        matched_ngram: n,
                        source: MatchSource::SessionRing,
                        match_pos: pos,
                    });
                }
            }
        }
        None
    }

    /// Drafts continuation tokens using the active sequence's current suffix and updates telemetry.
    pub fn draft(&mut self, max_k: Option<usize>) -> Option<DraftMatch> {
        let k_limit = max_k.unwrap_or(self.config.max_draft_k).min(self.config.max_draft_k);
        let mut tokens = Vec::with_capacity(k_limit);
        let meta = self.draft_current_into(k_limit, &mut tokens)?;
        Some(DraftMatch {
            tokens,
            matched_ngram: meta.matched_ngram,
            source: meta.source,
            match_pos: meta.match_pos,
        })
    }

    /// Drafts continuation tokens for an explicit caller-supplied context suffix.
    pub fn draft_for_context(
        &mut self,
        context_tail: &[u32],
        max_k: Option<usize>,
    ) -> Option<DraftMatch> {
        let k_limit = max_k.unwrap_or(self.config.max_draft_k).min(self.config.max_draft_k);
        let mut tokens = Vec::with_capacity(k_limit);
        let meta = self.draft_into(context_tail, k_limit, &mut tokens)?;
        Some(DraftMatch {
            tokens,
            matched_ngram: meta.matched_ngram,
            source: meta.source,
            match_pos: meta.match_pos,
        })
    }

    /// Records target-model verification outcome (`accepted` clamped to `<= drafted`).
    pub fn record_verification(&mut self, drafted: usize, accepted: usize) {
        self.stats.tokens_drafted += drafted as u64;
        self.stats.tokens_accepted += accepted.min(drafted) as u64;
    }
}

/// Which trained speculative drafter checkpoint (if any) is currently armed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArmedDrafterKind {
    /// No external drafter checkpoint loaded.
    None,
    /// Only zero-weight prompt/session suffix lookup is active.
    PromptLookupOnly,
    /// Model-native multi-token prediction module(s).
    NativeMtp,
    /// DSpine tree/batched drafter checkpoint.
    DSpine,
    /// DFlash2 block-diffusion drafter checkpoint.
    DFlash2,
}

/// Output recommendation from [`TopKExpertSelfDraftPolicy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfDraftRecommendation {
    /// Whether reduced top-K MoE self-drafting should run on this decode step.
    pub enabled: bool,
    /// Number of routed experts to execute during draft steps (`2` or `4` when enabled).
    pub draft_top_k: usize,
    /// Full model routed top-K used during the exact lossless verification pass.
    pub full_top_k: usize,
    /// Recommended speculative lookahead depth `K` (`0` when disabled).
    pub draft_steps_k: usize,
    /// Always `true`: rejection sampling / greedy verify runs full `full_top_k` weights.
    pub lossless_verify: bool,
    /// Approximate routed-expert weight HBM bandwidth ratio (`draft_top_k / full_top_k`).
    pub estimated_expert_bw_ratio: f32,
    /// Concise static explanation for telemetry / startup logs.
    pub reason: &'static str,
}

/// Day-1 lossless MoE expert self-drafting policy (reduces routed top-K to top-2 or top-4 for
/// draft steps, verified losslessly by the full top-K model) when no `DFlash2`, `DSpine`, or
/// native MTP checkpoint is armed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopKExpertSelfDraftPolicy {
    /// Model's full routed `num_experts_per_tok` (e.g. `8` for Qwen4 / GLM-5.3 / DeepSeek).
    pub full_top_k: usize,
    /// Active decode batch cutoff at/above which self-drafting shuts off to protect compute-bound TPS.
    pub max_batch_cutoff: usize,
    /// EMA acceptance-rate threshold below which top-2 widens to top-4 for better draft fidelity.
    pub widen_to_top4_below_accept: f32,
    /// EMA acceptance-rate threshold below which self-drafting disables even at top-4.
    pub disable_below_accept: f32,
    /// Default speculative lookahead steps when top-2 is selected.
    pub top2_draft_steps_k: usize,
    /// Default speculative lookahead steps when top-4 is selected.
    pub top4_draft_steps_k: usize,
}

impl TopKExpertSelfDraftPolicy {
    /// Sensible Day-1 defaults for top-K routed MoE models (e.g. `full_top_k = 8`).
    #[must_use]
    pub const fn for_moe(full_top_k: usize) -> Self {
        Self {
            full_top_k,
            max_batch_cutoff: 8,
            widen_to_top4_below_accept: 0.45,
            disable_below_accept: 0.20,
            top2_draft_steps_k: 4,
            top4_draft_steps_k: 3,
        }
    }

    /// Evaluates whether reduced top-2 / top-4 lossless expert self-drafting should engage.
    ///
    /// `observed_accept_rate`: optional EMA token acceptance rate in `[0.0, 1.0]` (`None` on Day-1 cold start).
    #[must_use]
    pub fn recommend(
        &self,
        armed_drafter: ArmedDrafterKind,
        active_batch: usize,
        observed_accept_rate: Option<f32>,
    ) -> SelfDraftRecommendation {
        let disabled = |reason: &'static str| SelfDraftRecommendation {
            enabled: false,
            draft_top_k: self.full_top_k,
            full_top_k: self.full_top_k,
            draft_steps_k: 0,
            lossless_verify: true,
            estimated_expert_bw_ratio: 1.0,
            reason,
        };

        if matches!(
            armed_drafter,
            ArmedDrafterKind::NativeMtp | ArmedDrafterKind::DSpine | ArmedDrafterKind::DFlash2
        ) {
            return disabled("dedicated_drafter_armed");
        }
        if self.full_top_k < 4 {
            return disabled("full_topk_too_small_for_self_draft");
        }
        if active_batch == 0 || active_batch >= self.max_batch_cutoff {
            return disabled("active_batch_at_or_above_cutoff");
        }

        if let Some(rate) = observed_accept_rate {
            if !rate.is_finite() || rate < self.disable_below_accept {
                return disabled("acceptance_below_threshold");
            }
            if rate < self.widen_to_top4_below_accept && self.full_top_k >= 6 {
                return SelfDraftRecommendation {
                    enabled: true,
                    draft_top_k: 4,
                    full_top_k: self.full_top_k,
                    draft_steps_k: self.top4_draft_steps_k.clamp(1, MAX_DRAFT_K),
                    lossless_verify: true,
                    estimated_expert_bw_ratio: 4.0 / (self.full_top_k as f32),
                    reason: "day1_lossless_top4_self_draft_widened",
                };
            }
        }

        // Low-batch default: top-2 when full_top_k >= 4 (4x expert BW cut on top-8, 2x on top-4);
        // step up to top-4 at mid-batch (`active_batch >= max_batch_cutoff / 2`) if full_top_k >= 8.
        let use_top4 = self.full_top_k >= 8
            && self.max_batch_cutoff >= 4
            && active_batch >= (self.max_batch_cutoff / 2)
            && observed_accept_rate.is_none();
        let draft_top_k = if use_top4 { 4 } else { 2 };
        let steps_k = if draft_top_k == 4 {
            self.top4_draft_steps_k
        } else {
            self.top2_draft_steps_k
        };
        SelfDraftRecommendation {
            enabled: true,
            draft_top_k,
            full_top_k: self.full_top_k,
            draft_steps_k: steps_k.clamp(1, MAX_DRAFT_K),
            lossless_verify: true,
            estimated_expert_bw_ratio: (draft_top_k as f32) / (self.full_top_k as f32),
            reason: if draft_top_k == 4 {
                "day1_lossless_top4_self_draft"
            } else {
                "day1_lossless_top2_self_draft"
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn basic_lookup_avoids_self_match_and_prefers_longest() {
        let mut d = PromptLookupDrafter::new(PromptLookupConfig {
            min_ngram: 2,
            max_ngram: 6,
            max_draft_k: 4,
            max_indexed_tokens: 1024,
            session_ring_capacity: 0,
        });
        // Earlier 3-gram [10, 20, 30] -> [101, 102, 103, 104], later 2-gram [20, 30] -> [999, 998].
        // Tip ends with [10, 20, 30]: MUST match the 3-gram (not self, not shorter 2-gram!).
        d.ingest_prompt(&[10, 20, 30, 101, 102, 103, 104, 7, 20, 30, 999, 998, 5, 10, 20, 30]);
        let hit = d.draft(None).expect("expected 3-gram match");
        assert_eq!(hit.matched_ngram, 3);
        assert_eq!(hit.source, MatchSource::Sequence);
        assert_eq!(hit.match_pos, 0);
        assert_eq!(hit.tokens, vec![101, 102, 103, 104]);
    }

    #[test]
    fn deterministic_tie_break_prefers_most_recent_match() {
        let mut d = PromptLookupDrafter::new(PromptLookupConfig {
            min_ngram: 2,
            max_ngram: 4,
            max_draft_k: 3,
            max_indexed_tokens: 1024,
            session_ring_capacity: 0,
        });
        // Three occurrences of [1, 2]: pos 0 -> [10,11], pos 5 -> [20,21], pos 10 -> [30,31].
        d.ingest_prompt(&[1, 2, 10, 11, 99, 1, 2, 20, 21, 98, 1, 2, 30, 31, 97, 1, 2]);
        let hit = d.draft(Some(2)).expect("expected most recent 2-gram match");
        assert_eq!(hit.matched_ngram, 2);
        assert_eq!(hit.match_pos, 10);
        assert_eq!(hit.tokens, vec![30, 31]);

        // After pushing accepted continuation [40], the [1,2] at pos 15 becomes indexed and newest!
        d.push_tokens(&[40, 41, 77, 1, 2]);
        let hit2 = d.draft(Some(2)).expect("expected updated newest match");
        assert_eq!(hit2.match_pos, 15);
        assert_eq!(hit2.tokens, vec![40, 41]);
    }

    #[test]
    fn repeated_single_token_and_short_edge_cases() {
        let mut d = PromptLookupDrafter::new(PromptLookupConfig::default());
        assert!(d.draft(None).is_none());
        d.push_token(7);
        assert!(d.draft(None).is_none());
        d.push_token(7);
        assert!(d.draft(None).is_none());
        d.push_token(7);
        // [7, 7, 7]: indexed [7, 7] at pos 0 -> continuation [7] at pos 2.
        let hit = d.draft(Some(4)).expect("expected repeated token draft");
        assert_eq!(hit.matched_ngram, 2);
        assert_eq!(hit.tokens, vec![7]);
        assert!(d.draft(Some(0)).is_none());
    }

    #[test]
    fn ring_buffer_wrap_evicts_stale_keys_strictly_bounded() {
        let cap = 64usize;
        let mut d = PromptLookupDrafter::new(PromptLookupConfig {
            min_ngram: 2,
            max_ngram: 6,
            max_draft_k: 4,
            max_indexed_tokens: cap,
            session_ring_capacity: 32,
        });
        // Push 10x capacity unique tokens to force heavy wrap-around eviction.
        for tok in 0u32..(cap as u32 * 10) {
            d.push_token(tok);
            assert!(
                d.sequence_max_width_entries() <= cap,
                "unbounded table growth at tok={tok}: entries={}",
                d.sequence_max_width_entries()
            );
        }
        assert_eq!(d.sequence_len(), cap);
        // Early evicted tokens [0, 1] must NOT match anymore!
        assert!(d.peek_draft(&[0, 1], Some(4)).is_none());
        // Still-live recent tokens MUST match with exact continuation!
        let live_base = (cap as u32 * 10) - 20;
        let hit = d
            .peek_draft(&[live_base, live_base + 1, live_base + 2], Some(3))
            .expect("live token suffix should match after wrap");
        assert_eq!(hit.matched_ngram, 3);
        assert_eq!(hit.tokens, vec![live_base + 3, live_base + 4, live_base + 5]);

        // Also test giant single `ingest_prompt` > capacity fast-skip path.
        let giant: Vec<u32> = (10_000u32..10_500u32).collect();
        d.ingest_prompt(&giant);
        assert_eq!(d.sequence_len(), cap);
        assert!(d.sequence_max_width_entries() <= cap);
        assert!(d.peek_draft(&[10_000, 10_001], Some(2)).is_none());
        let ghit = d.peek_draft(&[10_480, 10_481], Some(2)).expect("tail of giant prompt live");
        assert_eq!(ghit.tokens, vec![10_482, 10_483]);
    }

    #[test]
    fn session_ring_survives_reset_sequence_and_prefers_sequence_on_tie() {
        let mut d = PromptLookupDrafter::new(PromptLookupConfig {
            min_ngram: 2,
            max_ngram: 6,
            max_draft_k: 5,
            max_indexed_tokens: 256,
            session_ring_capacity: 128,
        });
        // Tool-call JSON schema fragment stored in session ring buffer.
        let tool_call = [500, 501, 502, 503, 504, 505, 506, 507];
        d.commit_turn_to_session(&tool_call);

        // Turn 2 starts fresh (`reset_sequence` preserves session ring!).
        d.reset_sequence();
        assert_eq!(d.sequence_len(), 0);
        assert_eq!(d.session_len(), tool_call.len());

        d.ingest_prompt(&[900, 901, 500, 501, 502]);
        let hit = d.draft(Some(4)).expect("expected session ring fallback match");
        assert_eq!(hit.source, MatchSource::SessionRing);
        assert_eq!(hit.matched_ngram, 3);
        assert_eq!(hit.tokens, vec![503, 504, 505, 506]);

        // Add same 3-gram inside active sequence -> equal `n` tie MUST favor Sequence!
        d.push_tokens(&[603, 604, 888, 500, 501, 502]);
        let tie_hit = d.draft(Some(2)).expect("expected sequence tie-break match");
        assert_eq!(tie_hit.source, MatchSource::Sequence);
        assert_eq!(tie_hit.matched_ngram, 3);
        assert_eq!(tie_hit.tokens, vec![603, 604]);

        d.record_verification(4, 3);
        let st = d.stats();
        assert_eq!(st.lookups, 2);
        assert_eq!(st.hits, 2);
        assert_eq!(st.session_hits, 1);
        assert_eq!(st.sequence_hits, 1);
        assert!((st.acceptance_rate() - 0.75).abs() < 1e-9);
    }

    #[test]
    fn config_clamps_bounds_and_zero_alloc_draft_into() {
        let cfg = PromptLookupConfig {
            min_ngram: 0,
            max_ngram: 99,
            max_draft_k: 64,
            max_indexed_tokens: 9_999_999,
            session_ring_capacity: 9_999_999,
        }
        .sanitized();
        assert_eq!(cfg.min_ngram, MIN_ALLOWED_NGRAM);
        assert_eq!(cfg.max_ngram, MAX_ALLOWED_NGRAM);
        assert_eq!(cfg.max_draft_k, MAX_DRAFT_K);
        assert_eq!(cfg.max_indexed_tokens, MAX_SUPPORTED_INDEXED_TOKENS);
        assert_eq!(cfg.session_ring_capacity, MAX_SUPPORTED_INDEXED_TOKENS);

        let mut d = PromptLookupDrafter::new(PromptLookupConfig::default());
        d.ingest_prompt(&[42, 43, 44, 45, 46, 47, 1, 2, 42, 43, 44]);
        let mut scratch = Vec::with_capacity(16);
        let ptr_before = scratch.as_ptr();
        let meta = d.draft_current_into(3, &mut scratch).expect("expected hit");
        assert_eq!(scratch.as_ptr(), ptr_before, "draft_into must not reallocate");
        assert_eq!(meta.drafted_len, 3);
        assert_eq!(scratch, vec![45, 46, 47]);
    }

    #[test]
    fn topk_expert_self_draft_policy_matrix() {
        let pol = TopKExpertSelfDraftPolicy::for_moe(8);
        // External drafters armed -> disabled.
        for kind in [
            ArmedDrafterKind::NativeMtp,
            ArmedDrafterKind::DSpine,
            ArmedDrafterKind::DFlash2,
        ] {
            let r = pol.recommend(kind, 1, None);
            assert!(!r.enabled && r.draft_steps_k == 0 && r.lossless_verify);
        }
        // Day-1 cold start, C=1 -> lossless top-2 (0.25x routed expert BW!).
        let r_c1 = pol.recommend(ArmedDrafterKind::None, 1, None);
        assert!(r_c1.enabled && r_c1.draft_top_k == 2 && r_c1.lossless_verify);
        assert!((r_c1.estimated_expert_bw_ratio - 0.25).abs() < 1e-6);

        // PromptLookupOnly still allows top-2 expert self-drafting fallback on lookup miss.
        let r_pl = pol.recommend(ArmedDrafterKind::PromptLookupOnly, 2, Some(0.60));
        assert!(r_pl.enabled && r_pl.draft_top_k == 2);

        // Moderate acceptance rate widens to top-4 (0.50x expert BW).
        let r_widen = pol.recommend(ArmedDrafterKind::None, 1, Some(0.35));
        assert!(r_widen.enabled && r_widen.draft_top_k == 4);
        assert!((r_widen.estimated_expert_bw_ratio - 0.50).abs() < 1e-6);

        // Very low acceptance rate or high batch cutoff disables cleanly.
        assert!(!pol.recommend(ArmedDrafterKind::None, 1, Some(0.10)).enabled);
        assert!(!pol.recommend(ArmedDrafterKind::None, 8, None).enabled);
        assert!(!TopKExpertSelfDraftPolicy::for_moe(2).recommend(ArmedDrafterKind::None, 1, None).enabled);
    }

    #[test]
    fn lookup_latency_microbenchmark_under_5us() {
        let mut d = PromptLookupDrafter::new(PromptLookupConfig {
            min_ngram: 2,
            max_ngram: 6,
            max_draft_k: 8,
            max_indexed_tokens: DEFAULT_MAX_INDEXED_TOKENS,
            session_ring_capacity: 16_384,
        });
        // Index a realistic 32K-token pseudo-code prompt with deterministic LCG tokens.
        let mut prompt = Vec::with_capacity(32_768);
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..32_768 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            prompt.push(((s >> 33) as u32) % 248_320);
        }
        d.ingest_prompt(&prompt);
        d.ingest_session_tokens(&prompt[..8192]);

        let hit_tail = &prompt[20_000..20_006];
        let miss_tail = [248_301, 248_302, 248_303, 248_304, 248_305, 248_306];
        let mut out = Vec::with_capacity(8);
        let iters = 20_000usize;

        let t0 = Instant::now();
        let mut hits = 0usize;
        for i in 0..iters {
            let tail = if (i & 1) == 0 { hit_tail } else { &miss_tail };
            if d.draft_into(tail, 8, &mut out).is_some() {
                hits += 1;
            }
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        let us_per_lookup = elapsed_us / (iters as f64);
        assert_eq!(hits, iters / 2);
        println!("PROMPT_LOOKUP_BENCH iters={iters} total_us={elapsed_us:.1} us_per_lookup={us_per_lookup:.3}");
        assert!(
            us_per_lookup < 5.0,
            "O(1) lookup latency {us_per_lookup:.3} us exceeded 5.0 us budget"
        );
    }
}

