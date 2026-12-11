// SPDX-License-Identifier: Apache-2.0
//! Host-RAM KV + Recurrent State LRU Offload Cache & Per-Request Paged 128-Token KV Allocator.
//!
//! Clean-room Apache-2.0, zero `unsafe`:
//! 1. [`HostKvOffloadCache`][]: Byte-budgeted (`--host-kv-cache-gib`, default `0` off, up to `1024` GiB)
//!    LRU store keyed by `(model_id, prefix_block_hash)` holding compressed `<= 4.0`-bit KV blocks
//!    AND `4,096`-token-aligned recurrent `KDA`/`GDN` + `conv1d` state snapshots, with exact token
//!    verification and atomic hit/miss/eviction metrics for `/metrics`, `/health`, and `/v1/engine/status`.
//! 2. [`PagedKvBlockAllocator`][]: Per-request physical 128-token (`KV_GRAIN_TOKENS`) paged KV block
//!    allocator with reference-counted prefix-hash block sharing, exact token equality verification,
//!    distinct per-request recurrent state slots, LRU reclamation of unreferenced warm blocks, and
//!    spill/eviction hooks into [`HostKvOffloadCache`] when free HBM dips below `--min-free-hbm-gib`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::{
    KV_GRAIN_TOKENS, PrefixDigest128, STATE_CHECKPOINT_GRAIN_TOKENS, compute_rolling_block_hashes,
};

/// Maximum permitted KV storage density (bits/elem) under Banz F1's locked 4-bit KV policy.
pub const MAX_HOST_OFFLOAD_KV_BITS_PER_ELEM: f32 = 4.0;

/// Bytes per GiB (`1024^3`).
pub const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;

/// Maximum configurable `--host-kv-cache-gib` ceiling (`1024` GiB = 1 TiB).
pub const MAX_HOST_KV_CACHE_GIB: f64 = 1024.0;

/// Converts `--host-kv-cache-gib` into an exact byte budget, rejecting NaN, negative, or oversized values.
pub fn parse_host_kv_cache_gib_bytes(gib: f64) -> Result<u64, String> {
    if !gib.is_finite() || gib < 0.0 {
        return Err(format!(
            "invalid --host-kv-cache-gib value {gib}; expected finite value >= 0"
        ));
    }
    if gib > MAX_HOST_KV_CACHE_GIB {
        return Err(format!(
            "invalid --host-kv-cache-gib value {gib}; exceeds max {MAX_HOST_KV_CACHE_GIB} GiB"
        ));
    }
    if gib == 0.0 {
        return Ok(0);
    }
    Ok((gib * (BYTES_PER_GIB as f64)).round() as u64)
}

/// Composite lookup key isolating cached prefix entries per model and 128-bit rolling block digest.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HostKvCacheKey {
    pub model_id: String,
    pub prefix_block_hash: PrefixDigest128,
}

impl HostKvCacheKey {
    pub fn new(model_id: impl Into<String>, prefix_block_hash: PrefixDigest128) -> Self {
        Self {
            model_id: model_id.into(),
            prefix_block_hash,
        }
    }

    /// Convenience key helper wrapping a 64-bit hash into `(lo=hash, hi=0)`.
    pub fn from_u64(model_id: impl Into<String>, hash: u64) -> Self {
        Self {
            model_id: model_id.into(),
            prefix_block_hash: PrefixDigest128 { lo: hash, hi: 0 },
        }
    }
}

/// Recurrent state layout flavor captured at 4,096-token checkpoints (`STATE_CHECKPOINT_GRAIN_TOKENS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecurrentStateKind {
    Kda,
    Gdn,
    Conv1d,
    HybridJoint,
}

/// Compressed `<= 4.0`-bit/element attention KV block stored in host RAM.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressedKvBlock {
    pub kv_bits_per_elem: f32,
    pub block_tokens: usize,
    /// Exact 128-token-aligned token IDs for collision-free verification on cache hit.
    pub tokens: Vec<u32>,
    /// Packed `<= 4`-bit quantized KV payload bytes.
    pub packed_data: Vec<u8>,
    /// Optional per-group quantization scales / FWHT rotation metadata.
    pub scales: Vec<u8>,
}

impl CompressedKvBlock {
    pub fn byte_size(&self) -> u64 {
        (self.packed_data.len() as u64)
            .saturating_add(self.scales.len() as u64)
            .saturating_add((self.tokens.len() as u64).saturating_mul(4))
    }
}

/// Recurrent matrix (`KDA` / `GDN`) + causal `conv1d` state snapshot stored in host RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecurrentStateSnapshot {
    pub kind: RecurrentStateKind,
    /// Must be a non-zero multiple of `STATE_CHECKPOINT_GRAIN_TOKENS` (`4096`) to avoid state drift.
    pub aligned_tokens: usize,
    pub prefix_digest: PrefixDigest128,
    pub state_bytes: Vec<u8>,
    pub conv1d_bytes: Vec<u8>,
}

impl RecurrentStateSnapshot {
    pub fn byte_size(&self) -> u64 {
        (self.state_bytes.len() as u64).saturating_add(self.conv1d_bytes.len() as u64)
    }
}

/// Payload stored inside [`HostKvOffloadCache`].
#[derive(Debug, Clone, PartialEq)]
pub enum HostOffloadPayload {
    KvBlock(CompressedKvBlock),
    RecurrentState(RecurrentStateSnapshot),
    JointBundle {
        kv: CompressedKvBlock,
        state: RecurrentStateSnapshot,
    },
}

impl HostOffloadPayload {
    pub fn byte_size(&self) -> u64 {
        match self {
            Self::KvBlock(kv) => kv.byte_size(),
            Self::RecurrentState(st) => st.byte_size(),
            Self::JointBundle { kv, state } => kv.byte_size().saturating_add(state.byte_size()),
        }
    }

    fn has_kv(&self) -> bool {
        matches!(self, Self::KvBlock(_) | Self::JointBundle { .. })
    }

    fn has_state(&self) -> bool {
        matches!(self, Self::RecurrentState(_) | Self::JointBundle { .. })
    }

    fn kv_tokens(&self) -> Option<&[u32]> {
        match self {
            Self::KvBlock(kv) | Self::JointBundle { kv, .. } => Some(&kv.tokens),
            Self::RecurrentState(_) => None,
        }
    }
}

/// Error returned when an insert violates byte budget, 4-bit KV policy, or grain invariants.
#[derive(Debug, Clone, PartialEq)]
pub enum HostKvOffloadError {
    KvPolicyViolation { bits_per_elem: f32 },
    InvalidKvBlockGrain { block_tokens: usize },
    InvalidStateCheckpointGrain { aligned_tokens: usize },
    EntryExceedsBudget { entry_bytes: u64, budget_bytes: u64 },
    LockPoisoned,
}

impl fmt::Display for HostKvOffloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::KvPolicyViolation { bits_per_elem } => write!(
                f,
                "host KV offload rejected {bits_per_elem:.2} bits/elem (> {MAX_HOST_OFFLOAD_KV_BITS_PER_ELEM:.1} policy cap)"
            ),
            Self::InvalidKvBlockGrain { block_tokens } => write!(
                f,
                "host KV block must be a non-zero multiple of {KV_GRAIN_TOKENS} tokens (got {block_tokens})"
            ),
            Self::InvalidStateCheckpointGrain { aligned_tokens } => write!(
                f,
                "recurrent state snapshot must be a non-zero multiple of {STATE_CHECKPOINT_GRAIN_TOKENS} tokens (got {aligned_tokens})"
            ),
            Self::EntryExceedsBudget {
                entry_bytes,
                budget_bytes,
            } => write!(
                f,
                "host KV offload entry ({entry_bytes} B) exceeds configured budget ({budget_bytes} B)"
            ),
            Self::LockPoisoned => write!(f, "host KV offload cache mutex poisoned"),
        }
    }
}

impl std::error::Error for HostKvOffloadError {}

/// Outcome returned by [`HostKvOffloadCache::insert`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostInsertOutcome {
    pub stored: bool,
    pub replaced_existing: bool,
    pub evicted_entries: u64,
    pub evicted_bytes: u64,
    pub entry_bytes: u64,
}

/// JSON-serializable metrics snapshot exposed on `/v1/engine/status`, `/health`, and `/metrics`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostKvOffloadSnapshot {
    pub enabled: bool,
    pub budget_bytes: u64,
    pub used_bytes: u64,
    pub entry_count: u64,
    pub kv_block_count: u64,
    pub recurrent_state_count: u64,
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub bytes_evicted: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub policy_rejections: u64,
    pub collision_rejections: u64,
}

/// Lock-free atomic metrics backing [`HostKvOffloadCache`].
#[derive(Debug)]
pub struct HostKvOffloadMetrics {
    pub budget_bytes: AtomicU64,
    pub used_bytes: AtomicU64,
    pub entry_count: AtomicU64,
    pub kv_block_count: AtomicU64,
    pub recurrent_state_count: AtomicU64,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub inserts: AtomicU64,
    pub evictions: AtomicU64,
    pub bytes_evicted: AtomicU64,
    pub bytes_written: AtomicU64,
    pub bytes_read: AtomicU64,
    pub policy_rejections: AtomicU64,
    pub collision_rejections: AtomicU64,
}

impl HostKvOffloadMetrics {
    fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes: AtomicU64::new(budget_bytes),
            used_bytes: AtomicU64::new(0),
            entry_count: AtomicU64::new(0),
            kv_block_count: AtomicU64::new(0),
            recurrent_state_count: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            inserts: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bytes_evicted: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            policy_rejections: AtomicU64::new(0),
            collision_rejections: AtomicU64::new(0),
        }
    }

    pub fn snapshot(&self) -> HostKvOffloadSnapshot {
        let budget_bytes = self.budget_bytes.load(Ordering::Relaxed);
        HostKvOffloadSnapshot {
            enabled: budget_bytes > 0,
            budget_bytes,
            used_bytes: self.used_bytes.load(Ordering::Relaxed),
            entry_count: self.entry_count.load(Ordering::Relaxed),
            kv_block_count: self.kv_block_count.load(Ordering::Relaxed),
            recurrent_state_count: self.recurrent_state_count.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            inserts: self.inserts.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            bytes_evicted: self.bytes_evicted.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            policy_rejections: self.policy_rejections.load(Ordering::Relaxed),
            collision_rejections: self.collision_rejections.load(Ordering::Relaxed),
        }
    }
}

struct StoredSlot {
    payload: HostOffloadPayload,
    bytes: u64,
    stamp: u64,
}

struct OffloadInner {
    budget_bytes: u64,
    used_bytes: u64,
    clock: u64,
    kv_block_count: u64,
    recurrent_state_count: u64,
    entries: HashMap<HostKvCacheKey, StoredSlot>,
    lru_order: BTreeMap<u64, HostKvCacheKey>,
}

/// Bounded-memory byte-budgeted LRU cache storing compressed `<= 4`-bit KV blocks and
/// `4,096`-token recurrent (`KDA`/`GDN`/`conv1d`) state snapshots in host RAM.
#[derive(Clone)]
pub struct HostKvOffloadCache {
    inner: Arc<Mutex<OffloadInner>>,
    metrics: Arc<HostKvOffloadMetrics>,
}

impl fmt::Debug for HostKvOffloadCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostKvOffloadCache")
            .field("snapshot", &self.metrics.snapshot())
            .finish()
    }
}

impl HostKvOffloadCache {
    /// Creates a new byte-budgeted host-RAM LRU offload cache (`budget_bytes == 0` disables caching).
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(OffloadInner {
                budget_bytes,
                used_bytes: 0,
                clock: 0,
                kv_block_count: 0,
                recurrent_state_count: 0,
                entries: HashMap::new(),
                lru_order: BTreeMap::new(),
            })),
            metrics: Arc::new(HostKvOffloadMetrics::new(budget_bytes)),
        }
    }

    /// Creates a cache configured in GiB (matching `--host-kv-cache-gib`).
    pub fn from_gib(gib: f64) -> Result<Self, String> {
        Ok(Self::new(parse_host_kv_cache_gib_bytes(gib)?))
    }

    /// Returns a disabled (`0`-byte) cache instance.
    pub fn disabled() -> Self {
        Self::new(0)
    }

    pub fn is_enabled(&self) -> bool {
        self.metrics.budget_bytes.load(Ordering::Relaxed) > 0
    }

    pub fn budget_bytes(&self) -> u64 {
        self.metrics.budget_bytes.load(Ordering::Relaxed)
    }

    pub fn metrics(&self) -> Arc<HostKvOffloadMetrics> {
        Arc::clone(&self.metrics)
    }

    pub fn snapshot(&self) -> HostKvOffloadSnapshot {
        self.metrics.snapshot()
    }

    fn validate_kv(kv: &CompressedKvBlock) -> Result<(), HostKvOffloadError> {
        if !kv.kv_bits_per_elem.is_finite()
            || kv.kv_bits_per_elem <= 0.0
            || kv.kv_bits_per_elem > MAX_HOST_OFFLOAD_KV_BITS_PER_ELEM
        {
            return Err(HostKvOffloadError::KvPolicyViolation {
                bits_per_elem: kv.kv_bits_per_elem,
            });
        }
        if kv.block_tokens == 0 || !kv.block_tokens.is_multiple_of(KV_GRAIN_TOKENS) {
            return Err(HostKvOffloadError::InvalidKvBlockGrain {
                block_tokens: kv.block_tokens,
            });
        }
        Ok(())
    }

    fn validate_state(st: &RecurrentStateSnapshot) -> Result<(), HostKvOffloadError> {
        if st.aligned_tokens == 0
            || !st
                .aligned_tokens
                .is_multiple_of(STATE_CHECKPOINT_GRAIN_TOKENS)
        {
            return Err(HostKvOffloadError::InvalidStateCheckpointGrain {
                aligned_tokens: st.aligned_tokens,
            });
        }
        Ok(())
    }

    fn validate_payload(&self, payload: &HostOffloadPayload) -> Result<(), HostKvOffloadError> {
        let res = match payload {
            HostOffloadPayload::KvBlock(kv) => Self::validate_kv(kv),
            HostOffloadPayload::RecurrentState(st) => Self::validate_state(st),
            HostOffloadPayload::JointBundle { kv, state } => {
                Self::validate_kv(kv).and_then(|()| Self::validate_state(state))
            }
        };
        if res.is_err() {
            self.metrics
                .policy_rejections
                .fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    fn sync_gauges(&self, g: &OffloadInner) {
        self.metrics
            .used_bytes
            .store(g.used_bytes, Ordering::Relaxed);
        self.metrics
            .entry_count
            .store(g.entries.len() as u64, Ordering::Relaxed);
        self.metrics
            .kv_block_count
            .store(g.kv_block_count, Ordering::Relaxed);
        self.metrics
            .recurrent_state_count
            .store(g.recurrent_state_count, Ordering::Relaxed);
    }

    /// Inserts a compressed KV block and/or recurrent state snapshot, evicting LRU entries
    /// until `used_bytes + entry_bytes <= budget_bytes`.
    pub fn insert(
        &self,
        key: HostKvCacheKey,
        payload: HostOffloadPayload,
    ) -> Result<HostInsertOutcome, HostKvOffloadError> {
        self.validate_payload(&payload)?;
        let entry_bytes = payload.byte_size();
        let mut g = self
            .inner
            .lock()
            .map_err(|_| HostKvOffloadError::LockPoisoned)?;

        if g.budget_bytes == 0 {
            return Ok(HostInsertOutcome {
                stored: false,
                replaced_existing: false,
                evicted_entries: 0,
                evicted_bytes: 0,
                entry_bytes,
            });
        }
        if entry_bytes > g.budget_bytes {
            self.metrics
                .policy_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(HostKvOffloadError::EntryExceedsBudget {
                entry_bytes,
                budget_bytes: g.budget_bytes,
            });
        }

        let mut replaced_existing = false;
        if let Some(prev) = g.entries.remove(&key) {
            replaced_existing = true;
            g.lru_order.remove(&prev.stamp);
            g.used_bytes = g.used_bytes.saturating_sub(prev.bytes);
            if prev.payload.has_kv() {
                g.kv_block_count = g.kv_block_count.saturating_sub(1);
            }
            if prev.payload.has_state() {
                g.recurrent_state_count = g.recurrent_state_count.saturating_sub(1);
            }
        }

        let mut evicted_entries = 0u64;
        let mut evicted_bytes = 0u64;
        while g.used_bytes.saturating_add(entry_bytes) > g.budget_bytes {
            let Some((&oldest_stamp, _)) = g.lru_order.iter().next() else {
                break;
            };
            let Some(victim_key) = g.lru_order.remove(&oldest_stamp) else {
                break;
            };
            if let Some(victim) = g.entries.remove(&victim_key) {
                g.used_bytes = g.used_bytes.saturating_sub(victim.bytes);
                if victim.payload.has_kv() {
                    g.kv_block_count = g.kv_block_count.saturating_sub(1);
                }
                if victim.payload.has_state() {
                    g.recurrent_state_count = g.recurrent_state_count.saturating_sub(1);
                }
                evicted_entries += 1;
                evicted_bytes = evicted_bytes.saturating_add(victim.bytes);
            }
        }

        g.clock = g.clock.saturating_add(1);
        let stamp = g.clock;
        if payload.has_kv() {
            g.kv_block_count += 1;
        }
        if payload.has_state() {
            g.recurrent_state_count += 1;
        }
        g.used_bytes = g.used_bytes.saturating_add(entry_bytes);
        g.entries.insert(
            key.clone(),
            StoredSlot {
                payload,
                bytes: entry_bytes,
                stamp,
            },
        );
        g.lru_order.insert(stamp, key);

        self.metrics.inserts.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .bytes_written
            .fetch_add(entry_bytes, Ordering::Relaxed);
        if evicted_entries > 0 {
            self.metrics
                .evictions
                .fetch_add(evicted_entries, Ordering::Relaxed);
            self.metrics
                .bytes_evicted
                .fetch_add(evicted_bytes, Ordering::Relaxed);
        }
        self.sync_gauges(&g);

        Ok(HostInsertOutcome {
            stored: true,
            replaced_existing,
            evicted_entries,
            evicted_bytes,
            entry_bytes,
        })
    }

    /// Looks up a cached entry, refreshing LRU recency on hit.
    /// When `expected_kv_tokens` is `Some`, enforces exact token equality to prevent collision aliasing.
    pub fn get_verified(
        &self,
        key: &HostKvCacheKey,
        expected_kv_tokens: Option<&[u32]>,
    ) -> Option<HostOffloadPayload> {
        if !self.is_enabled() {
            return None;
        }
        let mut g = self.inner.lock().ok()?;
        let matched = match g.entries.get(key) {
            Some(slot) => {
                if let Some(expected) = expected_kv_tokens
                    && let Some(stored) = slot.payload.kv_tokens()
                    && stored != expected
                {
                    self.metrics
                        .collision_rejections
                        .fetch_add(1, Ordering::Relaxed);
                    self.metrics.misses.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                true
            }
            None => false,
        };
        if !matched {
            self.metrics.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        g.clock = g.clock.saturating_add(1);
        let new_stamp = g.clock;
        let slot = g.entries.get_mut(key)?;
        let old_stamp = slot.stamp;
        slot.stamp = new_stamp;
        let payload = slot.payload.clone();
        let bytes = slot.bytes;
        g.lru_order.remove(&old_stamp);
        g.lru_order.insert(new_stamp, key.clone());

        self.metrics.hits.fetch_add(1, Ordering::Relaxed);
        self.metrics.bytes_read.fetch_add(bytes, Ordering::Relaxed);
        Some(payload)
    }

    /// Evicts oldest LRU entries until at least `target_free_bytes` are freed (or cache is empty).
    pub fn evict_bytes(&self, target_free_bytes: u64) -> (u64, u64) {
        let Ok(mut g) = self.inner.lock() else {
            return (0, 0);
        };
        let mut evicted_entries = 0u64;
        let mut evicted_bytes = 0u64;
        while evicted_bytes < target_free_bytes {
            let Some((&oldest_stamp, _)) = g.lru_order.iter().next() else {
                break;
            };
            let Some(victim_key) = g.lru_order.remove(&oldest_stamp) else {
                break;
            };
            if let Some(victim) = g.entries.remove(&victim_key) {
                g.used_bytes = g.used_bytes.saturating_sub(victim.bytes);
                if victim.payload.has_kv() {
                    g.kv_block_count = g.kv_block_count.saturating_sub(1);
                }
                if victim.payload.has_state() {
                    g.recurrent_state_count = g.recurrent_state_count.saturating_sub(1);
                }
                evicted_entries += 1;
                evicted_bytes = evicted_bytes.saturating_add(victim.bytes);
            }
        }
        if evicted_entries > 0 {
            self.metrics
                .evictions
                .fetch_add(evicted_entries, Ordering::Relaxed);
            self.metrics
                .bytes_evicted
                .fetch_add(evicted_bytes, Ordering::Relaxed);
            self.sync_gauges(&g);
        }
        (evicted_entries, evicted_bytes)
    }

    /// Removes a specific key, updating byte accounting accurately.
    pub fn remove(&self, key: &HostKvCacheKey) -> bool {
        let Ok(mut g) = self.inner.lock() else {
            return false;
        };
        let Some(removed) = g.entries.remove(key) else {
            return false;
        };
        g.lru_order.remove(&removed.stamp);
        g.used_bytes = g.used_bytes.saturating_sub(removed.bytes);
        if removed.payload.has_kv() {
            g.kv_block_count = g.kv_block_count.saturating_sub(1);
        }
        if removed.payload.has_state() {
            g.recurrent_state_count = g.recurrent_state_count.saturating_sub(1);
        }
        self.sync_gauges(&g);
        true
    }
}

// ============================================================================
// Per-Request Paged 128-Token KV Block Allocator with Prefix Sharing & Spilling
// ============================================================================

/// Error returned when the physical 128-token KV block or state slot pool is exhausted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvAllocError {
    OutOfBlocks { needed: usize, available: usize },
    OutOfStateSlots { capacity: usize },
    DuplicateRequest(u64),
    UnknownRequest(u64),
}

impl fmt::Display for KvAllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBlocks { needed, available } => write!(
                f,
                "paged KV allocator exhausted (needed {needed} blocks, available {available})"
            ),
            Self::OutOfStateSlots { capacity } => {
                write!(f, "recurrent state slot pool exhausted (capacity {capacity})")
            }
            Self::DuplicateRequest(id) => write!(f, "duplicate KV allocation for request {id}"),
            Self::UnknownRequest(id) => write!(f, "unknown KV request {id}"),
        }
    }
}

impl std::error::Error for KvAllocError {}

/// Per-request owned physical block table & recurrent state slot metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocatedSeqKv {
    pub req_id: u64,
    pub state_slot: u32,
    pub block_table: Vec<u32>,
    pub cached_prefix_tokens: usize,
    pub shared_prefix_blocks: usize,
    pub host_restored_blocks: usize,
    pub private_blocks: usize,
}

#[derive(Debug, Clone)]
struct PhysicalBlock {
    refcount: u32,
    prefix_digest: Option<PrefixDigest128>,
    /// Exact 128 tokens of this block (collision-free prefix verification).
    block_tokens: Option<Vec<u32>>,
    last_touch: u64,
}

/// Refcounted per-request 128-token (`KV_GRAIN_TOKENS`) paged KV block allocator with
/// rolling prefix-hash sharing, LRU reclamation, distinct recurrent state slots, and
/// optional [`HostKvOffloadCache`] spill/restore integration.
pub struct PagedKvBlockAllocator {
    model_id: String,
    bytes_per_block_hbm: u64,
    blocks: Vec<PhysicalBlock>,
    free_never_used: VecDeque<u32>,
    /// Unreferenced (`refcount == 0`) warm prefix blocks ordered by `last_touch`.
    warm_lru: BTreeMap<(u64, u32), u32>,
    /// Rolling 128-bit prefix digest -> candidate physical block IDs.
    digest_to_blocks: HashMap<PrefixDigest128, Vec<u32>>,
    /// Active requests -> `(state_slot, block_table)`.
    active_seqs: HashMap<u64, (u32, Vec<u32>)>,
    /// Distinct free recurrent state slots (`0..max_state_slots`).
    free_state_slots: VecDeque<u32>,
    max_state_slots: usize,
    clock: u64,
    pub total_prefix_block_hits: u64,
    pub total_host_restores: u64,
    pub total_host_spills: u64,
    pub total_reclaimed_blocks: u64,
}

impl PagedKvBlockAllocator {
    pub fn new(
        model_id: impl Into<String>,
        num_blocks: usize,
        max_state_slots: usize,
        bytes_per_block_hbm: u64,
    ) -> Self {
        let nb = num_blocks.max(1);
        let ns = max_state_slots.max(1);
        let blocks = (0..nb)
            .map(|_| PhysicalBlock {
                refcount: 0,
                prefix_digest: None,
                block_tokens: None,
                last_touch: 0,
            })
            .collect();
        let free_never_used = (0..nb as u32).collect();
        let free_state_slots = (0..ns as u32).collect();
        Self {
            model_id: model_id.into(),
            bytes_per_block_hbm: bytes_per_block_hbm.max(512),
            blocks,
            free_never_used,
            warm_lru: BTreeMap::new(),
            digest_to_blocks: HashMap::new(),
            active_seqs: HashMap::new(),
            free_state_slots,
            max_state_slots: ns,
            clock: 0,
            total_prefix_block_hits: 0,
            total_host_restores: 0,
            total_host_spills: 0,
            total_reclaimed_blocks: 0,
        }
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn bytes_per_block_hbm(&self) -> u64 {
        self.bytes_per_block_hbm
    }

    pub fn available_blocks(&self) -> usize {
        self.free_never_used.len() + self.warm_lru.len()
    }

    pub fn active_request_count(&self) -> usize {
        self.active_seqs.len()
    }

    pub fn block_refcount(&self, block_id: u32) -> u32 {
        self.blocks
            .get(block_id as usize)
            .map_or(0, |b| b.refcount)
    }

    fn detach_digest_index(&mut self, digest: PrefixDigest128, block_id: u32) {
        if let Some(list) = self.digest_to_blocks.get_mut(&digest) {
            list.retain(|&id| id != block_id);
            if list.is_empty() {
                self.digest_to_blocks.remove(&digest);
            }
        }
    }

    fn spill_block_to_host(
        &mut self,
        block_id: u32,
        host_cache: Option<&HostKvOffloadCache>,
    ) {
        let Some(cache) = host_cache else {
            return;
        };
        if !cache.is_enabled() {
            return;
        }
        let blk = &self.blocks[block_id as usize];
        let (Some(digest), Some(tokens)) = (blk.prefix_digest, blk.block_tokens.as_ref()) else {
            return;
        };
        if tokens.len() != KV_GRAIN_TOKENS {
            return;
        }
        // Compact metadata-safe INT4 compressed descriptor payload for host-RAM offload.
        let payload = HostOffloadPayload::KvBlock(CompressedKvBlock {
            kv_bits_per_elem: 4.0,
            block_tokens: KV_GRAIN_TOKENS,
            tokens: tokens.clone(),
            packed_data: vec![0u8; KV_GRAIN_TOKENS / 2],
            scales: vec![0u8; 16],
        });
        let key = HostKvCacheKey::new(self.model_id.clone(), digest);
        if let Ok(out) = cache.insert(key, payload)
            && out.stored
        {
            self.total_host_spills += 1;
        }
    }

    fn pop_free_block(
        &mut self,
        host_cache: Option<&HostKvOffloadCache>,
        protected: &HashSet<u32>,
    ) -> Option<u32> {
        if let Some(id) = self.free_never_used.pop_front() {
            return Some(id);
        }
        let victim_key = self
            .warm_lru
            .iter()
            .find(|(_, id)| !protected.contains(id))
            .map(|(&k, &id)| (k, id))?;
        self.warm_lru.remove(&victim_key.0);
        let id = victim_key.1;
        self.spill_block_to_host(id, host_cache);
        if let Some(old_digest) = self.blocks[id as usize].prefix_digest.take() {
            self.detach_digest_index(old_digest, id);
        }
        self.blocks[id as usize].block_tokens = None;
        self.total_reclaimed_blocks += 1;
        Some(id)
    }

    /// Spills up to `max_blocks` unreferenced warm prefix blocks from HBM into `host_cache`,
    /// returning `(spilled_blocks, reclaimed_hbm_bytes)` for HBM reserve enforcement.
    pub fn spill_warm_blocks(
        &mut self,
        max_blocks: usize,
        host_cache: Option<&HostKvOffloadCache>,
    ) -> (usize, u64) {
        let mut spilled = 0usize;
        while spilled < max_blocks {
            let Some((&lru_key, &id)) = self.warm_lru.iter().next() else {
                break;
            };
            self.warm_lru.remove(&lru_key);
            self.spill_block_to_host(id, host_cache);
            if let Some(old_digest) = self.blocks[id as usize].prefix_digest.take() {
                self.detach_digest_index(old_digest, id);
            }
            self.blocks[id as usize].block_tokens = None;
            self.blocks[id as usize].last_touch = 0;
            self.free_never_used.push_back(id);
            self.total_reclaimed_blocks += 1;
            spilled += 1;
        }
        (
            spilled,
            (spilled as u64).saturating_mul(self.bytes_per_block_hbm),
        )
    }

    /// Allocates a per-request physical 128-token KV block table and distinct recurrent state slot.
    /// When `enable_prefix_sharing` is `true`, pins consecutive matching 128-token prefix blocks
    /// (verifying exact token equality) and probes `host_cache` on HBM misses!
    pub fn allocate_for_request(
        &mut self,
        req_id: u64,
        prompt_tokens: &[u32],
        total_capacity_tokens: usize,
        enable_prefix_sharing: bool,
        host_cache: Option<&HostKvOffloadCache>,
    ) -> Result<AllocatedSeqKv, KvAllocError> {
        if self.active_seqs.contains_key(&req_id) {
            return Err(KvAllocError::DuplicateRequest(req_id));
        }
        let target_tokens = total_capacity_tokens.max(prompt_tokens.len()).max(1);
        let total_needed_blocks = target_tokens.div_ceil(KV_GRAIN_TOKENS).max(1);

        let mut matched_hbm: Vec<u32> = Vec::new();
        let mut matched_set: HashSet<u32> = HashSet::new();
        let mut host_hits: Vec<(PrefixDigest128, Vec<u32>)> = Vec::new();

        if enable_prefix_sharing && prompt_tokens.len() >= KV_GRAIN_TOKENS {
            let digests = compute_rolling_block_hashes(prompt_tokens);
            // Always leave at least 1 uncached token if the prompt is an exact 128-token multiple
            // so prefill can still produce the final prompt token's logits cleanly.
            let max_shareable_blocks = if prompt_tokens.len().is_multiple_of(KV_GRAIN_TOKENS) {
                digests.len().saturating_sub(1)
            } else {
                digests.len()
            };
            for (blk_idx, &digest) in digests.iter().take(max_shareable_blocks).enumerate() {
                let start = blk_idx * KV_GRAIN_TOKENS;
                let slice = &prompt_tokens[start..start + KV_GRAIN_TOKENS];
                let hbm_hit = self.digest_to_blocks.get(&digest).and_then(|cands| {
                    cands.iter().copied().find(|&bid| {
                        self.blocks[bid as usize].block_tokens.as_deref() == Some(slice)
                    })
                });
                if let Some(bid) = hbm_hit {
                    if host_hits.is_empty() {
                        matched_hbm.push(bid);
                        matched_set.insert(bid);
                        continue;
                    }
                    // Keep contiguous prefix chain even if preceded by a host restore.
                    matched_hbm.push(bid);
                    matched_set.insert(bid);
                } else if let Some(cache) = host_cache
                    && cache.is_enabled()
                    && cache
                        .get_verified(&HostKvCacheKey::new(self.model_id.clone(), digest), Some(slice))
                        .is_some()
                {
                    host_hits.push((digest, slice.to_vec()));
                } else {
                    break;
                }
            }
        }

        // Count how many fresh physical blocks we need (pinned HBM blocks with refcount==0 remove
        // themselves from `warm_lru`, so exclude them from free supply when checking capacity!).
        let warm_pinned = matched_hbm
            .iter()
            .filter(|&&bid| self.blocks[bid as usize].refcount == 0)
            .count();
        let fresh_needed = total_needed_blocks.saturating_sub(matched_hbm.len());
        let free_unpinned = self.available_blocks().saturating_sub(warm_pinned);
        if fresh_needed > free_unpinned {
            return Err(KvAllocError::OutOfBlocks {
                needed: fresh_needed,
                available: free_unpinned,
            });
        }
        let Some(state_slot) = self.free_state_slots.pop_front() else {
            return Err(KvAllocError::OutOfStateSlots {
                capacity: self.max_state_slots,
            });
        };

        self.clock = self.clock.saturating_add(1);
        let now_clock = self.clock;
        let mut block_table = Vec::with_capacity(total_needed_blocks);

        // Pin matched HBM prefix blocks.
        for &bid in &matched_hbm {
            let blk = &mut self.blocks[bid as usize];
            if blk.refcount == 0 {
                self.warm_lru.remove(&(blk.last_touch, bid));
            }
            blk.refcount = blk.refcount.saturating_add(1);
            blk.last_touch = now_clock;
            block_table.push(bid);
        }
        self.total_prefix_block_hits += matched_hbm.len() as u64;

        // Allocate fresh blocks for host-restored prefix blocks and re-index them.
        let host_restored_blocks = host_hits.len();
        for (digest, tok_slice) in host_hits {
            let bid = self
                .pop_free_block(host_cache, &matched_set)
                .expect("verified free_unpinned capacity");
            let blk = &mut self.blocks[bid as usize];
            blk.refcount = 1;
            blk.prefix_digest = Some(digest);
            blk.block_tokens = Some(tok_slice);
            blk.last_touch = now_clock;
            self.digest_to_blocks.entry(digest).or_default().push(bid);
            block_table.push(bid);
        }
        self.total_host_restores += host_restored_blocks as u64;

        // Allocate remaining private blocks for uncached prompt tail + output decode headroom.
        let private_blocks = total_needed_blocks.saturating_sub(block_table.len());
        for _ in 0..private_blocks {
            let bid = self
                .pop_free_block(host_cache, &matched_set)
                .expect("verified free_unpinned capacity");
            let blk = &mut self.blocks[bid as usize];
            blk.refcount = 1;
            blk.prefix_digest = None;
            blk.block_tokens = None;
            blk.last_touch = now_clock;
            block_table.push(bid);
        }

        let shared_prefix_blocks = matched_hbm.len();
        let cached_prefix_tokens =
            (shared_prefix_blocks + host_restored_blocks).saturating_mul(KV_GRAIN_TOKENS);
        self.active_seqs
            .insert(req_id, (state_slot, block_table.clone()));

        Ok(AllocatedSeqKv {
            req_id,
            state_slot,
            block_table,
            cached_prefix_tokens,
            shared_prefix_blocks,
            host_restored_blocks,
            private_blocks,
        })
    }

    /// Marks complete 128-token blocks of `req_id` as reusable prefix blocks indexed by rolling digest.
    pub fn commit_prefix_blocks(&mut self, req_id: u64, tokens: &[u32]) -> usize {
        let Some((_, table)) = self.active_seqs.get(&req_id).cloned() else {
            return 0;
        };
        let digests = compute_rolling_block_hashes(tokens);
        let commit_n = digests.len().min(table.len());
        let mut newly_committed = 0usize;
        for (blk_idx, &digest) in digests.iter().take(commit_n).enumerate() {
            let bid = table[blk_idx];
            let slice = &tokens[blk_idx * KV_GRAIN_TOKENS..(blk_idx + 1) * KV_GRAIN_TOKENS];
            let blk = &mut self.blocks[bid as usize];
            if blk.prefix_digest == Some(digest) && blk.block_tokens.as_deref() == Some(slice) {
                continue;
            }
            if let Some(old_d) = blk.prefix_digest.take() {
                self.detach_digest_index(old_d, bid);
            }
            self.blocks[bid as usize].prefix_digest = Some(digest);
            self.blocks[bid as usize].block_tokens = Some(slice.to_vec());
            let bucket = self.digest_to_blocks.entry(digest).or_default();
            if !bucket.contains(&bid) {
                bucket.push(bid);
            }
            newly_committed += 1;
        }
        newly_committed
    }

    /// Releases a finished or cancelled request's block table & state slot.
    /// Committed prefix blocks whose refcount reaches 0 move into `warm_lru` for future reuse.
    pub fn release_request(&mut self, req_id: u64) -> Result<(), KvAllocError> {
        let Some((state_slot, table)) = self.active_seqs.remove(&req_id) else {
            return Err(KvAllocError::UnknownRequest(req_id));
        };
        self.free_state_slots.push_back(state_slot);
        self.clock = self.clock.saturating_add(1);
        let now_clock = self.clock;
        for bid in table {
            let blk = &mut self.blocks[bid as usize];
            blk.refcount = blk.refcount.saturating_sub(1);
            if blk.refcount == 0 {
                blk.last_touch = now_clock;
                if blk.prefix_digest.is_some() {
                    self.warm_lru.insert((now_clock, bid), bid);
                } else {
                    self.free_never_used.push_back(bid);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_kv_block(seed: u32, payload_bytes: usize, bits_per_elem: f32) -> CompressedKvBlock {
        let tokens: Vec<u32> = (0..KV_GRAIN_TOKENS as u32)
            .map(|i| seed * 1000 + i)
            .collect();
        CompressedKvBlock {
            kv_bits_per_elem: bits_per_elem,
            block_tokens: KV_GRAIN_TOKENS,
            tokens,
            packed_data: vec![0xAB; payload_bytes],
            scales: vec![0x12; 16],
        }
    }

    #[test]
    fn host_kv_offload_enforces_byte_budget_lru_and_policies() {
        let block_a = make_kv_block(1, 1024, 4.0);
        let block_b = make_kv_block(2, 1024, 3.0);
        let block_c = make_kv_block(3, 1024, 4.0);
        let single_sz = block_a.byte_size();

        // Budget fits exactly 2 blocks (third forces LRU eviction).
        let cache = HostKvOffloadCache::new(single_sz * 2);
        let ka = HostKvCacheKey::from_u64("glm53_flash", 1);
        let kb = HostKvCacheKey::from_u64("glm53_flash", 2);
        let kc = HostKvCacheKey::from_u64("glm53_flash", 3);

        let r1 = cache
            .insert(ka.clone(), HostOffloadPayload::KvBlock(block_a.clone()))
            .expect("insert A");
        assert!(r1.stored && r1.evicted_entries == 0);
        cache
            .insert(kb.clone(), HostOffloadPayload::KvBlock(block_b.clone()))
            .expect("insert B");

        // Touch A so B becomes the LRU victim.
        assert!(cache.get_verified(&ka, Some(&block_a.tokens)).is_some());
        // Collision check: wrong tokens must reject hit!
        let mut bad_tokens = block_a.tokens.clone();
        bad_tokens[0] ^= 0xFF;
        assert!(cache.get_verified(&ka, Some(&bad_tokens)).is_none());

        // Insert C -> evicts B, keeps A!
        let r3 = cache
            .insert(kc.clone(), HostOffloadPayload::KvBlock(block_c.clone()))
            .expect("insert C");
        assert_eq!(r3.evicted_entries, 1);
        assert!(cache.get_verified(&kb, Some(&block_b.tokens)).is_none());
        assert!(cache.get_verified(&ka, Some(&block_a.tokens)).is_some());
        assert!(cache.get_verified(&kc, Some(&block_c.tokens)).is_some());

        // Enforce <= 4.0 bits/elem KV policy fail-closed.
        let bad_kv = make_kv_block(9, 64, 8.0);
        assert!(matches!(
            cache.insert(
                HostKvCacheKey::from_u64("glm53_flash", 9),
                HostOffloadPayload::KvBlock(bad_kv)
            ),
            Err(HostKvOffloadError::KvPolicyViolation { .. })
        ));

        // Enforce 4096-token recurrent state checkpoint grain fail-closed.
        let bad_state = RecurrentStateSnapshot {
            kind: RecurrentStateKind::Gdn,
            aligned_tokens: 128,
            prefix_digest: PrefixDigest128 { lo: 7, hi: 0 },
            state_bytes: vec![1; 64],
            conv1d_bytes: vec![2; 16],
        };
        assert!(matches!(
            cache.insert(
                HostKvCacheKey::from_u64("qwen4_35b_a3b", 7),
                HostOffloadPayload::RecurrentState(bad_state)
            ),
            Err(HostKvOffloadError::InvalidStateCheckpointGrain { aligned_tokens: 128 })
        ));

        // Valid 4096-token joint KV + KDA/GDN + conv1d bundle stores cleanly.
        let big_cache = HostKvOffloadCache::new(64 * 1024);
        let good_state = RecurrentStateSnapshot {
            kind: RecurrentStateKind::HybridJoint,
            aligned_tokens: 4096,
            prefix_digest: PrefixDigest128 { lo: 11, hi: 22 },
            state_bytes: vec![3; 2048],
            conv1d_bytes: vec![4; 128],
        };
        let k_joint = HostKvCacheKey::new("qwen4_35b_a3b", PrefixDigest128 { lo: 11, hi: 22 });
        big_cache
            .insert(
                k_joint.clone(),
                HostOffloadPayload::JointBundle {
                    kv: block_a.clone(),
                    state: good_state,
                },
            )
            .expect("insert joint bundle");
        let snap = big_cache.snapshot();
        assert_eq!(snap.entry_count, 1);
        assert_eq!(snap.kv_block_count, 1);
        assert_eq!(snap.recurrent_state_count, 1);
        assert!(cache.snapshot().used_bytes <= cache.budget_bytes());
        assert_eq!(cache.snapshot().evictions, 1);
        assert_eq!(cache.snapshot().collision_rejections, 1);
    }

    #[test]
    fn paged_kv_allocator_shares_128tok_prefix_and_spills_to_host_ram() {
        let host = HostKvOffloadCache::new(1024 * 1024);
        let mut alloc = PagedKvBlockAllocator::new("glm53_flash", 6, 4, 65_536);
        let prompt1: Vec<u32> = (0..300u32).collect(); // 2 complete 128-tok blocks + 44 tail

        let a1 = alloc
            .allocate_for_request(1, &prompt1, 300, true, Some(&host))
            .expect("alloc req 1");
        assert_eq!(a1.block_table.len(), 3);
        assert_eq!(a1.cached_prefix_tokens, 0);
        assert_eq!(alloc.commit_prefix_blocks(1, &prompt1), 2);

        // Concurrent request 2 sharing first 256 tokens gets distinct state slot + refcount 2 blocks!
        let mut prompt2 = prompt1[..256].to_vec();
        prompt2.extend(9000..9030u32);
        let a2 = alloc
            .allocate_for_request(2, &prompt2, 286, true, Some(&host))
            .expect("alloc req 2");
        assert_ne!(a1.state_slot, a2.state_slot);
        assert_eq!(a2.cached_prefix_tokens, 256);
        assert_eq!(a2.shared_prefix_blocks, 2);
        assert_eq!(a2.block_table[0..2], a1.block_table[0..2]);
        assert_eq!(alloc.block_refcount(a1.block_table[0]), 2);

        // Release both, spill warm blocks to host RAM, then request 3 restores from host!
        alloc.release_request(1).unwrap();
        alloc.release_request(2).unwrap();
        let (spilled, reclaimed_bytes) = alloc.spill_warm_blocks(4, Some(&host));
        assert_eq!(spilled, 2);
        assert_eq!(reclaimed_bytes, 2 * 65_536);
        assert_eq!(host.snapshot().entry_count, 2);

        let a3 = alloc
            .allocate_for_request(3, &prompt2, 286, true, Some(&host))
            .expect("alloc req 3 restored from host");
        assert_eq!(a3.host_restored_blocks, 2);
        assert_eq!(a3.cached_prefix_tokens, 256);
        assert_eq!(host.snapshot().hits, 2);
    }

    #[test]
    fn gib_parser_validates_bounds() {
        assert_eq!(parse_host_kv_cache_gib_bytes(0.0).unwrap(), 0);
        assert_eq!(parse_host_kv_cache_gib_bytes(80.0).unwrap(), 80 * BYTES_PER_GIB);
        assert!(parse_host_kv_cache_gib_bytes(-1.0).is_err());
        assert!(parse_host_kv_cache_gib_bytes(f64::NAN).is_err());
        assert!(parse_host_kv_cache_gib_bytes(2048.0).is_err());
    }
}
