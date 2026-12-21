// SPDX-License-Identifier: Apache-2.0
//! Host-RAM KV + Recurrent State LRU Offload Cache, Per-Request Paged 128-Token KV Allocator,
//! and NVMe L2 Zero-Conversion Prefix Store.
//!
//! Clean-room Apache-2.0, zero `unsafe`:
//! 1. [`HostKvOffloadCache`][]: Byte-budgeted (`--host-kv-cache-gib`, default `0` off, up to `1024` GiB)
//!    LRU store keyed by `(model_id, prefix_block_hash)` holding compressed `<= 4.0`-bit KV blocks
//!    AND `4,096`-token-aligned recurrent `KDA`/`GDN` + `conv1d` state snapshots, with exact token
//!    verification and atomic hit/miss/eviction metrics for `/metrics`, `/health`, and `/v1/engine/status`.
//! 2. [`PagedKvBlockAllocator`][]: Per-request physical 128-token (`KV_GRAIN_TOKENS`) paged KV block
//!    allocator with reference-counted prefix-hash block sharing, exact token equality verification,
//!    distinct per-request recurrent state slots, LRU reclamation of unreferenced warm blocks, and
//!    real raw device-native KV payload spill/restore hooks into [`HostKvOffloadCache`].
//! 3. [`NvmePrefixL2Store`][]: Zero-conversion NVMe L2 persistent prefix block store with `BZKV0001`
//!    binary framing, 128-bit model/topology fingerprint verification, pure-Rust IEEE CRC32 integrity
//!    checks, atomic temp-file + rename writes, LRU disk budget eviction, and fast lazy restart scan.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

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
    EmptyPayload,
    MissingBlockMetadata { block_id: u32 },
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
            Self::EmptyPayload => write!(f, "host KV offload rejected empty raw KV payload"),
            Self::MissingBlockMetadata { block_id } => write!(
                f,
                "physical KV block {block_id} is missing committed digest/token metadata for host spill"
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
    nvme_l2: Option<Arc<NvmePrefixL2Store>>,
}

impl fmt::Debug for HostKvOffloadCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostKvOffloadCache")
            .field("snapshot", &self.metrics.snapshot())
            .field("nvme_l2_enabled", &self.has_nvme_l2())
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
            nvme_l2: None,
        }
    }

    /// Attaches an optional NVMe L2 persistent prefix store as the cold spill/restore backing tier.
    pub fn with_nvme_l2(mut self, store: Option<Arc<NvmePrefixL2Store>>) -> Self {
        self.nvme_l2 = store.filter(|s| s.is_enabled());
        self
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

    pub fn has_nvme_l2(&self) -> bool {
        self.nvme_l2.as_ref().is_some_and(|s| s.is_enabled())
    }

    pub fn is_any_tier_enabled(&self) -> bool {
        self.is_enabled() || self.has_nvme_l2()
    }

    pub fn nvme_l2(&self) -> Option<&Arc<NvmePrefixL2Store>> {
        self.nvme_l2.as_ref()
    }

    pub fn nvme_l2_snapshot(&self) -> Option<NvmePrefixL2Snapshot> {
        self.nvme_l2.as_ref().map(|s| s.snapshot())
    }

    fn take_payload_raw_kv_bytes(payload: HostOffloadPayload) -> Option<Vec<u8>> {
        match payload {
            HostOffloadPayload::KvBlock(kv) | HostOffloadPayload::JointBundle { kv, .. }
                if !kv.packed_data.is_empty() =>
            {
                Some(kv.packed_data)
            }
            _ => None,
        }
    }

    fn spill_victims_to_nvme_l2(&self, victims: Vec<(PrefixDigest128, Vec<u8>)>) {
        let Some(ref store) = self.nvme_l2 else {
            return;
        };
        if !store.is_enabled() {
            return;
        }
        for (digest, bytes) in victims {
            if !bytes.is_empty() {
                let _ = store.put(digest, &bytes);
            }
        }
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
            drop(g);
            if let Some(ref store) = self.nvme_l2
                && store.is_enabled()
                && let Some(raw_bytes) = Self::take_payload_raw_kv_bytes(payload)
                && let Ok(out) = store.put(key.prefix_block_hash, &raw_bytes)
            {
                return Ok(HostInsertOutcome {
                    stored: out.stored,
                    replaced_existing: out.replaced_existing,
                    evicted_entries: out.evicted_entries,
                    evicted_bytes: out.evicted_bytes,
                    entry_bytes,
                });
            }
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
        let mut nvme_spills: Vec<(PrefixDigest128, Vec<u8>)> = Vec::new();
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
                if self.nvme_l2.is_some()
                    && let Some(raw_bytes) = Self::take_payload_raw_kv_bytes(victim.payload)
                {
                    nvme_spills.push((victim_key.prefix_block_hash, raw_bytes));
                }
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
        drop(g);

        if !nvme_spills.is_empty() {
            self.spill_victims_to_nvme_l2(nvme_spills);
        }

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
    /// Falls back to NVMe L2 on L1 miss when an enabled [`NvmePrefixL2Store`] is attached.
    pub fn get_verified(
        &self,
        key: &HostKvCacheKey,
        expected_kv_tokens: Option<&[u32]>,
    ) -> Option<HostOffloadPayload> {
        if !self.is_any_tier_enabled() {
            return None;
        }
        if self.is_enabled() {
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
            if matched {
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
                return Some(payload);
            }
            self.metrics.misses.fetch_add(1, Ordering::Relaxed);
        }

        // L1 missed (or L1 budget == 0); probe NVMe L2 backing store outside the L1 mutex.
        if let Some(ref store) = self.nvme_l2
            && store.is_enabled()
            && let Some(expected) = expected_kv_tokens
            && !expected.is_empty()
            && expected.len().is_multiple_of(KV_GRAIN_TOKENS)
            && let Ok(Some(raw_bytes)) = store.get(key.prefix_block_hash)
            && !raw_bytes.is_empty()
        {
            let payload = HostOffloadPayload::KvBlock(CompressedKvBlock {
                kv_bits_per_elem: MAX_HOST_OFFLOAD_KV_BITS_PER_ELEM,
                block_tokens: expected.len(),
                tokens: expected.to_vec(),
                packed_data: raw_bytes,
                scales: Vec::new(),
            });
            if self.is_enabled() {
                let _ = self.insert(key.clone(), payload.clone());
            }
            return Some(payload);
        }

        None
    }

    /// Spills raw device-native KV block bytes into host RAM under `key` with exact token verification.
    pub fn spill_block_bytes(
        &self,
        key: HostKvCacheKey,
        tokens: Vec<u32>,
        payload: Vec<u8>,
    ) -> Result<HostInsertOutcome, HostKvOffloadError> {
        if payload.is_empty() {
            self.metrics
                .policy_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(HostKvOffloadError::EmptyPayload);
        }
        let block_tokens = tokens.len();
        self.insert(
            key,
            HostOffloadPayload::KvBlock(CompressedKvBlock {
                kv_bits_per_elem: MAX_HOST_OFFLOAD_KV_BITS_PER_ELEM,
                block_tokens,
                tokens,
                packed_data: payload,
                scales: Vec::new(),
            }),
        )
    }

    /// Restores raw device-native KV block bytes for `key`, verifying exact token equality.
    /// Returns `None` on miss, token mismatch, or if the cached entry carries no raw KV bytes.
    pub fn restore_block_bytes(
        &self,
        key: &HostKvCacheKey,
        expected_tokens: &[u32],
    ) -> Option<Vec<u8>> {
        let payload = self.get_verified(key, Some(expected_tokens))?;
        let packed = match payload {
            HostOffloadPayload::KvBlock(kv) | HostOffloadPayload::JointBundle { kv, .. } => {
                kv.packed_data
            }
            HostOffloadPayload::RecurrentState(_) => return None,
        };
        if packed.is_empty() {
            return None;
        }
        Some(packed)
    }

    /// Evicts oldest LRU entries until at least `target_free_bytes` are freed (or cache is empty).
    /// Evicted cold KV blocks spill to the attached NVMe L2 store outside the L1 mutex.
    pub fn evict_bytes(&self, target_free_bytes: u64) -> (u64, u64) {
        let Ok(mut g) = self.inner.lock() else {
            return (0, 0);
        };
        let mut evicted_entries = 0u64;
        let mut evicted_bytes = 0u64;
        let mut nvme_spills: Vec<(PrefixDigest128, Vec<u8>)> = Vec::new();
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
                if self.nvme_l2.is_some()
                    && let Some(raw_bytes) = Self::take_payload_raw_kv_bytes(victim.payload)
                {
                    nvme_spills.push((victim_key.prefix_block_hash, raw_bytes));
                }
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
        drop(g);
        if !nvme_spills.is_empty() {
            self.spill_victims_to_nvme_l2(nvme_spills);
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
    InvalidBlockId(u32),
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
            Self::InvalidBlockId(id) => write!(f, "invalid physical KV block id {id}"),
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
    /// Raw device-native KV block bytes staged for host offload or restored from host RAM.
    raw_kv_bytes: Option<Vec<u8>>,
    /// Optional separate quantization scale bytes (empty when scales are inline in `raw_kv_bytes`).
    scales_bytes: Option<Vec<u8>>,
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
                raw_kv_bytes: None,
                scales_bytes: None,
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

    /// Attaches real device-native KV block bytes to a physical block so automatic LRU eviction
    /// (`spill_warm_blocks` / `pop_free_block`) offloads actual KV bytes instead of empty metadata.
    pub fn attach_block_bytes(
        &mut self,
        block_id: u32,
        payload: Vec<u8>,
    ) -> Result<(), KvAllocError> {
        let Some(blk) = self.blocks.get_mut(block_id as usize) else {
            return Err(KvAllocError::InvalidBlockId(block_id));
        };
        blk.raw_kv_bytes = if payload.is_empty() {
            None
        } else {
            Some(payload)
        };
        blk.scales_bytes = None;
        Ok(())
    }

    /// Returns the raw device-native KV block bytes currently attached to `block_id`, if present
    /// (including bytes restored from `HostKvOffloadCache` during `allocate_for_request`).
    pub fn block_bytes(&self, block_id: u32) -> Option<&[u8]> {
        self.blocks
            .get(block_id as usize)
            .and_then(|b| b.raw_kv_bytes.as_deref())
    }

    /// Spills real raw device-native KV bytes for committed physical block `block_id` into `host_cache`.
    pub fn spill_block_bytes(
        &mut self,
        block_id: u32,
        payload: Vec<u8>,
        host_cache: &HostKvOffloadCache,
    ) -> Result<HostInsertOutcome, HostKvOffloadError> {
        if payload.is_empty() {
            return Err(HostKvOffloadError::EmptyPayload);
        }
        let Some(blk) = self.blocks.get(block_id as usize) else {
            return Err(HostKvOffloadError::MissingBlockMetadata { block_id });
        };
        let (Some(digest), Some(tokens)) = (blk.prefix_digest, blk.block_tokens.as_ref()) else {
            return Err(HostKvOffloadError::MissingBlockMetadata { block_id });
        };
        if tokens.len() != KV_GRAIN_TOKENS {
            return Err(HostKvOffloadError::InvalidKvBlockGrain {
                block_tokens: tokens.len(),
            });
        }
        let scales = blk.scales_bytes.clone().unwrap_or_default();
        let entry = HostOffloadPayload::KvBlock(CompressedKvBlock {
            kv_bits_per_elem: MAX_HOST_OFFLOAD_KV_BITS_PER_ELEM,
            block_tokens: KV_GRAIN_TOKENS,
            tokens: tokens.clone(),
            packed_data: payload,
            scales,
        });
        let key = HostKvCacheKey::new(self.model_id.clone(), digest);
        let out = host_cache.insert(key, entry)?;
        if out.stored {
            self.total_host_spills += 1;
        }
        Ok(out)
    }

    /// Restores real raw device-native KV bytes for `(digest, expected_tokens)` from `host_cache`.
    pub fn restore_block_bytes(
        &self,
        digest: PrefixDigest128,
        expected_tokens: &[u32],
        host_cache: &HostKvOffloadCache,
    ) -> Option<Vec<u8>> {
        let key = HostKvCacheKey::new(self.model_id.clone(), digest);
        host_cache.restore_block_bytes(&key, expected_tokens)
    }

    fn spill_block_to_host(
        &mut self,
        block_id: u32,
        host_cache: Option<&HostKvOffloadCache>,
    ) {
        let Some(cache) = host_cache else {
            return;
        };
        if !cache.is_any_tier_enabled() {
            return;
        }
        let blk = &mut self.blocks[block_id as usize];
        let (Some(digest), Some(tokens)) = (blk.prefix_digest, blk.block_tokens.as_ref()) else {
            return;
        };
        if tokens.len() != KV_GRAIN_TOKENS {
            return;
        }
        let packed_data = blk.raw_kv_bytes.take().unwrap_or_default();
        let scales = blk.scales_bytes.take().unwrap_or_default();
        let payload = HostOffloadPayload::KvBlock(CompressedKvBlock {
            kv_bits_per_elem: MAX_HOST_OFFLOAD_KV_BITS_PER_ELEM,
            block_tokens: KV_GRAIN_TOKENS,
            tokens: tokens.clone(),
            packed_data,
            scales,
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
        self.blocks[id as usize].raw_kv_bytes = None;
        self.blocks[id as usize].scales_bytes = None;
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
            self.blocks[id as usize].raw_kv_bytes = None;
            self.blocks[id as usize].scales_bytes = None;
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

        type HostHitEntry = (PrefixDigest128, Vec<u32>, Option<Vec<u8>>, Option<Vec<u8>>);
        let mut matched_hbm: Vec<u32> = Vec::new();
        let mut matched_set: HashSet<u32> = HashSet::new();
        let mut host_hits: Vec<HostHitEntry> = Vec::new();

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
                    && cache.is_any_tier_enabled()
                    && let Some(restored) = cache.get_verified(
                        &HostKvCacheKey::new(self.model_id.clone(), digest),
                        Some(slice),
                    )
                {
                    let (raw_bytes, scales_bytes) = match restored {
                        HostOffloadPayload::KvBlock(kv)
                        | HostOffloadPayload::JointBundle { kv, .. } => (
                            if kv.packed_data.is_empty() {
                                None
                            } else {
                                Some(kv.packed_data)
                            },
                            if kv.scales.is_empty() {
                                None
                            } else {
                                Some(kv.scales)
                            },
                        ),
                        HostOffloadPayload::RecurrentState(_) => (None, None),
                    };
                    host_hits.push((digest, slice.to_vec(), raw_bytes, scales_bytes));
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
        for (digest, tok_slice, raw_bytes, scales_bytes) in host_hits {
            let bid = self
                .pop_free_block(host_cache, &matched_set)
                .expect("verified free_unpinned capacity");
            let blk = &mut self.blocks[bid as usize];
            blk.refcount = 1;
            blk.prefix_digest = Some(digest);
            blk.block_tokens = Some(tok_slice);
            blk.raw_kv_bytes = raw_bytes;
            blk.scales_bytes = scales_bytes;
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
            blk.raw_kv_bytes = None;
            blk.scales_bytes = None;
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

// ============================================================================
// NVMe L2 Zero-Conversion Persistent Prefix Store (`BZKV0001` + IEEE CRC32)
// ============================================================================

/// Magic header tagging raw device-native KV prefix blocks on NVMe L2 storage.
pub const NVME_PREFIX_MAGIC: [u8; 8] = *b"BZKV0001";

/// Fixed binary header size per NVMe L2 block file:
/// `8` (magic) + `16` (128-bit model/topology fingerprint) + `8` (LE payload length) + `4` (LE IEEE CRC32).
pub const NVME_PREFIX_HEADER_BYTES: usize = 36;

/// Compile-time 256-entry IEEE 802.3 CRC32 lookup table (polynomial `0xEDB8_8320`, zero external crates).
const CRC32_IEEE_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0usize;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Computes the standard IEEE 802.3 CRC32 checksum of `data`.
pub fn ieee_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        let idx = ((crc ^ (byte as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_IEEE_TABLE[idx];
    }
    !crc
}

/// Derives a deterministic 128-bit model + topology + KV-format fingerprint for NVMe L2 isolation.
pub fn compute_model_topology_fingerprint(
    model_id: &str,
    topology_tag: &str,
    kv_format_tag: &str,
) -> [u8; 16] {
    fn mix64(mut h: u64, bytes: &[u8], sep: u8) -> u64 {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h ^= sep as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        h
    }
    let lo = mix64(
        mix64(
            mix64(0xCBF2_9CE4_8422_2325, model_id.as_bytes(), 0x1F),
            topology_tag.as_bytes(),
            0x1E,
        ),
        kv_format_tag.as_bytes(),
        0x1D,
    );
    let hi = mix64(
        mix64(
            mix64(0x9E37_79B9_7F4A_7C15, kv_format_tag.as_bytes(), 0x2F),
            model_id.as_bytes(),
            0x2E,
        ),
        topology_tag.as_bytes(),
        0x2D,
    );
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&lo.to_le_bytes());
    out[8..16].copy_from_slice(&hi.to_le_bytes());
    out
}

/// Error returned by [`NvmePrefixL2Store`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NvmePrefixError {
    Io(String),
    EntryExceedsBudget { entry_bytes: u64, max_bytes: u64 },
    EmptyPayload,
    LockPoisoned,
}

impl fmt::Display for NvmePrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "NVMe L2 prefix store I/O error: {msg}"),
            Self::EntryExceedsBudget {
                entry_bytes,
                max_bytes,
            } => write!(
                f,
                "NVMe L2 prefix block ({entry_bytes} B) exceeds disk budget ({max_bytes} B)"
            ),
            Self::EmptyPayload => write!(f, "NVMe L2 prefix store rejected empty KV block payload"),
            Self::LockPoisoned => write!(f, "NVMe L2 prefix store mutex poisoned"),
        }
    }
}

impl std::error::Error for NvmePrefixError {}

/// Outcome returned by [`NvmePrefixL2Store::put`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvmeStoreOutcome {
    pub stored: bool,
    pub replaced_existing: bool,
    pub evicted_entries: u64,
    pub evicted_bytes: u64,
    pub file_bytes: u64,
    pub payload_bytes: u64,
}

/// JSON-serializable telemetry snapshot for [`NvmePrefixL2Store`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvmePrefixL2Snapshot {
    pub enabled: bool,
    pub max_bytes: u64,
    pub used_bytes: u64,
    pub entry_count: u64,
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    pub evictions: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub bytes_evicted: u64,
    pub corrupt_rejections: u64,
    pub fingerprint_mismatches: u64,
    pub warm_scanned_entries: u64,
}

/// Lock-free atomic metrics backing [`NvmePrefixL2Store`].
#[derive(Debug)]
pub struct NvmePrefixL2Metrics {
    pub max_bytes: AtomicU64,
    pub used_bytes: AtomicU64,
    pub entry_count: AtomicU64,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub writes: AtomicU64,
    pub evictions: AtomicU64,
    pub bytes_written: AtomicU64,
    pub bytes_read: AtomicU64,
    pub bytes_evicted: AtomicU64,
    pub corrupt_rejections: AtomicU64,
    pub fingerprint_mismatches: AtomicU64,
    pub warm_scanned_entries: AtomicU64,
}

impl NvmePrefixL2Metrics {
    fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes: AtomicU64::new(max_bytes),
            used_bytes: AtomicU64::new(0),
            entry_count: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            bytes_evicted: AtomicU64::new(0),
            corrupt_rejections: AtomicU64::new(0),
            fingerprint_mismatches: AtomicU64::new(0),
            warm_scanned_entries: AtomicU64::new(0),
        }
    }

    pub fn snapshot(&self) -> NvmePrefixL2Snapshot {
        let max_bytes = self.max_bytes.load(Ordering::Relaxed);
        NvmePrefixL2Snapshot {
            enabled: max_bytes > 0,
            max_bytes,
            used_bytes: self.used_bytes.load(Ordering::Relaxed),
            entry_count: self.entry_count.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            writes: self.writes.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            bytes_evicted: self.bytes_evicted.load(Ordering::Relaxed),
            corrupt_rejections: self.corrupt_rejections.load(Ordering::Relaxed),
            fingerprint_mismatches: self.fingerprint_mismatches.load(Ordering::Relaxed),
            warm_scanned_entries: self.warm_scanned_entries.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct NvmeEntryMeta {
    file_bytes: u64,
    stamp: u64,
}

struct NvmeL2Inner {
    max_bytes: u64,
    used_bytes: u64,
    clock: u64,
    entries: HashMap<PrefixDigest128, NvmeEntryMeta>,
    lru_order: BTreeMap<u64, PrefixDigest128>,
}

/// Zero-conversion NVMe L2 persistent prefix block store.
///
/// Each 128-token prefix block is stored verbatim in device-native KV byte layout under
/// `<prefix_disk_dir>/<hi_hex>_<lo_hex>.bzkv` with a 36-byte framing header:
/// - `[0..8]`   Magic `b"BZKV0001"`
/// - `[8..24]`  128-bit model/topology fingerprint (`[u8; 16]`)
/// - `[24..32]` Raw KV payload byte length (`u64` LE)
/// - `[32..36]` IEEE 802.3 CRC32 over raw KV payload (`u32` LE)
/// - `[36..]`   Raw device-native KV block bytes (zero format conversion)
#[derive(Clone)]
pub struct NvmePrefixL2Store {
    prefix_disk_dir: PathBuf,
    fingerprint: [u8; 16],
    inner: Arc<Mutex<NvmeL2Inner>>,
    metrics: Arc<NvmePrefixL2Metrics>,
    tmp_seq: Arc<AtomicU64>,
}

impl fmt::Debug for NvmePrefixL2Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvmePrefixL2Store")
            .field("prefix_disk_dir", &self.prefix_disk_dir)
            .field("snapshot", &self.metrics.snapshot())
            .finish()
    }
}

impl NvmePrefixL2Store {
    fn block_filename(digest: PrefixDigest128) -> String {
        format!("{:016x}_{:016x}.bzkv", digest.hi, digest.lo)
    }

    fn parse_block_filename(name: &str) -> Option<PrefixDigest128> {
        let stem = name.strip_suffix(".bzkv")?;
        let (hi_s, lo_s) = stem.split_once('_')?;
        if hi_s.len() != 16 || lo_s.len() != 16 {
            return None;
        }
        let hi = u64::from_str_radix(hi_s, 16).ok()?;
        let lo = u64::from_str_radix(lo_s, 16).ok()?;
        Some(PrefixDigest128 { lo, hi })
    }

    fn block_path(&self, digest: PrefixDigest128) -> PathBuf {
        self.prefix_disk_dir.join(Self::block_filename(digest))
    }

    fn temp_path(&self, digest: PrefixDigest128) -> PathBuf {
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        self.prefix_disk_dir.join(format!(
            "{:016x}_{:016x}.bzkv.tmp.{pid}.{seq}",
            digest.hi, digest.lo
        ))
    }

    fn sync_gauges(&self, g: &NvmeL2Inner) {
        self.metrics
            .used_bytes
            .store(g.used_bytes, Ordering::Relaxed);
        self.metrics
            .entry_count
            .store(g.entries.len() as u64, Ordering::Relaxed);
    }

    /// Opens (or initializes) an NVMe L2 prefix store at `prefix_disk_dir` with disk budget `max_bytes`.
    /// Performs a fast lazy directory scan of existing `.bzkv` files (metadata-only; no payload reads)
    /// so warm prefixes survive process restarts without startup latency spikes.
    pub fn open(
        prefix_disk_dir: impl Into<PathBuf>,
        fingerprint: [u8; 16],
        max_bytes: u64,
    ) -> Result<Self, NvmePrefixError> {
        let dir = prefix_disk_dir.into();
        let store = Self {
            prefix_disk_dir: dir.clone(),
            fingerprint,
            inner: Arc::new(Mutex::new(NvmeL2Inner {
                max_bytes,
                used_bytes: 0,
                clock: 0,
                entries: HashMap::new(),
                lru_order: BTreeMap::new(),
            })),
            metrics: Arc::new(NvmePrefixL2Metrics::new(max_bytes)),
            tmp_seq: Arc::new(AtomicU64::new(0)),
        };
        if max_bytes == 0 {
            return Ok(store);
        }

        fs::create_dir_all(&dir)
            .map_err(|e| NvmePrefixError::Io(format!("create_dir_all({}): {e}", dir.display())))?;

        // Fast lazy directory scan: collect (mtime_nanos, digest, file_bytes) without reading payloads.
        let mut discovered: Vec<(u128, PrefixDigest128, u64)> = Vec::new();
        let read_dir = fs::read_dir(&dir)
            .map_err(|e| NvmePrefixError::Io(format!("read_dir({}): {e}", dir.display())))?;
        for entry_res in read_dir {
            let Ok(entry) = entry_res else {
                continue;
            };
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let Some(digest) = Self::parse_block_filename(name_str) else {
                continue;
            };
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let file_bytes = meta.len();
            if file_bytes < NVME_PREFIX_HEADER_BYTES as u64 {
                continue;
            }
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            discovered.push((mtime_ns, digest, file_bytes));
        }

        // Order oldest mtime first so oldest warm entries sit at the head of `lru_order`.
        discovered.sort_by_key(|&(mtime_ns, digest, _)| (mtime_ns, digest.hi, digest.lo));

        let mut g = store
            .inner
            .lock()
            .map_err(|_| NvmePrefixError::LockPoisoned)?;
        let scanned_count = discovered.len() as u64;
        for (_, digest, file_bytes) in discovered {
            g.clock = g.clock.saturating_add(1);
            let stamp = g.clock;
            g.used_bytes = g.used_bytes.saturating_add(file_bytes);
            g.entries.insert(digest, NvmeEntryMeta { file_bytes, stamp });
            g.lru_order.insert(stamp, digest);
        }

        // Enforce `max_bytes` immediately if pre-existing warm files exceed the configured cap.
        let mut evicted_entries = 0u64;
        let mut evicted_bytes = 0u64;
        while g.used_bytes > g.max_bytes {
            let Some((&oldest_stamp, _)) = g.lru_order.iter().next() else {
                break;
            };
            let Some(victim) = g.lru_order.remove(&oldest_stamp) else {
                break;
            };
            if let Some(meta) = g.entries.remove(&victim) {
                g.used_bytes = g.used_bytes.saturating_sub(meta.file_bytes);
                let _ = fs::remove_file(store.block_path(victim));
                evicted_entries += 1;
                evicted_bytes = evicted_bytes.saturating_add(meta.file_bytes);
            }
        }

        store
            .metrics
            .warm_scanned_entries
            .store(scanned_count, Ordering::Relaxed);
        if evicted_entries > 0 {
            store
                .metrics
                .evictions
                .fetch_add(evicted_entries, Ordering::Relaxed);
            store
                .metrics
                .bytes_evicted
                .fetch_add(evicted_bytes, Ordering::Relaxed);
        }
        store.sync_gauges(&g);
        drop(g);
        Ok(store)
    }

    /// Creates a disabled (`max_bytes == 0`) NVMe L2 store that never performs disk I/O.
    pub fn disabled(prefix_disk_dir: impl Into<PathBuf>, fingerprint: [u8; 16]) -> Self {
        Self {
            prefix_disk_dir: prefix_disk_dir.into(),
            fingerprint,
            inner: Arc::new(Mutex::new(NvmeL2Inner {
                max_bytes: 0,
                used_bytes: 0,
                clock: 0,
                entries: HashMap::new(),
                lru_order: BTreeMap::new(),
            })),
            metrics: Arc::new(NvmePrefixL2Metrics::new(0)),
            tmp_seq: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.metrics.max_bytes.load(Ordering::Relaxed) > 0
    }

    pub fn max_bytes(&self) -> u64 {
        self.metrics.max_bytes.load(Ordering::Relaxed)
    }

    pub fn prefix_disk_dir(&self) -> &Path {
        &self.prefix_disk_dir
    }

    pub fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }

    pub fn snapshot(&self) -> NvmePrefixL2Snapshot {
        self.metrics.snapshot()
    }

    pub fn contains(&self, digest: PrefixDigest128) -> bool {
        if !self.is_enabled() {
            return false;
        }
        self.inner
            .lock()
            .map(|g| g.entries.contains_key(&digest))
            .unwrap_or(false)
    }

    /// Atomically writes raw device-native KV bytes for `digest` via temp-file + `rename`,
    /// evicting oldest LRU blocks on disk as needed to enforce `max_bytes`.
    pub fn put(
        &self,
        digest: PrefixDigest128,
        payload: &[u8],
    ) -> Result<NvmeStoreOutcome, NvmePrefixError> {
        if payload.is_empty() {
            return Err(NvmePrefixError::EmptyPayload);
        }
        let max_bytes = self.max_bytes();
        let payload_bytes = payload.len() as u64;
        let file_bytes = (NVME_PREFIX_HEADER_BYTES as u64).saturating_add(payload_bytes);
        if max_bytes == 0 {
            return Ok(NvmeStoreOutcome {
                stored: false,
                replaced_existing: false,
                evicted_entries: 0,
                evicted_bytes: 0,
                file_bytes,
                payload_bytes,
            });
        }
        if file_bytes > max_bytes {
            return Err(NvmePrefixError::EntryExceedsBudget {
                entry_bytes: file_bytes,
                max_bytes,
            });
        }

        // Encode 36-byte header + raw KV payload into temp file outside the mutex.
        let crc = ieee_crc32(payload);
        let mut header = [0u8; NVME_PREFIX_HEADER_BYTES];
        header[0..8].copy_from_slice(&NVME_PREFIX_MAGIC);
        header[8..24].copy_from_slice(&self.fingerprint);
        header[24..32].copy_from_slice(&payload_bytes.to_le_bytes());
        header[32..36].copy_from_slice(&crc.to_le_bytes());

        let tmp_path = self.temp_path(digest);
        let write_res = (|| -> std::io::Result<()> {
            let mut file = fs::File::create(&tmp_path)?;
            file.write_all(&header)?;
            file.write_all(payload)?;
            file.flush()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(NvmePrefixError::Io(format!(
                "write temp file {}: {err}",
                tmp_path.display()
            )));
        }

        let mut g = self
            .inner
            .lock()
            .map_err(|_| NvmePrefixError::LockPoisoned)?;

        let mut replaced_existing = false;
        let prev_entry = g.entries.remove(&digest);
        if let Some(prev) = prev_entry {
            replaced_existing = true;
            g.lru_order.remove(&prev.stamp);
            g.used_bytes = g.used_bytes.saturating_sub(prev.file_bytes);
        }

        let mut evicted_entries = 0u64;
        let mut evicted_bytes = 0u64;
        while g.used_bytes.saturating_add(file_bytes) > g.max_bytes {
            let Some((&oldest_stamp, _)) = g.lru_order.iter().next() else {
                break;
            };
            let Some(victim) = g.lru_order.remove(&oldest_stamp) else {
                break;
            };
            if let Some(meta) = g.entries.remove(&victim) {
                g.used_bytes = g.used_bytes.saturating_sub(meta.file_bytes);
                let _ = fs::remove_file(self.block_path(victim));
                evicted_entries += 1;
                evicted_bytes = evicted_bytes.saturating_add(meta.file_bytes);
            }
        }

        let final_path = self.block_path(digest);
        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            if let Some(prev) = prev_entry {
                g.used_bytes = g.used_bytes.saturating_add(prev.file_bytes);
                g.entries.insert(digest, prev);
                g.lru_order.insert(prev.stamp, digest);
            }
            if evicted_entries > 0 {
                self.metrics
                    .evictions
                    .fetch_add(evicted_entries, Ordering::Relaxed);
                self.metrics
                    .bytes_evicted
                    .fetch_add(evicted_bytes, Ordering::Relaxed);
            }
            self.sync_gauges(&g);
            return Err(NvmePrefixError::Io(format!(
                "atomic rename {} -> {}: {err}",
                tmp_path.display(),
                final_path.display()
            )));
        }

        g.clock = g.clock.saturating_add(1);
        let stamp = g.clock;
        g.used_bytes = g.used_bytes.saturating_add(file_bytes);
        g.entries.insert(digest, NvmeEntryMeta { file_bytes, stamp });
        g.lru_order.insert(stamp, digest);

        self.metrics.writes.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .bytes_written
            .fetch_add(file_bytes, Ordering::Relaxed);
        if evicted_entries > 0 {
            self.metrics
                .evictions
                .fetch_add(evicted_entries, Ordering::Relaxed);
            self.metrics
                .bytes_evicted
                .fetch_add(evicted_bytes, Ordering::Relaxed);
        }
        self.sync_gauges(&g);

        Ok(NvmeStoreOutcome {
            stored: true,
            replaced_existing,
            evicted_entries,
            evicted_bytes,
            file_bytes,
            payload_bytes,
        })
    }

    /// Loads raw device-native KV bytes for `digest`, enforcing header magic, 128-bit model/topology
    /// fingerprint equality, exact byte length, and IEEE CRC32 integrity before returning bytes.
    pub fn get(&self, digest: PrefixDigest128) -> Result<Option<Vec<u8>>, NvmePrefixError> {
        if !self.is_enabled() {
            return Ok(None);
        }
        let mut g = self
            .inner
            .lock()
            .map_err(|_| NvmePrefixError::LockPoisoned)?;
        if !g.entries.contains_key(&digest) {
            self.metrics.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }

        let path = self.block_path(digest);
        let raw = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if let Some(stale) = g.entries.remove(&digest) {
                    g.lru_order.remove(&stale.stamp);
                    g.used_bytes = g.used_bytes.saturating_sub(stale.file_bytes);
                    self.sync_gauges(&g);
                }
                self.metrics.misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            Err(e) => {
                return Err(NvmePrefixError::Io(format!(
                    "read {}: {e}",
                    path.display()
                )));
            }
        };

        if raw.len() < NVME_PREFIX_HEADER_BYTES || raw[0..8] != NVME_PREFIX_MAGIC {
            self.reject_corrupt_locked(&mut g, digest);
            return Ok(None);
        }
        if raw[8..24] != self.fingerprint {
            self.metrics
                .fingerprint_mismatches
                .fetch_add(1, Ordering::Relaxed);
            self.metrics.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }

        let declared_len = u64::from_le_bytes(raw[24..32].try_into().expect("8-byte length slice"));
        let declared_crc = u32::from_le_bytes(raw[32..36].try_into().expect("4-byte crc32 slice"));
        let payload = &raw[NVME_PREFIX_HEADER_BYTES..];
        if payload.len() as u64 != declared_len || ieee_crc32(payload) != declared_crc {
            self.reject_corrupt_locked(&mut g, digest);
            return Ok(None);
        }

        // Refresh LRU stamp on valid hit.
        g.clock = g.clock.saturating_add(1);
        let new_stamp = g.clock;
        if let Some(meta) = g.entries.get_mut(&digest) {
            let old_stamp = meta.stamp;
            meta.stamp = new_stamp;
            g.lru_order.remove(&old_stamp);
            g.lru_order.insert(new_stamp, digest);
        }

        self.metrics.hits.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .bytes_read
            .fetch_add(payload.len() as u64, Ordering::Relaxed);
        Ok(Some(payload.to_vec()))
    }

    fn reject_corrupt_locked(&self, g: &mut NvmeL2Inner, digest: PrefixDigest128) {
        if let Some(bad) = g.entries.remove(&digest) {
            g.lru_order.remove(&bad.stamp);
            g.used_bytes = g.used_bytes.saturating_sub(bad.file_bytes);
            self.sync_gauges(g);
        }
        self.metrics
            .corrupt_rejections
            .fetch_add(1, Ordering::Relaxed);
        self.metrics.misses.fetch_add(1, Ordering::Relaxed);
    }

    /// Removes `digest` from the index and deletes its `.bzkv` file if present on disk.
    pub fn remove(&self, digest: PrefixDigest128) -> bool {
        let Ok(mut g) = self.inner.lock() else {
            return false;
        };
        let Some(removed) = g.entries.remove(&digest) else {
            return false;
        };
        g.lru_order.remove(&removed.stamp);
        g.used_bytes = g.used_bytes.saturating_sub(removed.file_bytes);
        let _ = fs::remove_file(self.block_path(digest));
        self.sync_gauges(&g);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let base = std::env::var_os("BANZ_TEST_TMP_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let path = base.join(format!(
                "banz_nvme_l2_{label}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create test temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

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
    fn ieee_crc32_matches_standard_vector() {
        assert_eq!(ieee_crc32(b""), 0x0000_0000);
        assert_eq!(ieee_crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn real_kv_payload_spill_and_restore_roundtrip() {
        let host = HostKvOffloadCache::new(4 * 1024 * 1024);
        let mut alloc = PagedKvBlockAllocator::new("glm53_flash", 8, 4, 65_536);
        let prompt: Vec<u32> = (100..400u32).collect(); // 2 full 128-tok blocks + 44 tail
        let digests = compute_rolling_block_hashes(&prompt);
        assert_eq!(digests.len(), 2);

        let a1 = alloc
            .allocate_for_request(1, &prompt, 300, true, Some(&host))
            .expect("alloc req 1");
        assert_eq!(alloc.commit_prefix_blocks(1, &prompt), 2);

        // Distinct non-zero device-native KV payloads for block 0 and block 1.
        let kv0: Vec<u8> = (0..4096usize).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let kv1: Vec<u8> = (0..4096usize).map(|i| ((i * 73 + 29) & 0xFF) as u8).collect();

        // Explicit `spill_block_bytes` + `restore_block_bytes` round-trip.
        let out0 = alloc
            .spill_block_bytes(a1.block_table[0], kv0.clone(), &host)
            .expect("explicit spill block 0");
        assert!(out0.stored);
        let got0 = alloc
            .restore_block_bytes(digests[0], &prompt[0..KV_GRAIN_TOKENS], &host)
            .expect("restore block 0 bytes");
        assert_eq!(got0, kv0);

        // Empty payload must be rejected fail-closed.
        assert!(matches!(
            alloc.spill_block_bytes(a1.block_table[0], Vec::new(), &host),
            Err(HostKvOffloadError::EmptyPayload)
        ));

        // Attach real payloads to both physical blocks and test automatic warm-LRU spill -> restore!
        alloc.attach_block_bytes(a1.block_table[0], kv0.clone()).unwrap();
        alloc.attach_block_bytes(a1.block_table[1], kv1.clone()).unwrap();
        alloc.release_request(1).unwrap();

        let (spilled, _) = alloc.spill_warm_blocks(4, Some(&host));
        assert_eq!(spilled, 2);

        // Request 2 restores BOTH blocks from host RAM with exact raw device-native bytes preserved!
        let a2 = alloc
            .allocate_for_request(2, &prompt, 300, true, Some(&host))
            .expect("alloc req 2 restored from host");
        assert_eq!(a2.host_restored_blocks, 2);
        assert_eq!(alloc.block_bytes(a2.block_table[0]), Some(kv0.as_slice()));
        assert_eq!(alloc.block_bytes(a2.block_table[1]), Some(kv1.as_slice()));

        // Direct `HostKvOffloadCache::spill_block_bytes` / `restore_block_bytes` API check.
        let direct_key = HostKvCacheKey::from_u64("dsv41_1214", 0xDEAD_BEEF);
        let direct_toks: Vec<u32> = (500..500 + KV_GRAIN_TOKENS as u32).collect();
        let direct_payload: Vec<u8> = (0..2048usize).map(|i| ((i ^ 0x5A) & 0xFF) as u8).collect();
        host.spill_block_bytes(direct_key.clone(), direct_toks.clone(), direct_payload.clone())
            .expect("direct spill");
        assert_eq!(
            host.restore_block_bytes(&direct_key, &direct_toks),
            Some(direct_payload)
        );
        let mut wrong_toks = direct_toks;
        wrong_toks[7] ^= 1;
        assert_eq!(host.restore_block_bytes(&direct_key, &wrong_toks), None);
    }

    #[test]
    fn nvme_l2_prefix_store_persists_across_reopen() {
        let dir = TempTestDir::new("persist");
        let fp = compute_model_topology_fingerprint("glm53_flash", "tp4_roce", "int4_fwht");
        let d0 = PrefixDigest128 { lo: 0x1111, hi: 0xAAAA };
        let d1 = PrefixDigest128 { lo: 0x2222, hi: 0xBBBB };
        let raw0: Vec<u8> = (0..8192usize).map(|i| ((i * 19 + 3) & 0xFF) as u8).collect();
        let raw1: Vec<u8> = (0..8192usize).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();

        {
            let store = NvmePrefixL2Store::open(dir.path(), fp, 1024 * 1024).expect("open store");
            let o0 = store.put(d0, &raw0).expect("put d0");
            let o1 = store.put(d1, &raw1).expect("put d1");
            assert!(o0.stored && o1.stored);
            assert_eq!(store.snapshot().entry_count, 2);
            assert_eq!(store.snapshot().writes, 2);

            // Verify raw BZKV0001 binary framing header on disk.
            let disk_bytes = fs::read(dir.path().join(format!("{:016x}_{:016x}.bzkv", d0.hi, d0.lo)))
                .expect("read disk block");
            assert_eq!(&disk_bytes[0..8], &NVME_PREFIX_MAGIC);
            assert_eq!(&disk_bytes[8..24], &fp);
            assert_eq!(&disk_bytes[NVME_PREFIX_HEADER_BYTES..], raw0.as_slice());
        }

        // Re-open same directory: warm blocks discovered via lazy scan and verified bit-for-bit.
        let reopened = NvmePrefixL2Store::open(dir.path(), fp, 1024 * 1024).expect("reopen store");
        let snap = reopened.snapshot();
        assert_eq!(snap.warm_scanned_entries, 2);
        assert_eq!(snap.entry_count, 2);
        assert_eq!(reopened.get(d0).expect("get d0"), Some(raw0));
        assert_eq!(reopened.get(d1).expect("get d1"), Some(raw1));
        assert_eq!(reopened.snapshot().hits, 2);
        assert_eq!(reopened.snapshot().corrupt_rejections, 0);
    }

    #[test]
    fn nvme_l2_prefix_store_rejects_crc32_corruption() {
        let dir = TempTestDir::new("crc_corrupt");
        let fp = compute_model_topology_fingerprint("qwen4_35b_a3b", "tp1", "int4_swz");
        let d_flip = PrefixDigest128 { lo: 0x0001, hi: 0x0002 };
        let d_trunc = PrefixDigest128 { lo: 0x0003, hi: 0x0004 };
        let payload: Vec<u8> = (0..1024usize).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();

        let store = NvmePrefixL2Store::open(dir.path(), fp, 1024 * 1024).expect("open store");
        store.put(d_flip, &payload).expect("put d_flip");
        store.put(d_trunc, &payload).expect("put d_trunc");

        // Flip 1 bit inside raw payload of `d_flip`.
        let flip_path = dir.path().join(format!("{:016x}_{:016x}.bzkv", d_flip.hi, d_flip.lo));
        let mut bytes = fs::read(&flip_path).expect("read flip block");
        bytes[NVME_PREFIX_HEADER_BYTES + 123] ^= 0x01;
        fs::write(&flip_path, &bytes).expect("write corrupted block");

        // Truncate `d_trunc` by 17 bytes.
        let trunc_path = dir.path().join(format!("{:016x}_{:016x}.bzkv", d_trunc.hi, d_trunc.lo));
        let mut tbytes = fs::read(&trunc_path).expect("read trunc block");
        tbytes.truncate(tbytes.len() - 17);
        fs::write(&trunc_path, &tbytes).expect("write truncated block");

        assert_eq!(store.get(d_flip).expect("get d_flip"), None);
        assert_eq!(store.get(d_trunc).expect("get d_trunc"), None);
        let snap = store.snapshot();
        assert_eq!(snap.corrupt_rejections, 2);
        assert_eq!(snap.misses, 2);
        assert_eq!(snap.entry_count, 0);
        assert_eq!(snap.used_bytes, 0);
    }

    #[test]
    fn nvme_l2_prefix_store_rejects_fingerprint_mismatch() {
        let dir = TempTestDir::new("fp_mismatch");
        let fp_a = compute_model_topology_fingerprint("dsv41_1214", "ep4", "fp4_kv");
        let fp_b = compute_model_topology_fingerprint("dsv41_1214", "ep8", "fp4_kv");
        assert_ne!(fp_a, fp_b);

        let digest = PrefixDigest128 { lo: 0xFACE, hi: 0xCAFE };
        let payload = vec![0x7Eu8; 2048];

        let store_a = NvmePrefixL2Store::open(dir.path(), fp_a, 1024 * 1024).expect("open A");
        store_a.put(digest, &payload).expect("put under fp_a");

        // Re-open same directory under a different topology fingerprint: must reject cleanly!
        let store_b = NvmePrefixL2Store::open(dir.path(), fp_b, 1024 * 1024).expect("open B");
        assert_eq!(store_b.get(digest).expect("get under fp_b"), None);
        let snap_b = store_b.snapshot();
        assert_eq!(snap_b.fingerprint_mismatches, 1);
        assert_eq!(snap_b.corrupt_rejections, 0);
        assert_eq!(snap_b.misses, 1);

        // Original fingerprint store can still read the untouched file cleanly.
        assert_eq!(store_a.get(digest).expect("get under fp_a"), Some(payload));
    }

    #[test]
    fn nvme_l2_prefix_store_enforces_lru_disk_budget_eviction() {
        let dir = TempTestDir::new("lru_evict");
        let fp = compute_model_topology_fingerprint("glm53_flash", "tp4", "int4_fwht");
        let payload_len = 512usize;
        let single_file_bytes = (NVME_PREFIX_HEADER_BYTES + payload_len) as u64;

        // Disk budget holds exactly 2 blocks; third write must evict the LRU victim from disk!
        let store = NvmePrefixL2Store::open(dir.path(), fp, single_file_bytes * 2).expect("open");
        let da = PrefixDigest128 { lo: 1, hi: 10 };
        let db = PrefixDigest128 { lo: 2, hi: 20 };
        let dc = PrefixDigest128 { lo: 3, hi: 30 };
        let pa = vec![0x11u8; payload_len];
        let pb = vec![0x22u8; payload_len];
        let pc = vec![0x33u8; payload_len];

        store.put(da, &pa).expect("put A");
        store.put(db, &pb).expect("put B");
        // Touch A so B becomes oldest LRU victim.
        assert_eq!(store.get(da).expect("touch A"), Some(pa.clone()));

        let out_c = store.put(dc, &pc).expect("put C");
        assert!(out_c.stored);
        assert_eq!(out_c.evicted_entries, 1);
        assert_eq!(out_c.evicted_bytes, single_file_bytes);

        // B is evicted from both index and disk; A and C remain readable.
        assert!(!store.contains(db));
        assert!(!dir.path().join(format!("{:016x}_{:016x}.bzkv", db.hi, db.lo)).exists());
        assert_eq!(store.get(db).expect("get evicted B"), None);
        assert_eq!(store.get(da).expect("get A"), Some(pa));
        assert_eq!(store.get(dc).expect("get C"), Some(pc));

        let snap = store.snapshot();
        assert!(snap.used_bytes <= snap.max_bytes);
        assert_eq!(snap.entry_count, 2);
        assert_eq!(snap.evictions, 1);

        // Oversized payload exceeding `max_bytes` fails closed.
        let huge = vec![0x99u8; (single_file_bytes * 3) as usize];
        assert!(matches!(
            store.put(PrefixDigest128 { lo: 99, hi: 99 }, &huge),
            Err(NvmePrefixError::EntryExceedsBudget { .. })
        ));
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

    #[test]
    fn host_kv_offload_spills_evicted_blocks_to_nvme_l2_and_reloads_with_integrity_check() {
        let dir = TempTestDir::new("l1_l2_roundtrip");
        let fp = compute_model_topology_fingerprint("deepseek_v4.1_flash_1214", "tp4_rank0", "mla");
        let store = Arc::new(
            NvmePrefixL2Store::open(dir.path(), fp, 64 * 1024).expect("open nvme l2 store"),
        );

        // L1 budget fits 1 block (tokens=512B + packed=2048B = 2560B), so inserting a second
        // block evicts the first block cleanly into NVMe L2.
        let l1 = HostKvOffloadCache::new(3_000).with_nvme_l2(Some(Arc::clone(&store)));
        assert!(l1.has_nvme_l2());

        let blk_a = make_kv_block(1, 2048, 4.0);
        let blk_b = make_kv_block(2, 2048, 4.0);
        let digest_a = PrefixDigest128 { lo: 0x1111, hi: 0xaaaa };
        let digest_b = PrefixDigest128 { lo: 0x2222, hi: 0xbbbb };
        let key_a = HostKvCacheKey::new("deepseek_v4.1_flash_1214", digest_a);
        let key_b = HostKvCacheKey::new("deepseek_v4.1_flash_1214", digest_b);

        l1.spill_block_bytes(key_a.clone(), blk_a.tokens.clone(), blk_a.packed_data.clone())
            .expect("insert blk_a into L1");
        assert_eq!(store.snapshot().writes, 0);

        let out_b = l1
            .spill_block_bytes(key_b.clone(), blk_b.tokens.clone(), blk_b.packed_data.clone())
            .expect("insert blk_b evicting blk_a to NVMe L2");
        assert_eq!(out_b.evicted_entries, 1);
        assert_eq!(store.snapshot().writes, 1);
        assert!(store.contains(digest_a));
        assert!(store.snapshot().used_bytes >= 2048);

        // Reload blk_a: misses L1, hits NVMe L2 with verified framing + CRC32, returns exact bytes.
        let restored_a = l1
            .restore_block_bytes(&key_a, &blk_a.tokens)
            .expect("restore blk_a from NVMe L2");
        assert_eq!(restored_a, blk_a.packed_data);
        assert_eq!(store.snapshot().hits, 1);
        // Promoting blk_a back into L1 evicted blk_b to NVMe L2.
        assert!(store.contains(digest_b));
        assert_eq!(store.snapshot().writes, 2);

        // Corrupt blk_b on disk (flip a payload byte) and verify fail-closed CRC32 rejection!
        let bad_path = dir
            .path()
            .join(format!("{:016x}_{:016x}.bzkv", digest_b.hi, digest_b.lo));
        let mut raw = fs::read(&bad_path).expect("read spilled bzkv file");
        let last = raw.len() - 1;
        raw[last] ^= 0x5A;
        fs::write(&bad_path, &raw).expect("corrupt bzkv file");

        assert!(l1.restore_block_bytes(&key_b, &blk_b.tokens).is_none());
        let snap = store.snapshot();
        assert_eq!(snap.corrupt_rejections, 1);
        assert!(snap.misses >= 1);

        // L2-only mode (host_kv_cache_gib == 0) spills & reloads directly through PagedKvBlockAllocator.
        let l2_only = HostKvOffloadCache::new(0).with_nvme_l2(Some(Arc::clone(&store)));
        assert!(!l2_only.is_enabled());
        assert!(l2_only.is_any_tier_enabled());
        let mut alloc = PagedKvBlockAllocator::new("deepseek_v4.1_flash_1214", 4, 2, 65_536);
        let prompt: Vec<u32> = (5000..5200u32).collect();
        let a1 = alloc
            .allocate_for_request(1, &prompt, 200, true, Some(&l2_only))
            .expect("alloc req 1");
        assert_eq!(alloc.commit_prefix_blocks(1, &prompt), 1);
        let raw_kv: Vec<u8> = (0..1024usize).map(|i| (i.wrapping_mul(17) & 0xFF) as u8).collect();
        alloc
            .attach_block_bytes(a1.block_table[0], raw_kv.clone())
            .expect("attach raw kv bytes");
        alloc.release_request(1).unwrap();

        let (spilled, _) = alloc.spill_warm_blocks(4, Some(&l2_only));
        assert_eq!(spilled, 1);
        let a2 = alloc
            .allocate_for_request(2, &prompt, 200, true, Some(&l2_only))
            .expect("alloc req 2 restored from NVMe L2");
        assert_eq!(a2.host_restored_blocks, 1);
        assert_eq!(alloc.block_bytes(a2.block_table[0]), Some(raw_kv.as_slice()));
        assert!(store.snapshot().hits >= 2);
    }
}
