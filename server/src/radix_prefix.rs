// SPDX-License-Identifier: Apache-2.0
//! Bounded, clean-room, iterative compressed-edge Radix Prefix Tree (`P6-18`, `P6-23`).
//!
//! Provides exact token-by-token longest-prefix matching (zero hash-collision false hits)
//! returning `(checkpoint_id, matched_tokens, slot_affinity)` for multi-turn follow-ups at
//! any context length (including `> 4K`, `128K`, `512K`, `1M+`) and with speculative decoding
//! (`DFlash2` / `MTP` / `PromptLookup`) enabled.
//!
//! Design properties:
//! - Strictly iterative arena layout (`Vec<Option<RadixNode>>`): never overflows the call stack
//!   even on 1M-token prompts.
//! - Zero `unsafe`, zero extra crate dependencies beyond `std` and `serde`.
//! - Bounded by both `max_entries` and `max_bytes` with LRU eviction returning evicted
//!   `checkpoint_id` values so callers emit NDJSON v2 `{"cmd":"evict_slot","checkpoint_id":N}`.
//! - Active-request pinning (`pin` / `unpin`) prevents evicting a checkpoint currently referenced
//!   by an in-flight request.
//! - Idle-session DDR offload collector (`collect_idle_checkpoints`, `P6-23`) marks stale
//!   unpinned HBM checkpoints as offloaded and returns candidates for `evict_idle_slot`.
//! - Honest cache accounting: tree lookups are strictly **hints** to the runner; HTTP `usage`
//!   `cached_tokens` MUST stay `0` unless the runner confirms actual prefill skip.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Default maximum cached radix checkpoint entries when unspecified.
pub const DEFAULT_RADIX_MAX_ENTRIES: usize = 512;

/// Default maximum tracked KV + recurrent checkpoint bytes (`4 GiB`).
pub const DEFAULT_RADIX_MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Metadata stored at a radix node that owns a live runner prefix checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RadixCheckpointMeta {
    pub checkpoint_id: u64,
    pub depth_tokens: usize,
    pub slot_affinity: Option<usize>,
    pub estimated_bytes: u64,
    pub session_id: u64,
    pub last_used_seq: u64,
    pub last_used_ms: u64,
    pub offloaded_to_ddr: bool,
    pub spec_compatible: bool,
    pub dsa_kpool_saved: bool,
    pub pin_count: u32,
    /// Concurrent active swarm slots sharing this read-only prefix checkpoint.
    #[serde(default)]
    pub shared_slot_pins: u32,
}

/// Result returned by [`RadixPrefixTree::lookup_longest_prefix`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RadixPrefixMatch {
    pub checkpoint_id: u64,
    pub matched_tokens: usize,
    pub slot_affinity: Option<usize>,
    pub offloaded_to_ddr: bool,
    pub spec_compatible: bool,
    pub dsa_kpool_saved: bool,
}

/// Checkpoint descriptor evicted during LRU insertion enforcement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvictedCheckpoint {
    pub checkpoint_id: u64,
    pub slot_affinity: Option<usize>,
    pub bytes_freed: u64,
    pub was_offloaded: bool,
}

/// Checkpoint candidate selected for host-DDR idle offload (`P6-23`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleOffloadCandidate {
    pub checkpoint_id: u64,
    pub slot_affinity: Option<usize>,
    pub estimated_bytes: u64,
    pub idle_ms: u64,
}

/// Input parameters for [`RadixPrefixTree::insert`].
#[derive(Debug, Clone)]
pub struct RadixInsertRequest<'a> {
    pub tokens: &'a [u32],
    /// Optional runner-assigned checkpoint ID (`None` allocates a fresh monotonic ID).
    pub checkpoint_id: Option<u64>,
    pub slot_affinity: Option<usize>,
    pub estimated_bytes: u64,
    pub session_id: u64,
    pub now_ms: u64,
    pub spec_compatible: bool,
    pub dsa_kpool_saved: bool,
}

/// Result returned by [`RadixPrefixTree::insert`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadixInsertResult {
    /// Assigned checkpoint ID (`None` if `tokens` was empty or cache is disabled / full of pins).
    pub checkpoint_id: Option<u64>,
    /// Replaced checkpoint ID if an existing checkpoint at the exact same token path was overwritten.
    pub replaced_checkpoint_id: Option<u64>,
    /// LRU-evicted checkpoints that callers should forward to the runner via `evict_slot`.
    pub evicted: Vec<EvictedCheckpoint>,
}

/// Serializable telemetry snapshot exposed via `/v1/engine/status`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RadixPrefixStats {
    pub entries: usize,
    pub live_hbm_entries: usize,
    pub offloaded_ddr_entries: usize,
    pub node_count: usize,
    pub total_bytes: u64,
    pub max_entries: usize,
    pub max_bytes: u64,
    pub lookups: u64,
    pub hits: u64,
    pub matched_tokens_total: u64,
    pub evictions: u64,
    pub idle_offloads: u64,
    /// Cumulative concurrent shared-prefix swarm hits (2+ active slots sharing a prefix node).
    #[serde(default)]
    pub swarm_shared_hits: u64,
    /// Current number of radix prefix nodes pinned concurrently by 2+ active swarm slots.
    #[serde(default)]
    pub active_shared_prefix_nodes: usize,
    /// Total active concurrent slot pins currently held across shared prefix nodes.
    #[serde(default)]
    pub active_shared_slot_pins: u64,
}

#[derive(Debug, Clone)]
struct RadixNode {
    parent: Option<usize>,
    /// Compressed edge label leading from `parent` to this node (empty on root `0`).
    edge_tokens: Vec<u32>,
    /// Child arena indices keyed by the first token of each child's `edge_tokens`.
    children: HashMap<u32, usize>,
    checkpoint: Option<RadixCheckpointMeta>,
}

/// Arena-backed compressed-edge Radix Prefix Tree with exact token matching and LRU eviction.
#[derive(Debug)]
pub struct RadixPrefixTree {
    nodes: Vec<Option<RadixNode>>,
    free_list: Vec<usize>,
    /// Direct map `checkpoint_id -> node arena index` for O(1) pin/unpin/remove.
    checkpoint_index: HashMap<u64, usize>,
    /// O(log N) LRU index of strictly unpinned (`pin_count == 0`) checkpoints ordered by
    /// `(last_used_seq, checkpoint_id)` (`P2-8`).
    lru_unpinned: BTreeSet<(u64, u64)>,
    /// Active concurrent swarm slot IDs pinning each shared prefix checkpoint (`checkpoint_id -> {slot_id}`).
    shared_slot_pins: HashMap<u64, BTreeSet<usize>>,
    /// Runner subprocess restart generation this tree's checkpoint IDs belong to (`P1-2`).
    generation: u64,
    max_entries: usize,
    max_bytes: u64,
    total_bytes: u64,
    next_checkpoint_id: u64,
    lru_seq: u64,
    lookups: u64,
    hits: u64,
    matched_tokens_total: u64,
    evictions: u64,
    idle_offloads: u64,
    swarm_shared_hits: u64,
}

impl Default for RadixPrefixTree {
    fn default() -> Self {
        Self::new(DEFAULT_RADIX_MAX_ENTRIES, DEFAULT_RADIX_MAX_BYTES)
    }
}

impl RadixPrefixTree {
    /// Creates an empty bounded radix tree (`max_entries == 0` disables caching safely).
    pub fn new(max_entries: usize, max_bytes: u64) -> Self {
        let root = RadixNode {
            parent: None,
            edge_tokens: Vec::new(),
            children: HashMap::new(),
            checkpoint: None,
        };
        Self {
            nodes: vec![Some(root)],
            free_list: Vec::new(),
            checkpoint_index: HashMap::new(),
            lru_unpinned: BTreeSet::new(),
            shared_slot_pins: HashMap::new(),
            generation: 0,
            max_entries,
            max_bytes,
            total_bytes: 0,
            next_checkpoint_id: 1,
            lru_seq: 0,
            lookups: 0,
            hits: 0,
            matched_tokens_total: 0,
            evictions: 0,
            idle_offloads: 0,
            swarm_shared_hits: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.checkpoint_index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.checkpoint_index.is_empty()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Returns the active runner restart generation fenced inside this tree (`P1-2`).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Monotonically advances the tree to `generation` (`P1-2` / Audit #38b NIT 1).
    /// - If `generation > self.generation`: clears stale entries and advances `self.generation`, returning `true`.
    /// - If `generation == self.generation`: keeps current entries, returning `true`.
    /// - If `generation < self.generation`: refuses rollback without touching newer entries, returning `false`.
    pub fn sync_generation(&mut self, generation: u64) -> bool {
        if generation > self.generation {
            self.clear();
            self.generation = generation;
            true
        } else {
            generation == self.generation
        }
    }

    /// Returns `true` iff `checkpoint_id` is currently indexed in this tree under `generation` (`P2-N2`).
    pub fn contains_checkpoint_for_gen(&self, checkpoint_id: u64, generation: u64) -> bool {
        self.generation == generation && self.checkpoint_index.contains_key(&checkpoint_id)
    }

    pub fn stats(&self) -> RadixPrefixStats {
        let mut live_hbm = 0usize;
        let mut offloaded = 0usize;
        let mut active_shared_nodes = 0usize;
        let mut active_shared_pins = 0u64;
        for &node_idx in self.checkpoint_index.values() {
            if let Some(Some(node)) = self.nodes.get(node_idx)
                && let Some(ref ck) = node.checkpoint
            {
                if ck.offloaded_to_ddr {
                    offloaded += 1;
                } else {
                    live_hbm += 1;
                }
                if ck.shared_slot_pins > 0 {
                    active_shared_pins =
                        active_shared_pins.saturating_add(u64::from(ck.shared_slot_pins));
                    if ck.shared_slot_pins >= 2 {
                        active_shared_nodes += 1;
                    }
                }
            }
        }
        let node_count = self.nodes.len().saturating_sub(self.free_list.len());
        RadixPrefixStats {
            entries: self.checkpoint_index.len(),
            live_hbm_entries: live_hbm,
            offloaded_ddr_entries: offloaded,
            node_count,
            total_bytes: self.total_bytes,
            max_entries: self.max_entries,
            max_bytes: self.max_bytes,
            lookups: self.lookups,
            hits: self.hits,
            matched_tokens_total: self.matched_tokens_total,
            evictions: self.evictions,
            idle_offloads: self.idle_offloads,
            swarm_shared_hits: self.swarm_shared_hits,
            active_shared_prefix_nodes: active_shared_nodes,
            active_shared_slot_pins: active_shared_pins,
        }
    }

    /// Finds the longest exact prefix checkpoint matching `tokens` with `matched_tokens <= max_match_tokens`.
    ///
    /// Pass `max_match_tokens = tokens.len().saturating_sub(1)` for strict prefix matching so at
    /// least 1 prompt token remains to feed into generation sampling.
    pub fn lookup_longest_prefix_bounded(
        &mut self,
        tokens: &[u32],
        max_match_tokens: usize,
        now_ms: u64,
    ) -> Option<RadixPrefixMatch> {
        self.lookups += 1;
        if tokens.is_empty() || max_match_tokens == 0 || self.checkpoint_index.is_empty() {
            return None;
        }
        let limit = tokens.len().min(max_match_tokens);
        let mut cur = 0usize;
        let mut pos = 0usize;
        let mut best_node: Option<usize> = None;

        while pos < limit {
            let first_tok = tokens[pos];
            let next_idx = {
                let node = self.nodes[cur].as_ref()?;
                match node.children.get(&first_tok) {
                    Some(&idx) => idx,
                    None => break,
                }
            };
            let edge_len = {
                let child = self.nodes[next_idx].as_ref()?;
                let edge = &child.edge_tokens;
                if pos + edge.len() > limit {
                    // Partial match along edge cannot reach child's checkpoint within limit.
                    break;
                }
                if tokens[pos..pos + edge.len()] != edge[..] {
                    break;
                }
                edge.len()
            };
            pos += edge_len;
            cur = next_idx;
            if let Some(Some(node)) = self.nodes.get(cur)
                && node.checkpoint.is_some()
            {
                best_node = Some(cur);
            }
        }

        let hit_idx = best_node?;
        self.lru_seq = self.lru_seq.wrapping_add(1);
        let seq = self.lru_seq;
        let node = self.nodes[hit_idx].as_mut()?;
        let ck = node.checkpoint.as_mut()?;
        let was_offloaded = ck.offloaded_to_ddr;
        let old_seq = ck.last_used_seq;
        let ck_id = ck.checkpoint_id;
        if ck.pin_count == 0 {
            self.lru_unpinned.remove(&(old_seq, ck_id));
            self.lru_unpinned.insert((seq, ck_id));
        }
        ck.last_used_seq = seq;
        ck.last_used_ms = now_ms;
        // Promote back to hot HBM expectation when touched (runner confirms actual hit).
        ck.offloaded_to_ddr = false;
        self.hits += 1;
        self.matched_tokens_total = self
            .matched_tokens_total
            .saturating_add(ck.depth_tokens as u64);
        Some(RadixPrefixMatch {
            checkpoint_id: ck_id,
            matched_tokens: ck.depth_tokens,
            slot_affinity: ck.slot_affinity,
            offloaded_to_ddr: was_offloaded,
            spec_compatible: ck.spec_compatible,
            dsa_kpool_saved: ck.dsa_kpool_saved,
        })
    }

    /// Convenience strict longest-prefix match leaving at least 1 uncached token to sample from.
    pub fn lookup_longest_prefix(
        &mut self,
        tokens: &[u32],
        now_ms: u64,
    ) -> Option<RadixPrefixMatch> {
        let max_match = tokens.len().saturating_sub(1);
        self.lookup_longest_prefix_bounded(tokens, max_match, now_ms)
    }

    /// Generation-fenced strict longest-prefix match (`P1-2` / NIT 1): advances forward monotonically
    /// and returns `None` for stale (`generation < self.generation`) callers without rolling back.
    pub fn lookup_longest_prefix_for_gen(
        &mut self,
        tokens: &[u32],
        now_ms: u64,
        generation: u64,
    ) -> Option<RadixPrefixMatch> {
        if !self.sync_generation(generation) {
            return None;
        }
        self.lookup_longest_prefix(tokens, now_ms)
    }

    /// Generation-fenced insert (`P1-2` / NIT 1): advances forward monotonically and refuses stale
    /// (`generation < self.generation`) callers without wiping newer-generation entries.
    pub fn insert_for_gen(
        &mut self,
        req: RadixInsertRequest<'_>,
        generation: u64,
    ) -> RadixInsertResult {
        if !self.sync_generation(generation) {
            return RadixInsertResult {
                checkpoint_id: None,
                replaced_checkpoint_id: None,
                evicted: Vec::new(),
            };
        }
        self.insert(req)
    }

    /// Inserts or refreshes a checkpoint for exact token path `req.tokens`, performing bounded
    /// LRU eviction if `max_entries` or `max_bytes` would be exceeded.
    pub fn insert(&mut self, req: RadixInsertRequest<'_>) -> RadixInsertResult {
        if req.tokens.is_empty() || self.max_entries == 0 {
            return RadixInsertResult {
                checkpoint_id: None,
                replaced_checkpoint_id: None,
                evicted: Vec::new(),
            };
        }
        if self.max_bytes > 0 && req.estimated_bytes > self.max_bytes {
            return RadixInsertResult {
                checkpoint_id: None,
                replaced_checkpoint_id: None,
                evicted: Vec::new(),
            };
        }

        let exact_node_opt = self.find_exact_node(req.tokens);
        // P1-1: NEVER replace a pinned checkpoint with a different checkpoint ID! Doing so would
        // evict an in-use runner checkpoint and leak its pin count forever onto the replacement.
        if let Some(ex_idx) = exact_node_opt
            && let Some(Some(ex_node)) = self.nodes.get(ex_idx)
            && let Some(ref existing) = ex_node.checkpoint
            && existing.pin_count > 0
            && req.checkpoint_id != Some(existing.checkpoint_id)
        {
            return RadixInsertResult {
                checkpoint_id: None,
                replaced_checkpoint_id: None,
                evicted: Vec::new(),
            };
        }

        // If caller supplies a checkpoint_id already attached to a *different* path, drop the old
        // unpinned association first so `checkpoint_index` stays 1:1 with trie nodes.
        let mut evicted = Vec::new();
        if let Some(explicit_id) = req.checkpoint_id
            && explicit_id != 0
            && let Some(&old_idx) = self.checkpoint_index.get(&explicit_id)
            && exact_node_opt != Some(old_idx)
        {
            let is_pinned = self
                .nodes
                .get(old_idx)
                .and_then(|o| o.as_ref())
                .and_then(|n| n.checkpoint.as_ref())
                .is_some_and(|c| c.pin_count > 0);
            if is_pinned {
                return RadixInsertResult {
                    checkpoint_id: None,
                    replaced_checkpoint_id: None,
                    evicted,
                };
            }
            let _ = self.remove_checkpoint(explicit_id);
        }

        // P2-8: Compute existing checkpoint occupancy at exact path ONCE outside the eviction loop
        // (clearing it only if the evicted LRU victim is that exact checkpoint).
        let mut existing_at_path: Option<(u64, u64)> = exact_node_opt.and_then(|idx| {
            self.nodes
                .get(idx)
                .and_then(|o| o.as_ref())
                .and_then(|n| n.checkpoint.as_ref())
                .map(|c| (c.checkpoint_id, c.estimated_bytes))
        });
        loop {
            let needed_entries = if existing_at_path.is_none() { 1 } else { 0 };
            let existing_bytes = existing_at_path.map_or(0, |(_, b)| b);
            let projected_bytes = self
                .total_bytes
                .saturating_sub(existing_bytes)
                .saturating_add(req.estimated_bytes);
            let over_entries = self.checkpoint_index.len() + needed_entries > self.max_entries;
            let over_bytes = self.max_bytes > 0 && projected_bytes > self.max_bytes;
            if !over_entries && !over_bytes {
                break;
            }
            let Some(victim_id) = self.pick_lru_victim() else {
                // Every existing checkpoint is pinned by active in-flight requests; refuse insert safely.
                return RadixInsertResult {
                    checkpoint_id: None,
                    replaced_checkpoint_id: None,
                    evicted,
                };
            };
            if let Some(ev) = self.remove_checkpoint(victim_id) {
                if existing_at_path.is_some_and(|(eid, _)| eid == victim_id) {
                    existing_at_path = None;
                }
                self.evictions += 1;
                evicted.push(ev);
            } else {
                break;
            }
        }

        let ck_id = match req.checkpoint_id {
            Some(id) if id != 0 => {
                if id >= self.next_checkpoint_id {
                    self.next_checkpoint_id = id.saturating_add(1);
                }
                id
            }
            _ => {
                let id = self.next_checkpoint_id;
                self.next_checkpoint_id = self.next_checkpoint_id.saturating_add(1);
                id
            }
        };

        let target_node = self.ensure_path(req.tokens);
        self.lru_seq = self.lru_seq.wrapping_add(1);
        let seq = self.lru_seq;
        let mut replaced_checkpoint_id = None;
        let mut preserved_pins = 0u32;
        let mut preserved_shared_pins = 0u32;
        if let Some(Some(node)) = self.nodes.get_mut(target_node) {
            if let Some(ref existing) = node.checkpoint
                && existing.pin_count > 0
                && existing.checkpoint_id != ck_id
            {
                return RadixInsertResult {
                    checkpoint_id: None,
                    replaced_checkpoint_id: None,
                    evicted,
                };
            }
            if let Some(old) = node.checkpoint.take() {
                self.total_bytes = self.total_bytes.saturating_sub(old.estimated_bytes);
                self.checkpoint_index.remove(&old.checkpoint_id);
                if old.pin_count == 0 {
                    self.lru_unpinned.remove(&(old.last_used_seq, old.checkpoint_id));
                }
                if old.checkpoint_id == ck_id {
                    preserved_pins = old.pin_count;
                    preserved_shared_pins = old.shared_slot_pins;
                } else {
                    self.shared_slot_pins.remove(&old.checkpoint_id);
                    replaced_checkpoint_id = Some(old.checkpoint_id);
                }
            }
            node.checkpoint = Some(RadixCheckpointMeta {
                checkpoint_id: ck_id,
                depth_tokens: req.tokens.len(),
                slot_affinity: req.slot_affinity,
                estimated_bytes: req.estimated_bytes,
                session_id: req.session_id,
                last_used_seq: seq,
                last_used_ms: req.now_ms,
                offloaded_to_ddr: false,
                spec_compatible: req.spec_compatible,
                dsa_kpool_saved: req.dsa_kpool_saved,
                pin_count: preserved_pins,
                shared_slot_pins: preserved_shared_pins,
            });
        }
        if preserved_pins == 0 {
            self.lru_unpinned.insert((seq, ck_id));
        }
        self.total_bytes = self.total_bytes.saturating_add(req.estimated_bytes);
        self.checkpoint_index.insert(ck_id, target_node);

        RadixInsertResult {
            checkpoint_id: Some(ck_id),
            replaced_checkpoint_id,
            evicted,
        }
    }

    /// Pins a live checkpoint so LRU eviction and idle DDR offload skip it while in use.
    pub fn pin(&mut self, checkpoint_id: u64) -> bool {
        let Some(&idx) = self.checkpoint_index.get(&checkpoint_id) else {
            return false;
        };
        if let Some(Some(node)) = self.nodes.get_mut(idx)
            && let Some(ref mut ck) = node.checkpoint
        {
            if ck.pin_count == 0 {
                self.lru_unpinned.remove(&(ck.last_used_seq, ck.checkpoint_id));
            }
            ck.pin_count = ck.pin_count.saturating_add(1);
            return true;
        }
        false
    }

    /// Generation-fenced pin (`P1-2`): returns `false` if `generation != self.generation`.
    pub fn pin_for_gen(&mut self, checkpoint_id: u64, generation: u64) -> bool {
        if generation != self.generation {
            return false;
        }
        self.pin(checkpoint_id)
    }

    /// Releases one active pin on `checkpoint_id`.
    pub fn unpin(&mut self, checkpoint_id: u64) {
        if let Some(&idx) = self.checkpoint_index.get(&checkpoint_id)
            && let Some(Some(node)) = self.nodes.get_mut(idx)
            && let Some(ref mut ck) = node.checkpoint
            && ck.pin_count > 0
        {
            ck.pin_count -= 1;
            if ck.pin_count == 0 {
                self.lru_unpinned.insert((ck.last_used_seq, ck.checkpoint_id));
            }
        }
    }

    /// Generation-fenced unpin (`P1-2`): no-op if `generation != self.generation`, preventing an
    /// old-generation guard from unpinning a new runner generation's reused checkpoint ID.
    pub fn unpin_for_gen(&mut self, checkpoint_id: u64, generation: u64) {
        if generation != self.generation {
            return;
        }
        self.unpin(checkpoint_id);
    }

    /// Pins `checkpoint_id` on behalf of active concurrent swarm slot `slot_id`.
    ///
    /// Idempotent per `(checkpoint_id, slot_id)`: re-pinning the same slot does not double-count.
    /// Increments `swarm_shared_hits` whenever a second or subsequent concurrent slot pins an
    /// already-active shared prefix node, keeping hot system/repo prefixes protected from LRU
    /// eviction and idle DDR offload under high concurrency.
    pub fn pin_shared_prefix(&mut self, checkpoint_id: u64, slot_id: usize) -> Option<u32> {
        let &idx = self.checkpoint_index.get(&checkpoint_id)?;
        let slots = self.shared_slot_pins.entry(checkpoint_id).or_default();
        let inserted = slots.insert(slot_id);
        let active_slots = slots.len() as u32;
        if let Some(Some(node)) = self.nodes.get_mut(idx)
            && let Some(ref mut ck) = node.checkpoint
        {
            if inserted {
                if ck.pin_count == 0 {
                    self.lru_unpinned.remove(&(ck.last_used_seq, ck.checkpoint_id));
                }
                self.lru_seq = self.lru_seq.wrapping_add(1);
                ck.last_used_seq = self.lru_seq;
                ck.offloaded_to_ddr = false;
                ck.pin_count = ck.pin_count.saturating_add(1);
                ck.shared_slot_pins = active_slots;
                if active_slots >= 2 {
                    self.swarm_shared_hits = self.swarm_shared_hits.saturating_add(1);
                }
            }
            return Some(ck.shared_slot_pins);
        }
        None
    }

    /// Generation-fenced [`Self::pin_shared_prefix`]: returns `None` if `generation != self.generation`.
    pub fn pin_shared_prefix_for_gen(
        &mut self,
        checkpoint_id: u64,
        slot_id: usize,
        generation: u64,
    ) -> Option<u32> {
        if generation != self.generation {
            return None;
        }
        self.pin_shared_prefix(checkpoint_id, slot_id)
    }

    /// Releases `slot_id`'s shared-prefix pin on `checkpoint_id`, returning remaining concurrent
    /// shared-slot pins on that prefix node. Re-enables LRU eviction once `pin_count` hits `0`.
    pub fn unpin_shared_prefix(&mut self, checkpoint_id: u64, slot_id: usize) -> u32 {
        let Some(&idx) = self.checkpoint_index.get(&checkpoint_id) else {
            self.shared_slot_pins.remove(&checkpoint_id);
            return 0;
        };
        let mut removed = false;
        let mut remaining = 0u32;
        if let Some(slots) = self.shared_slot_pins.get_mut(&checkpoint_id) {
            removed = slots.remove(&slot_id);
            remaining = slots.len() as u32;
            if slots.is_empty() {
                self.shared_slot_pins.remove(&checkpoint_id);
            }
        }
        if let Some(Some(node)) = self.nodes.get_mut(idx)
            && let Some(ref mut ck) = node.checkpoint
        {
            if removed {
                ck.shared_slot_pins = remaining;
                if ck.pin_count > 0 {
                    ck.pin_count -= 1;
                    if ck.pin_count == 0 {
                        self.lru_unpinned.insert((ck.last_used_seq, ck.checkpoint_id));
                    }
                }
            }
            return ck.shared_slot_pins;
        }
        0
    }

    /// Generation-fenced [`Self::unpin_shared_prefix`]: no-op if `generation != self.generation`.
    pub fn unpin_shared_prefix_for_gen(
        &mut self,
        checkpoint_id: u64,
        slot_id: usize,
        generation: u64,
    ) -> u32 {
        if generation != self.generation {
            return 0;
        }
        self.unpin_shared_prefix(checkpoint_id, slot_id)
    }

    /// Returns the number of active concurrent swarm slots currently pinning `checkpoint_id`.
    pub fn shared_prefix_pin_count(&self, checkpoint_id: u64) -> u32 {
        self.shared_slot_pins
            .get(&checkpoint_id)
            .map_or(0, |s| s.len() as u32)
    }

    /// Explicitly removes a checkpoint and prunes any empty dead trie nodes along its ancestry.
    pub fn remove_checkpoint(&mut self, checkpoint_id: u64) -> Option<EvictedCheckpoint> {
        let node_idx = self.checkpoint_index.remove(&checkpoint_id)?;
        self.shared_slot_pins.remove(&checkpoint_id);
        let old = self.nodes[node_idx].as_mut()?.checkpoint.take()?;
        if old.pin_count == 0 {
            self.lru_unpinned.remove(&(old.last_used_seq, old.checkpoint_id));
        }
        self.total_bytes = self.total_bytes.saturating_sub(old.estimated_bytes);
        self.prune_upward(node_idx);
        Some(EvictedCheckpoint {
            checkpoint_id: old.checkpoint_id,
            slot_affinity: old.slot_affinity,
            bytes_freed: old.estimated_bytes,
            was_offloaded: old.offloaded_to_ddr,
        })
    }

    /// Generation-fenced checkpoint removal: no-op if `generation != self.generation`,
    /// preventing a stale runner generation's `checkpoint_evicted` event from pruning a newly
    /// spawned generation's checkpoint ID.
    pub fn remove_checkpoint_for_gen(
        &mut self,
        checkpoint_id: u64,
        generation: u64,
    ) -> Option<EvictedCheckpoint> {
        if generation != self.generation {
            return None;
        }
        self.remove_checkpoint(checkpoint_id)
    }

    /// Reverts `offloaded_to_ddr` back to `false` when `evict_idle_slot` fails or returns `false` (`P2-9`).
    pub fn unmark_offloaded(&mut self, checkpoint_id: u64) -> bool {
        let Some(&idx) = self.checkpoint_index.get(&checkpoint_id) else {
            return false;
        };
        if let Some(Some(node)) = self.nodes.get_mut(idx)
            && let Some(ref mut ck) = node.checkpoint
            && ck.offloaded_to_ddr
        {
            ck.offloaded_to_ddr = false;
            self.idle_offloads = self.idle_offloads.saturating_sub(1);
            return true;
        }
        false
    }

    /// Generation-fenced [`Self::unmark_offloaded`] (`P1-2` / `P2-9`).
    pub fn unmark_offloaded_for_gen(&mut self, checkpoint_id: u64, generation: u64) -> bool {
        if generation != self.generation {
            return false;
        }
        self.unmark_offloaded(checkpoint_id)
    }

    /// Generation-fenced [`Self::collect_idle_checkpoints`] (`P1-2` / `P6-23` / NIT 1).
    pub fn collect_idle_checkpoints_for_gen(
        &mut self,
        now_ms: u64,
        idle_threshold_ms: u64,
        max_batch: usize,
        generation: u64,
    ) -> Vec<IdleOffloadCandidate> {
        if !self.sync_generation(generation) {
            return Vec::new();
        }
        self.collect_idle_checkpoints(now_ms, idle_threshold_ms, max_batch)
    }

    /// Marks up to `max_batch` unpinned, non-offloaded checkpoints idle for at least
    /// `idle_threshold_ms` as offloaded to host DDR and returns them oldest-first (`P6-23`).
    pub fn collect_idle_checkpoints(
        &mut self,
        now_ms: u64,
        idle_threshold_ms: u64,
        max_batch: usize,
    ) -> Vec<IdleOffloadCandidate> {
        if idle_threshold_ms == 0 || max_batch == 0 || self.checkpoint_index.is_empty() {
            return Vec::new();
        }
        let mut candidates: Vec<(u64, usize, IdleOffloadCandidate)> = Vec::new();
        for &node_idx in self.checkpoint_index.values() {
            if let Some(Some(node)) = self.nodes.get(node_idx)
                && let Some(ref ck) = node.checkpoint
                && ck.pin_count == 0
                && !ck.offloaded_to_ddr
            {
                let idle_ms = now_ms.saturating_sub(ck.last_used_ms);
                if idle_ms >= idle_threshold_ms {
                    candidates.push((
                        ck.last_used_seq,
                        node_idx,
                        IdleOffloadCandidate {
                            checkpoint_id: ck.checkpoint_id,
                            slot_affinity: ck.slot_affinity,
                            estimated_bytes: ck.estimated_bytes,
                            idle_ms,
                        },
                    ));
                }
            }
        }
        candidates.sort_by_key(|(seq, _, c)| (*seq, c.checkpoint_id));
        candidates.truncate(max_batch);
        let mut out = Vec::with_capacity(candidates.len());
        for (_, node_idx, cand) in candidates {
            if let Some(Some(node)) = self.nodes.get_mut(node_idx)
                && let Some(ref mut ck) = node.checkpoint
            {
                ck.offloaded_to_ddr = true;
                self.idle_offloads += 1;
                out.push(cand);
            }
        }
        out
    }

    /// Clears all checkpoints and resets the arena (e.g., after a runner subprocess crash/restart).
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.push(Some(RadixNode {
            parent: None,
            edge_tokens: Vec::new(),
            children: HashMap::new(),
            checkpoint: None,
        }));
        self.free_list.clear();
        self.checkpoint_index.clear();
        self.lru_unpinned.clear();
        self.shared_slot_pins.clear();
        self.total_bytes = 0;
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(idx) = self.free_list.pop() {
            self.nodes[idx] = Some(node);
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(Some(node));
            idx
        }
    }

    fn free_node(&mut self, idx: usize) {
        if idx != 0 && self.nodes[idx].take().is_some() {
            self.free_list.push(idx);
        }
    }

    fn find_exact_node(&self, tokens: &[u32]) -> Option<usize> {
        let mut cur = 0usize;
        let mut pos = 0usize;
        while pos < tokens.len() {
            let node = self.nodes[cur].as_ref()?;
            let &next_idx = node.children.get(&tokens[pos])?;
            let child = self.nodes[next_idx].as_ref()?;
            let edge = &child.edge_tokens;
            if pos + edge.len() > tokens.len() || tokens[pos..pos + edge.len()] != edge[..] {
                return None;
            }
            pos += edge.len();
            cur = next_idx;
        }
        Some(cur)
    }

    /// Walks or splits compressed edges iteratively until the exact `tokens` node exists.
    fn ensure_path(&mut self, tokens: &[u32]) -> usize {
        let mut cur = 0usize;
        let mut pos = 0usize;
        while pos < tokens.len() {
            let first = tokens[pos];
            let child_opt = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(&first).copied());
            let Some(child_idx) = child_opt else {
                let leaf_idx = self.alloc_node(RadixNode {
                    parent: Some(cur),
                    edge_tokens: tokens[pos..].to_vec(),
                    children: HashMap::new(),
                    checkpoint: None,
                });
                if let Some(parent_node) = self.nodes[cur].as_mut() {
                    parent_node.children.insert(first, leaf_idx);
                }
                return leaf_idx;
            };

            let (common, edge_len) = {
                let child = self.nodes[child_idx]
                    .as_ref()
                    .expect("radix child arena index valid");
                let edge = &child.edge_tokens;
                let max_c = edge.len().min(tokens.len() - pos);
                let mut c = 0usize;
                while c < max_c && edge[c] == tokens[pos + c] {
                    c += 1;
                }
                (c, edge.len())
            };

            if common == edge_len {
                pos += edge_len;
                cur = child_idx;
                continue;
            }

            // Split `child_idx`'s edge into `[..common]` (new `mid_idx`) and `[common..]` (existing `child_idx`).
            let (prefix_vec, child_tail_first) = {
                let child = self.nodes[child_idx]
                    .as_mut()
                    .expect("radix child arena index valid");
                let tail = child.edge_tokens.split_off(common);
                let prefix = std::mem::replace(&mut child.edge_tokens, tail);
                let tail_first = child.edge_tokens[0];
                (prefix, tail_first)
            };
            let mut mid_children = HashMap::with_capacity(2);
            mid_children.insert(child_tail_first, child_idx);
            let mid_idx = self.alloc_node(RadixNode {
                parent: Some(cur),
                edge_tokens: prefix_vec,
                children: mid_children,
                checkpoint: None,
            });
            if let Some(child) = self.nodes[child_idx].as_mut() {
                child.parent = Some(mid_idx);
            }
            if let Some(parent_node) = self.nodes[cur].as_mut() {
                parent_node.children.insert(first, mid_idx);
            }
            pos += common;
            if pos == tokens.len() {
                return mid_idx;
            }
            let new_leaf_first = tokens[pos];
            let leaf_idx = self.alloc_node(RadixNode {
                parent: Some(mid_idx),
                edge_tokens: tokens[pos..].to_vec(),
                children: HashMap::new(),
                checkpoint: None,
            });
            if let Some(mid_node) = self.nodes[mid_idx].as_mut() {
                mid_node.children.insert(new_leaf_first, leaf_idx);
            }
            return leaf_idx;
        }
        cur
    }

    /// Selects the globally oldest unpinned checkpoint in `O(1)` via `lru_unpinned` (`P2-8`).
    fn pick_lru_victim(&self) -> Option<u64> {
        self.lru_unpinned.first().map(|&(_, id)| id)
    }

    /// Removes dead non-checkpoint leaf nodes and coalesces single-child non-checkpoint internal nodes.
    fn prune_upward(&mut self, start_idx: usize) {
        let mut cur = start_idx;
        while cur != 0 {
            let action = match self.nodes[cur].as_ref() {
                Some(n) if n.checkpoint.is_none() && n.children.is_empty() => {
                    Some((n.parent, n.edge_tokens.first().copied(), None))
                }
                Some(n) if n.checkpoint.is_none() && n.children.len() == 1 => {
                    let (&_k, &only_child) = n.children.iter().next().expect("len==1");
                    Some((n.parent, n.edge_tokens.first().copied(), Some(only_child)))
                }
                _ => None,
            };
            let Some((parent_opt, first_tok_opt, merge_child_opt)) = action else {
                break;
            };
            let Some(parent_idx) = parent_opt else {
                break;
            };
            match merge_child_opt {
                None => {
                    if let (Some(ft), Some(parent_node)) =
                        (first_tok_opt, self.nodes[parent_idx].as_mut())
                    {
                        parent_node.children.remove(&ft);
                    }
                    self.free_node(cur);
                    cur = parent_idx;
                }
                Some(only_child) => {
                    let cur_edge = self.nodes[cur]
                        .as_mut()
                        .map(|n| std::mem::take(&mut n.edge_tokens))
                        .unwrap_or_default();
                    let new_first = cur_edge[0];
                    if let Some(child_node) = self.nodes[only_child].as_mut() {
                        let mut combined =
                            Vec::with_capacity(cur_edge.len() + child_node.edge_tokens.len());
                        combined.extend_from_slice(&cur_edge);
                        combined.extend_from_slice(&child_node.edge_tokens);
                        child_node.edge_tokens = combined;
                        child_node.parent = Some(parent_idx);
                    }
                    if let Some(parent_node) = self.nodes[parent_idx].as_mut() {
                        parent_node.children.insert(new_first, only_child);
                    }
                    self.free_node(cur);
                    break;
                }
            }
        }
    }
}

/// Default maximum cached prompt entries in [`PrefixTokenizationCache`].
pub const DEFAULT_PREFIX_TOK_CACHE_MAX_ENTRIES: usize = 64;

/// Default minimum shared prefix byte length eligible for partial-prefix suffix tokenization.
pub const DEFAULT_PREFIX_TOK_CACHE_MIN_PREFIX_BYTES: usize = 1024;

/// Default minimum text byte length eligible for exact-span tokenization caching.
pub const DEFAULT_PREFIX_TOK_CACHE_MIN_EXACT_BYTES: usize = 64;

/// Default total memory cap (32 MiB) for [`PrefixTokenizationCache`].
pub const DEFAULT_PREFIX_TOK_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Returns `true` unless `BANZ_PREFIX_TOK_CACHE` is explicitly set to `"0"`, `"false"`, `"off"`, or `"no"`.
pub fn prefix_tok_cache_env_enabled() -> bool {
    match std::env::var("BANZ_PREFIX_TOK_CACHE") {
        Ok(val) => {
            let trimmed = val.trim();
            !(trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("no"))
        }
        Err(_) => true,
    }
}

/// Telemetry counters for [`PrefixTokenizationCache`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixTokCacheStats {
    pub lookups: u64,
    pub exact_hits: u64,
    pub prefix_hits: u64,
    pub anchor_rejects: u64,
    pub misses: u64,
    pub entries: usize,
    pub cached_bytes: usize,
    pub saved_input_bytes: u64,
}

/// Verified suffix-tokenization plan derived from a cached prefix entry.
///
/// The caller tokenizes ONLY `&text[anchor_byte..]` outside any cache lock, then calls
/// [`Self::verify_and_merge`] to confirm the leading anchor tokens (`[anchor_tok..safe_tok)`)
/// reproduce identically before splicing `prefix_ids[..anchor_tok] ++ tail_ids`.
#[derive(Debug, Clone)]
pub struct PrefixTokAnchorPlan {
    pub prefix_ids: Arc<Vec<u32>>,
    pub prefix_offsets: Option<Arc<Vec<(usize, usize)>>>,
    pub anchor_tok: usize,
    pub safe_tok: usize,
    pub anchor_byte: usize,
    pub lcp_bytes: usize,
}

impl PrefixTokAnchorPlan {
    /// Verifies that `tail_ids` starts with the exact expected anchor slice
    /// `prefix_ids[anchor_tok..safe_tok]`, returning the merged bit-exact token vector on match
    /// or `None` (fail closed) on any boundary mismatch.
    pub fn verify_and_merge(&self, tail_ids: &[u32]) -> Option<Vec<u32>> {
        if self.safe_tok <= self.anchor_tok || self.safe_tok > self.prefix_ids.len() {
            return None;
        }
        let expected = &self.prefix_ids[self.anchor_tok..self.safe_tok];
        if tail_ids.len() < expected.len() || &tail_ids[..expected.len()] != expected {
            return None;
        }
        let mut merged = Vec::with_capacity(self.anchor_tok + tail_ids.len());
        merged.extend_from_slice(&self.prefix_ids[..self.anchor_tok]);
        merged.extend_from_slice(tail_ids);
        Some(merged)
    }

    /// Reconstructs full-prompt byte offsets by splicing `prefix_offsets[..anchor_tok]` with
    /// `tail_offsets` shifted by `+ anchor_byte`.
    pub fn merge_offsets(
        &self,
        tail_offsets: &[(usize, usize)],
        text_len: usize,
    ) -> Option<Vec<(usize, usize)>> {
        let po = self.prefix_offsets.as_ref()?;
        if self.anchor_tok > po.len() {
            return None;
        }
        let mut merged = Vec::with_capacity(self.anchor_tok + tail_offsets.len());
        merged.extend_from_slice(&po[..self.anchor_tok]);
        for &(s, e) in tail_offsets {
            let ns = s.checked_add(self.anchor_byte)?;
            let ne = e.checked_add(self.anchor_byte)?;
            if ns > ne || ne > text_len {
                return None;
            }
            merged.push((ns, ne));
        }
        Some(merged)
    }
}

/// Outcome of [`PrefixTokenizationCache::lookup`].
#[derive(Debug, Clone)]
pub enum PrefixTokLookup {
    /// Exact byte match against a cached entry; caller can clone `Arc<Vec<u32>>` outside the lock.
    ExactHit(Arc<Vec<u32>>),
    /// Partial prefix match with a verified anchor window; caller tokenizes only `&text[anchor_byte..]`.
    PrefixPlan(PrefixTokAnchorPlan),
    /// No reusable entry found; caller should perform full tokenization.
    Miss,
}

#[derive(Debug, Clone)]
struct PrefixTokEntry {
    text: String,
    prefix64_hash: u64,
    exact_hash: u64,
    ids: Arc<Vec<u32>>,
    offsets: Option<Arc<Vec<(usize, usize)>>>,
    approx_bytes: usize,
    last_used_seq: u64,
}

/// Bounded LRU Prompt Prefix Tokenization Cache.
///
/// Accelerates repeated long prompts (warm prefix prefill) and multi-turn chats by:
/// 1. Returning O(1) exact matches for identical spans (`>= 64` bytes).
/// 2. Planning verified suffix-only tokenization for prompts sharing a `>= 1024`-byte prefix,
///    backing off to a clean boundary before the divergence point and requiring an exact multi-token
///    anchor match before accepting the splice (fail closed on any discrepancy).
#[derive(Debug)]
pub struct PrefixTokenizationCache {
    entries: Vec<PrefixTokEntry>,
    max_entries: usize,
    min_prefix_bytes: usize,
    min_exact_bytes: usize,
    max_bytes: usize,
    cached_bytes: usize,
    lru_seq: u64,
    lookups: u64,
    exact_hits: u64,
    prefix_hits: u64,
    anchor_rejects: u64,
    misses: u64,
    saved_input_bytes: u64,
}

impl Default for PrefixTokenizationCache {
    fn default() -> Self {
        Self::new(
            DEFAULT_PREFIX_TOK_CACHE_MAX_ENTRIES,
            DEFAULT_PREFIX_TOK_CACHE_MIN_PREFIX_BYTES,
        )
    }
}

impl PrefixTokenizationCache {
    /// Creates a bounded prefix tokenization cache with default 32 MiB byte cap.
    pub fn new(max_entries: usize, min_prefix_bytes: usize) -> Self {
        Self::with_limits(
            max_entries,
            min_prefix_bytes,
            DEFAULT_PREFIX_TOK_CACHE_MIN_EXACT_BYTES,
            DEFAULT_PREFIX_TOK_CACHE_MAX_BYTES,
        )
    }

    /// Creates a bounded prefix tokenization cache with explicit entry, threshold, and byte caps.
    pub fn with_limits(
        max_entries: usize,
        min_prefix_bytes: usize,
        min_exact_bytes: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            entries: Vec::with_capacity(max_entries.min(64)),
            max_entries,
            min_prefix_bytes,
            min_exact_bytes,
            max_bytes,
            cached_bytes: 0,
            lru_seq: 0,
            lookups: 0,
            exact_hits: 0,
            prefix_hits: 0,
            anchor_rejects: 0,
            misses: 0,
            saved_input_bytes: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn min_prefix_bytes(&self) -> usize {
        self.min_prefix_bytes
    }

    pub fn min_exact_bytes(&self) -> usize {
        self.min_exact_bytes
    }

    pub fn stats(&self) -> PrefixTokCacheStats {
        PrefixTokCacheStats {
            lookups: self.lookups,
            exact_hits: self.exact_hits,
            prefix_hits: self.prefix_hits,
            anchor_rejects: self.anchor_rejects,
            misses: self.misses,
            entries: self.entries.len(),
            cached_bytes: self.cached_bytes,
            saved_input_bytes: self.saved_input_bytes,
        }
    }

    /// Looks up an exact span hit or plans a verified partial-prefix suffix tokenization.
    pub fn lookup(&mut self, text: &str) -> PrefixTokLookup {
        self.lookups += 1;
        if self.max_entries == 0 || self.entries.is_empty() || text.len() < self.min_exact_bytes {
            self.misses += 1;
            return PrefixTokLookup::Miss;
        }
        let bytes = text.as_bytes();
        let p64 = fnv1a_64(&bytes[..bytes.len().min(64)]);
        let mut exact_hash_cache: Option<u64> = None;

        // First scan: exact hit (instant) while tracking the longest partial-prefix candidate.
        let mut best_prefix_idx: Option<usize> = None;
        let mut best_lcp: usize = 0;

        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.prefix64_hash != p64 {
                continue;
            }
            if entry.text.len() == text.len() {
                let eh = *exact_hash_cache.get_or_insert_with(|| fnv1a_64(bytes));
                if entry.exact_hash == eh && entry.text == text {
                    self.lru_seq = self.lru_seq.wrapping_add(1);
                    let seq = self.lru_seq;
                    let ids = Arc::clone(&self.entries[idx].ids);
                    self.entries[idx].last_used_seq = seq;
                    self.exact_hits += 1;
                    self.saved_input_bytes =
                        self.saved_input_bytes.saturating_add(text.len() as u64);
                    return PrefixTokLookup::ExactHit(ids);
                }
            }
            if text.len() >= self.min_prefix_bytes && entry.offsets.is_some() {
                let lcp = common_prefix_bytes(&entry.text, text);
                if lcp >= self.min_prefix_bytes && lcp > best_lcp {
                    best_lcp = lcp;
                    best_prefix_idx = Some(idx);
                }
            }
        }

        if let Some(idx) = best_prefix_idx {
            let plan = {
                let entry = &self.entries[idx];
                entry.offsets.as_ref().and_then(|offsets| {
                    plan_verified_anchor(
                        &entry.text,
                        &entry.ids,
                        offsets,
                        text,
                        best_lcp,
                    )
                })
            };
            if let Some(plan) = plan {
                self.lru_seq = self.lru_seq.wrapping_add(1);
                self.entries[idx].last_used_seq = self.lru_seq;
                return PrefixTokLookup::PrefixPlan(plan);
            }
        }

        self.misses += 1;
        PrefixTokLookup::Miss
    }

    /// Records a verified partial-prefix hit after the caller confirms anchor equality.
    pub fn record_prefix_hit(&mut self, saved_bytes: usize) {
        self.prefix_hits += 1;
        self.saved_input_bytes = self.saved_input_bytes.saturating_add(saved_bytes as u64);
    }

    /// Records a fail-closed anchor rejection (caller fell back to full tokenization).
    pub fn record_anchor_reject(&mut self) {
        self.anchor_rejects += 1;
    }

    /// Inserts or refreshes a tokenized text entry with optional validated byte offsets.
    pub fn insert(
        &mut self,
        text: &str,
        ids: Vec<u32>,
        offsets: Option<Vec<(usize, usize)>>,
    ) {
        if self.max_entries == 0 || text.len() < self.min_exact_bytes || ids.is_empty() {
            return;
        }
        let valid_offsets = offsets.filter(|offs| validate_offsets(offs, ids.len(), text.len()));
        let approx_bytes = estimate_entry_bytes(text.len(), ids.len(), valid_offsets.is_some());
        if self.max_bytes > 0 && approx_bytes > self.max_bytes {
            return;
        }
        let bytes = text.as_bytes();
        let p64 = fnv1a_64(&bytes[..bytes.len().min(64)]);
        let eh = fnv1a_64(bytes);

        // Refresh existing exact entry in place if present.
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.prefix64_hash == p64 && e.text.len() == text.len() && e.exact_hash == eh && e.text == text)
        {
            self.lru_seq = self.lru_seq.wrapping_add(1);
            let old_bytes = self.entries[pos].approx_bytes;
            let new_offsets = valid_offsets.map(Arc::new);
            let keep_offsets = new_offsets.or_else(|| self.entries[pos].offsets.clone());
            let new_approx = estimate_entry_bytes(text.len(), ids.len(), keep_offsets.is_some());
            self.cached_bytes = self
                .cached_bytes
                .saturating_sub(old_bytes)
                .saturating_add(new_approx);
            self.entries[pos].ids = Arc::new(ids);
            self.entries[pos].offsets = keep_offsets;
            self.entries[pos].approx_bytes = new_approx;
            self.entries[pos].last_used_seq = self.lru_seq;
            self.evict_if_over_budget(Some(pos));
            return;
        }

        // Evict oldest LRU entries until both entry count and byte caps fit.
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || (self.max_bytes > 0
                    && self.cached_bytes.saturating_add(approx_bytes) > self.max_bytes))
        {
            self.evict_oldest_lru(None);
        }

        if self.entries.len() >= self.max_entries
            || (self.max_bytes > 0 && self.cached_bytes.saturating_add(approx_bytes) > self.max_bytes)
        {
            return;
        }

        self.lru_seq = self.lru_seq.wrapping_add(1);
        self.cached_bytes = self.cached_bytes.saturating_add(approx_bytes);
        self.entries.push(PrefixTokEntry {
            text: text.to_owned(),
            prefix64_hash: p64,
            exact_hash: eh,
            ids: Arc::new(ids),
            offsets: valid_offsets.map(Arc::new),
            approx_bytes,
            last_used_seq: self.lru_seq,
        });
    }

    fn evict_if_over_budget(&mut self, protect_idx: Option<usize>) {
        while self.entries.len() > 1
            && self.max_bytes > 0
            && self.cached_bytes > self.max_bytes
        {
            if !self.evict_oldest_lru(protect_idx) {
                break;
            }
        }
    }

    fn evict_oldest_lru(&mut self, skip_idx: Option<usize>) -> bool {
        let victim = self
            .entries
            .iter()
            .enumerate()
            .filter(|&(i, _)| Some(i) != skip_idx)
            .min_by_key(|(_, e)| e.last_used_seq)
            .map(|(i, _)| i);
        let Some(idx) = victim else {
            return false;
        };
        let removed = self.entries.swap_remove(idx);
        self.cached_bytes = self.cached_bytes.saturating_sub(removed.approx_bytes);
        true
    }
}

fn estimate_entry_bytes(text_len: usize, ids_len: usize, has_offsets: bool) -> usize {
    let ids_bytes = ids_len.saturating_mul(std::mem::size_of::<u32>());
    let offs_bytes = if has_offsets {
        ids_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
    } else {
        0
    };
    text_len
        .saturating_add(ids_bytes)
        .saturating_add(offs_bytes)
        .saturating_add(128)
}

fn validate_offsets(offsets: &[(usize, usize)], ids_len: usize, text_len: usize) -> bool {
    if offsets.len() != ids_len {
        return false;
    }
    let mut prev_end = 0usize;
    for &(s, e) in offsets {
        if s > e || e > text_len || e < prev_end {
            return false;
        }
        prev_end = e;
    }
    true
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Fast chunked longest-common-byte-prefix length between two UTF-8 strings.
pub(crate) fn common_prefix_bytes(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let lim = ab.len().min(bb.len());
    let mut i = 0usize;
    while i + 8 <= lim {
        if ab[i..i + 8] != bb[i..i + 8] {
            break;
        }
        i += 8;
    }
    while i < lim && ab[i] == bb[i] {
        i += 1;
    }
    i
}

/// Chooses a clean boundary `(anchor_tok, safe_tok, anchor_byte)` strictly inside the shared byte
/// prefix `[0..lcp_bytes)` so that re-tokenizing `&text[anchor_byte..]` can verify at least
/// `MIN_ANCHOR_TOKS` contiguous tokens before the divergence point.
fn plan_verified_anchor(
    entry_text: &str,
    entry_ids: &Arc<Vec<u32>>,
    offsets: &Arc<Vec<(usize, usize)>>,
    text: &str,
    lcp_bytes: usize,
) -> Option<PrefixTokAnchorPlan> {
    const MIN_TAIL_MARGIN_BYTES: usize = 24;
    const MIN_ANCHOR_TOKS: usize = 6;
    const PREFERRED_ANCHOR_TOKS: usize = 12;
    const MAX_ANCHOR_LOOKBACK: usize = 64;

    if offsets.len() != entry_ids.len() || entry_ids.len() <= MIN_ANCHOR_TOKS + 1 {
        return None;
    }
    let safe_byte_limit = lcp_bytes.checked_sub(MIN_TAIL_MARGIN_BYTES)?;
    let safe_tok = offsets.partition_point(|&(_, end)| end <= safe_byte_limit);
    if safe_tok <= MIN_ANCHOR_TOKS {
        return None;
    }

    let max_anchor_tok = safe_tok - MIN_ANCHOR_TOKS;
    let min_anchor_tok = safe_tok.saturating_sub(MAX_ANCHOR_LOOKBACK).max(1);
    let eb = entry_text.as_bytes();

    let mut tier1: Option<usize> = None;
    let mut tier2: Option<usize> = None;
    let mut tier3: Option<usize> = None;

    for tok_idx in (min_anchor_tok..=max_anchor_tok).rev() {
        let (start_b, end_b) = offsets[tok_idx];
        if start_b >= end_b || start_b == 0 || start_b >= lcp_bytes {
            continue;
        }
        // Require a non-overlapping, gapless token boundary on a valid UTF-8 char boundary.
        if offsets[tok_idx - 1].1 != start_b {
            continue;
        }
        if !entry_text.is_char_boundary(start_b) || !text.is_char_boundary(start_b) {
            continue;
        }
        let prev_b = eb[start_b - 1];
        let cur_b = eb[start_b];
        // Tier 1: hard newline boundary or role/tag closing delimiter (`>`).
        if prev_b == b'\n' || (prev_b == b'>' && start_b >= 3 && eb[start_b - 2] != b'-') {
            tier1 = Some(tok_idx);
            break;
        }
        // Tier 2: ASCII whitespace followed by non-whitespace.
        if tier2.is_none()
            && matches!(prev_b, b' ' | b'\t' | b'\r')
            && !cur_b.is_ascii_whitespace()
        {
            tier2 = Some(tok_idx);
        }
        // Tier 3: clean interior token boundary with generous margin when no whitespace exists.
        if tier3.is_none()
            && safe_tok.saturating_sub(tok_idx) >= PREFERRED_ANCHOR_TOKS
            && start_b >= 256
            && lcp_bytes.saturating_sub(start_b) >= 64
        {
            tier3 = Some(tok_idx);
        }
    }

    let anchor_tok = tier1.or(tier2).or(tier3)?;
    let anchor_byte = offsets[anchor_tok].0;
    Some(PrefixTokAnchorPlan {
        prefix_ids: Arc::clone(entry_ids),
        prefix_offsets: Some(Arc::clone(offsets)),
        anchor_tok,
        safe_tok,
        anchor_byte,
        lcp_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_req<'a>(
        tokens: &'a [u32],
        slot: Option<usize>,
        bytes: u64,
        now_ms: u64,
    ) -> RadixInsertRequest<'a> {
        RadixInsertRequest {
            tokens,
            checkpoint_id: None,
            slot_affinity: slot,
            estimated_bytes: bytes,
            session_id: 1,
            now_ms,
            spec_compatible: true,
            dsa_kpool_saved: true,
        }
    }

    #[test]
    fn longest_prefix_edge_splitting_and_long_context_past_4k() {
        let mut tree = RadixPrefixTree::new(16, 1024 * 1024 * 1024);
        // Simulate a 6,000-token (> 4K!) shared system prompt + multi-turn branching with spec & DSA saved.
        let sys_prompt: Vec<u32> = (1..=6_000).collect();
        let mut turn1 = sys_prompt.clone();
        turn1.extend(10_001..=10_500);
        let mut turn2_branch_a = turn1.clone();
        turn2_branch_a.extend(20_001..=20_200);
        let mut turn2_branch_b = sys_prompt.clone();
        turn2_branch_b.extend(30_001..=30_100);

        let r_t1 = tree.insert(mk_req(&turn1, Some(3), 4096, 100));
        let ck_t1 = r_t1.checkpoint_id.unwrap();
        assert!(r_t1.evicted.is_empty());

        // Split mid-edge by inserting shorter shared 6,000-token system prompt!
        let r_sys = tree.insert(mk_req(&sys_prompt, Some(1), 2048, 110));
        let ck_sys = r_sys.checkpoint_id.unwrap();
        assert_ne!(ck_sys, ck_t1);

        // Follow-up branch A matches turn1 (6,500 tokens, slot 3) strictly before end of prompt.
        let hit_a = tree
            .lookup_longest_prefix(&turn2_branch_a, 120)
            .expect("branch A must hit turn1");
        assert_eq!(hit_a.checkpoint_id, ck_t1);
        assert_eq!(hit_a.matched_tokens, 6_500);
        assert_eq!(hit_a.slot_affinity, Some(3));
        assert!(hit_a.spec_compatible);
        assert!(hit_a.dsa_kpool_saved);

        // Follow-up branch B diverges at token 6,001 -> matches sys_prompt (6,000 tokens, slot 1)!
        let hit_b = tree
            .lookup_longest_prefix(&turn2_branch_b, 130)
            .expect("branch B must hit sys_prompt");
        assert_eq!(hit_b.checkpoint_id, ck_sys);
        assert_eq!(hit_b.matched_tokens, 6_000);
        assert_eq!(hit_b.slot_affinity, Some(1));

        // Exact equal-length prompt leaves >= 1 uncached token, falling back to strict prefix ck_sys!
        let hit_strict = tree
            .lookup_longest_prefix(&turn1, 140)
            .expect("strict lookup on turn1 should hit sys_prompt");
        assert_eq!(hit_strict.checkpoint_id, ck_sys);
        assert_eq!(hit_strict.matched_tokens, 6_000);

        // Unrelated token mismatch returns None (zero hash-collision risk!).
        assert!(tree.lookup_longest_prefix(&[999, 998, 997], 150).is_none());
    }

    #[test]
    fn lru_eviction_respects_entry_byte_caps_and_pins_and_coalesces_nodes() {
        let mut tree = RadixPrefixTree::new(2, 1000);
        let a = tree.insert(mk_req(&[1, 2, 3, 4], Some(0), 400, 10));
        let b = tree.insert(mk_req(&[1, 2, 5, 6], Some(1), 400, 20));
        let ck_a = a.checkpoint_id.unwrap();
        let ck_b = b.checkpoint_id.unwrap();

        // Touch A so B becomes LRU!
        let hit = tree.lookup_longest_prefix(&[1, 2, 3, 4, 99], 30).unwrap();
        assert_eq!(hit.checkpoint_id, ck_a);

        // Inserting C triggers LRU eviction of B (returns ck_b for runner `evict_slot`).
        let c = tree.insert(mk_req(&[7, 8, 9], Some(2), 400, 40));
        let ck_c = c.checkpoint_id.unwrap();
        assert_eq!(c.evicted.len(), 1);
        assert_eq!(c.evicted[0].checkpoint_id, ck_b);
        assert_eq!(c.evicted[0].slot_affinity, Some(1));
        assert_eq!(tree.len(), 2);
        assert_eq!(tree.total_bytes(), 800);

        // Pin A and C -> inserting D fails gracefully without evicting pinned entries!
        assert!(tree.pin(ck_a));
        assert!(tree.pin(ck_c));
        let d_blocked = tree.insert(mk_req(&[10, 11], Some(3), 400, 50));
        assert!(d_blocked.checkpoint_id.is_none());
        assert!(d_blocked.evicted.is_empty());
        assert_eq!(tree.len(), 2);

        // Unpin C -> byte cap (700 + 400 > 1000) evicts C while keeping pinned A!
        tree.unpin(ck_c);
        let d_ok = tree.insert(mk_req(&[10, 11], Some(3), 600, 60));
        assert!(d_ok.checkpoint_id.is_some());
        assert_eq!(d_ok.evicted.len(), 1);
        assert_eq!(d_ok.evicted[0].checkpoint_id, ck_c);
        assert_eq!(tree.total_bytes(), 1000);

        // Clear/remove collapses arena node count back to root (1 node).
        tree.unpin(ck_a);
        tree.remove_checkpoint(ck_a);
        tree.remove_checkpoint(d_ok.checkpoint_id.unwrap());
        assert!(tree.is_empty());
        assert_eq!(tree.stats().node_count, 1);
        assert_eq!(tree.total_bytes(), 0);
    }

    #[test]
    fn idle_offload_collector_skips_pinned_and_marks_offloaded() {
        let mut tree = RadixPrefixTree::new(8, 10_000);
        let ck1 = tree.insert(mk_req(&[1, 2], Some(0), 500, 1_000)).checkpoint_id.unwrap();
        let ck2 = tree.insert(mk_req(&[3, 4], Some(1), 500, 1_500)).checkpoint_id.unwrap();
        let _ck3 = tree.insert(mk_req(&[5, 6], Some(2), 500, 9_500)).checkpoint_id.unwrap();
        assert!(tree.pin(ck1));

        let idle = tree.collect_idle_checkpoints(10_000, 5_000, 4);
        // ck1 is pinned, ck3 is only 500ms idle -> ONLY ck2 is offloaded!
        assert_eq!(idle.len(), 1);
        assert_eq!(idle[0].checkpoint_id, ck2);
        assert_eq!(idle[0].idle_ms, 8_500);
        assert_eq!(tree.stats().offloaded_ddr_entries, 1);
        assert_eq!(tree.stats().live_hbm_entries, 2);

        // Second sweep does not double-offload ck2!
        assert!(tree.collect_idle_checkpoints(10_100, 5_000, 4).is_empty());

        // Touching ck2 reports `offloaded_to_ddr = true` once and promotes it back to HBM.
        let hit = tree.lookup_longest_prefix(&[3, 4, 99], 10_200).unwrap();
        assert_eq!(hit.checkpoint_id, ck2);
        assert!(hit.offloaded_to_ddr);
        assert_eq!(tree.stats().offloaded_ddr_entries, 0);
    }

    #[test]
    fn p1_1_refuses_replacing_pinned_checkpoint_with_different_id_and_preserves_same_id_pin() {
        let mut tree = RadixPrefixTree::new(4, 10_000);
        let path = [10u32, 20, 30, 40];
        let mut r1 = mk_req(&path, Some(0), 500, 10);
        r1.checkpoint_id = Some(101);
        assert_eq!(tree.insert(r1).checkpoint_id, Some(101));
        assert!(tree.pin(101));

        // Concurrent request finishes at the exact same path with a DIFFERENT checkpoint ID (102):
        // MUST refuse replacement so 101 stays live & un-evicted, and pin is NEVER leaked onto 102!
        let mut r2 = mk_req(&path, Some(1), 500, 20);
        r2.checkpoint_id = Some(102);
        let res2 = tree.insert(r2);
        assert_eq!(res2.checkpoint_id, None);
        assert_eq!(res2.replaced_checkpoint_id, None);
        assert!(res2.evicted.is_empty());
        let hit = tree.lookup_longest_prefix(&[10, 20, 30, 40, 50], 25).unwrap();
        assert_eq!(hit.checkpoint_id, 101);

        // Refreshing the SAME checkpoint ID (101) succeeds AND retains its active pin.
        let mut r_same = mk_req(&path, Some(0), 600, 30);
        r_same.checkpoint_id = Some(101);
        let res_same = tree.insert(r_same);
        assert_eq!(res_same.checkpoint_id, Some(101));
        assert_eq!(res_same.replaced_checkpoint_id, None);
        assert_eq!(tree.total_bytes(), 600);

        // Once 101 is unpinned, it returns to `lru_unpinned` and CAN be replaced by 102 cleanly.
        tree.unpin(101);
        let mut r3 = mk_req(&path, Some(1), 500, 40);
        r3.checkpoint_id = Some(102);
        let res3 = tree.insert(r3);
        assert_eq!(res3.checkpoint_id, Some(102));
        assert_eq!(res3.replaced_checkpoint_id, Some(101));
        assert_eq!(tree.total_bytes(), 500);
        // Verify 102 is NOT leaked-pinned: it must be evictable under capacity=1!
        let mut t_small = RadixPrefixTree::new(1, 10_000);
        let mut s1 = mk_req(&path, Some(0), 500, 1);
        s1.checkpoint_id = Some(1);
        t_small.insert(s1);
        assert!(t_small.pin(1));
        let mut s2 = mk_req(&path, Some(0), 500, 2);
        s2.checkpoint_id = Some(2);
        assert_eq!(t_small.insert(s2).checkpoint_id, None);
        t_small.unpin(1);
        let mut s2b = mk_req(&path, Some(0), 500, 3);
        s2b.checkpoint_id = Some(2);
        assert_eq!(t_small.insert(s2b).checkpoint_id, Some(2));
        let s3 = t_small.insert(mk_req(&[99, 98], Some(0), 500, 4));
        assert_eq!(s3.evicted.len(), 1);
        assert_eq!(s3.evicted[0].checkpoint_id, 2);
    }

    #[test]
    fn p1_2_generation_mismatch_auto_clears_and_p2_9_unmark_offloaded() {
        let mut tree = RadixPrefixTree::new(4, 10_000);
        let mut r = mk_req(&[1, 2, 3], Some(0), 400, 100);
        r.checkpoint_id = Some(1);
        assert_eq!(tree.insert_for_gen(r, 0).checkpoint_id, Some(1));
        assert!(tree.pin_for_gen(1, 0));

        // Runner restarts -> generation 1 lookup auto-clears generation 0 entries!
        assert!(tree.lookup_longest_prefix_for_gen(&[1, 2, 3, 4], 200, 1).is_none());
        assert_eq!(tree.generation(), 1);
        assert!(tree.is_empty());

        // New runner reuses checkpoint_id = 1 at gen 1 and pins it.
        let mut r_new = mk_req(&[7, 8, 9], Some(0), 400, 210);
        r_new.checkpoint_id = Some(1);
        assert_eq!(tree.insert_for_gen(r_new, 1).checkpoint_id, Some(1));
        assert!(tree.pin_for_gen(1, 1));

        // Stale gen-0 guard unpin MUST NOT unpin gen-1's checkpoint 1!
        tree.unpin_for_gen(1, 0);
        assert!(tree.collect_idle_checkpoints_for_gen(99_999, 1_000, 4, 1).is_empty());

        // NIT 1: stale gen-0 lookup/insert/collect MUST NOT roll back or wipe gen-1 entries!
        assert!(!tree.sync_generation(0));
        assert_eq!(tree.generation(), 1);
        assert!(tree.lookup_longest_prefix_for_gen(&[7, 8, 9, 10], 220, 0).is_none());
        let mut stale_ins = mk_req(&[4, 5, 6], Some(0), 100, 225);
        stale_ins.checkpoint_id = Some(99);
        assert_eq!(tree.insert_for_gen(stale_ins, 0).checkpoint_id, None);
        assert!(tree.collect_idle_checkpoints_for_gen(99_999, 1_000, 4, 0).is_empty());
        assert!(tree.contains_checkpoint_for_gen(1, 1));
        assert!(!tree.contains_checkpoint_for_gen(1, 0));

        // P2-N2: refused insert when checkpoint_id=1 is pinned at another path leaves contains==true!
        let mut ext_same = mk_req(&[7, 8, 9, 10], Some(0), 500, 230);
        ext_same.checkpoint_id = Some(1);
        assert_eq!(tree.insert_for_gen(ext_same, 1).checkpoint_id, None);
        assert!(tree.contains_checkpoint_for_gen(1, 1));

        // Real gen-1 unpin lets idle sweeper pick it, and P2-9 unmark reverts failed send!
        tree.unpin_for_gen(1, 1);
        let idle = tree.collect_idle_checkpoints_for_gen(99_999, 1_000, 4, 1);
        assert_eq!(idle.len(), 1);
        assert_eq!(tree.stats().offloaded_ddr_entries, 1);
        assert!(!tree.unmark_offloaded_for_gen(1, 0)); // wrong gen rejected
        assert!(tree.unmark_offloaded_for_gen(1, 1));
        assert_eq!(tree.stats().offloaded_ddr_entries, 0);
        assert_eq!(tree.stats().idle_offloads, 0);
    }

    #[test]
    fn swarm_shared_prefix_pinning_protects_hot_prefixes_and_tracks_hits() {
        let mut tree = RadixPrefixTree::new(2, 2_000);
        let shared_repo: Vec<u32> = (100..=2_147).collect();
        let ck_shared = tree
            .insert(mk_req(&shared_repo, Some(0), 1_000, 100))
            .checkpoint_id
            .unwrap();
        let ck_cold = tree
            .insert(mk_req(&[1, 2, 3, 4], Some(1), 500, 110))
            .checkpoint_id
            .unwrap();

        // 24 concurrent swarm agents pin the same shared repository prefix!
        for slot_id in 0..24usize {
            let pins = tree
                .pin_shared_prefix(ck_shared, slot_id)
                .expect("shared checkpoint must exist");
            assert_eq!(pins, (slot_id + 1) as u32);
        }
        // Idempotent re-pinning of an already-pinned slot does not double-count or inflate hits!
        assert_eq!(tree.pin_shared_prefix(ck_shared, 5), Some(24));
        assert_eq!(tree.shared_prefix_pin_count(ck_shared), 24);
        let st = tree.stats();
        assert_eq!(st.swarm_shared_hits, 23);
        assert_eq!(st.active_shared_prefix_nodes, 1);
        assert_eq!(st.active_shared_slot_pins, 24);

        // Under LRU + idle pressure, cold unpinned prefix is evicted/offloaded, NEVER ck_shared!
        let idle = tree.collect_idle_checkpoints(100_000, 5_000, 8);
        assert_eq!(idle.len(), 1);
        assert_eq!(idle[0].checkpoint_id, ck_cold);

        let ins_other = tree.insert(mk_req(&[77, 88, 99], Some(2), 1_000, 200));
        assert!(ins_other.checkpoint_id.is_some());
        assert_eq!(ins_other.evicted.len(), 1);
        assert_eq!(ins_other.evicted[0].checkpoint_id, ck_cold);

        // Unpinning 23 slots still protects ck_shared; unpinning the 24th makes it evictable again.
        for slot_id in 0..23usize {
            assert_eq!(
                tree.unpin_shared_prefix(ck_shared, slot_id),
                (23 - slot_id) as u32
            );
        }
        // Double-unpin of already released slot is a safe no-op.
        assert_eq!(tree.unpin_shared_prefix(ck_shared, 0), 1);
        assert_eq!(tree.stats().active_shared_prefix_nodes, 0);
        assert_eq!(tree.stats().active_shared_slot_pins, 1);

        // Pin the second entry too; ck_shared still has 1 pin so inserting a 3rd fails gracefully.
        let ck_other = ins_other.checkpoint_id.unwrap();
        assert!(tree.pin(ck_other));
        assert!(tree.insert(mk_req(&[55, 66], Some(3), 500, 210)).checkpoint_id.is_none());

        // Release final swarm slot 23 -> ck_shared returns to LRU and can be evicted cleanly!
        assert_eq!(tree.unpin_shared_prefix(ck_shared, 23), 0);
        let ins_final = tree.insert(mk_req(&[55, 66], Some(3), 500, 220));
        assert!(ins_final.checkpoint_id.is_some());
        assert_eq!(ins_final.evicted.len(), 1);
        assert_eq!(ins_final.evicted[0].checkpoint_id, ck_shared);
        // Generation-fenced pin/unpin rejects stale generations safely.
        assert!(tree.sync_generation(2));
        assert!(tree.pin_shared_prefix_for_gen(ck_other, 0, 1).is_none());
        assert_eq!(tree.unpin_shared_prefix_for_gen(ck_other, 0, 1), 0);
    }

    #[test]
    fn prefix_tok_cache_exact_partial_anchor_fail_closed_and_lru() {
        // Synthetic whitespace tokenizer: 1 token per word/newline with exact byte offsets.
        let tok_with_offsets = |s: &str| -> (Vec<u32>, Vec<(usize, usize)>) {
            let mut ids = Vec::new();
            let mut offs = Vec::new();
            let mut i = 0usize;
            let bytes = s.as_bytes();
            while i < bytes.len() {
                let start = i;
                if bytes[i] == b'\n' || bytes[i] == b' ' {
                    i += 1;
                } else {
                    while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b' ' {
                        i += 1;
                    }
                }
                let piece = &s[start..i];
                let id = (fnv1a_64(piece.as_bytes()) % 50_000) as u32 + 1;
                ids.push(id);
                offs.push((start, i));
            }
            (ids, offs)
        };

        let mut cache = PrefixTokenizationCache::new(4, 256);
        let mut base = String::new();
        for line in 0..40 {
            base.push_str(&format!("line {line:02} alpha beta gamma delta\n"));
        }
        let prompt_a = format!("{base}question alpha one two three");
        let prompt_b = format!("{base}question beta four five six");
        let (ids_a, offs_a) = tok_with_offsets(&prompt_a);
        let (ids_b_ref, _) = tok_with_offsets(&prompt_b);

        // Cold miss -> insert.
        assert!(matches!(cache.lookup(&prompt_a), PrefixTokLookup::Miss));
        cache.insert(&prompt_a, ids_a.clone(), Some(offs_a));
        assert_eq!(cache.len(), 1);

        // Exact hit returns identical token IDs.
        match cache.lookup(&prompt_a) {
            PrefixTokLookup::ExactHit(hit) => assert_eq!(&*hit, &ids_a),
            other => panic!("expected ExactHit, got {other:?}"),
        }

        // Warm prefix hit plans a short verified tail splice.
        match cache.lookup(&prompt_b) {
            PrefixTokLookup::PrefixPlan(plan) => {
                assert!(
                    plan.anchor_byte > base.len() / 2,
                    "anchor_byte={} should reuse majority of shared prefix {}",
                    plan.anchor_byte,
                    base.len()
                );
                let (tail_ids, tail_offs) = tok_with_offsets(&prompt_b[plan.anchor_byte..]);
                let merged = plan
                    .verify_and_merge(&tail_ids)
                    .expect("anchor verification must pass");
                assert_eq!(merged, ids_b_ref);
                let merged_offs = plan
                    .merge_offsets(&tail_offs, prompt_b.len())
                    .expect("merged offsets must validate");
                assert_eq!(merged_offs.len(), merged.len());
                cache.record_prefix_hit(plan.anchor_byte);

                // Corrupting a single anchor token MUST fail closed (`None`).
                let mut bad_tail = tail_ids.clone();
                bad_tail[0] ^= 0x1234;
                assert!(plan.verify_and_merge(&bad_tail).is_none());
            }
            other => panic!("expected PrefixPlan, got {other:?}"),
        }

        let st = cache.stats();
        assert_eq!(st.exact_hits, 1);
        assert_eq!(st.prefix_hits, 1);
        assert!(st.saved_input_bytes > base.len() as u64);

        // Bounded LRU eviction honors max_entries=4 cleanly.
        for k in 0..8usize {
            let s = format!("unique entry {k} {}", "payload ".repeat(20));
            let (ids, offs) = tok_with_offsets(&s);
            cache.insert(&s, ids, Some(offs));
        }
        assert_eq!(cache.len(), 4);
    }
}
