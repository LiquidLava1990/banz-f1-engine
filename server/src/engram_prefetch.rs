//! First-Class Engram Conditional-Memory Host Prefetch Planner for Banz F1 Engine.
//!
//! Engram models (DeepSeek-V4 Engram, Qwen Engram) store massive multi-head N-gram
//! conditional-memory tables in pinned Host RAM. The instant token IDs enter a step:
//! 1. Host CPU computes deterministic multi-head N-gram rolling hashes (`bigram`, `trigram`,
//!    `4-gram` mod `table_rows` with per-head odd prime multipliers).
//! 2. Unique `(head, row)` lookups per Engram layer `L` are deduplicated, sorted by host-RAM
//!    offset, and coalesced into contiguous `PdmaTransferDesc` descriptors targeting
//!    `SCAL_PDMA_TX_DATA_GROUP`.
//! 3. Direct-SCAL schedules layer `L`'s async PDMA transfer to issue while layer `L-1` executes
//!    on MME+TPC — hiding PCIe transfer latency completely (ZERO PCIe stall).

use std::collections::BTreeMap;
use std::fmt;

use crate::model_registry::EngramConfig;

/// Canonical Habana Gaudi 2 SCAL engine group used for async host-to-device Engram prefetches.
pub const SCAL_PDMA_TX_DATA_GROUP: &str = "SCAL_PDMA_TX_DATA_GROUP";

/// Default maximum contiguous byte length per coalesced PDMA descriptor (64 KiB).
pub const DEFAULT_MAX_COALESCE_BYTES: usize = 64 * 1024;

/// Explicit missing-context sentinel padding token ID (`u32::MAX`).
/// Prevents silently padding left context with token ID `0`, which is a real vocab token (`P0-12`).
pub const DEFAULT_PAD_TOKEN_SENTINEL: u32 = u32::MAX;

/// Distinct odd mixing salts for bigram (2), trigram (3), and 4-gram (4) hashes.
const ORDER_SALT_BIGRAM: u64 = 0xD6E8_FEB8_6659_FD93;
const ORDER_SALT_TRIGRAM: u64 = 0xA5A3_564E_27F8_862D;
const ORDER_SALT_4GRAM: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_FINALIZER: u64 = 0xBF58_476D_1CE4_E5B9;

/// Errors produced during Engram layout construction or prefetch planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngramError {
    InvalidConfig(String),
    UnsupportedOrder(usize),
    Overflow,
}

impl fmt::Display for EngramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid Engram layout: {msg}"),
            Self::UnsupportedOrder(n) => {
                write!(f, "unsupported N-gram order {n}; expected 2, 3, or 4")
            }
            Self::Overflow => write!(f, "Engram host address or size overflowed u64"),
        }
    }
}

impl std::error::Error for EngramError {}

/// Host-RAM memory layout for multi-layer, multi-head Engram conditional memory tables.
///
/// Memory layout is row-major `[engram_layer_idx][head_idx][table_row][head_dim * element_bytes]`,
/// ensuring adjacent rows within a head sit contiguously in pinned host RAM for PDMA coalescing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramTableLayout {
    pub base_host_va: u64,
    pub engram_layers: Vec<u32>,
    pub table_rows: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub element_bytes: usize,
    pub ngram_orders: Vec<usize>,
    pub head_primes: Vec<u64>,
    pub max_coalesce_bytes: usize,
    /// Explicit token ID used to pad missing left context (`DEFAULT_PAD_TOKEN_SENTINEL` by default).
    pub pad_token_id: u32,
}

impl EngramTableLayout {
    /// Builds a validated `EngramTableLayout` from a `ModelSpec`'s `EngramConfig`.
    /// Mirrors full `validate_engram` checks so direct callers cannot construct malformed layouts.
    pub fn from_config(cfg: &EngramConfig, base_host_va: u64) -> Result<Self, EngramError> {
        if cfg.engram_layers.is_empty() {
            return Err(EngramError::InvalidConfig(
                "engram_layers must not be empty".into(),
            ));
        }
        let mut prev_layer: Option<u32> = None;
        for &layer in &cfg.engram_layers {
            if let Some(p) = prev_layer
                && layer <= p
            {
                return Err(EngramError::InvalidConfig(
                    "engram_layers must be strictly ascending and unique".into(),
                ));
            }
            prev_layer = Some(layer);
        }
        if cfg.table_rows == 0 {
            return Err(EngramError::InvalidConfig("table_rows must be > 0".into()));
        }
        if cfg.num_heads == 0 || cfg.num_heads > 16 {
            return Err(EngramError::InvalidConfig(format!(
                "num_heads={} must be in 1..=16",
                cfg.num_heads
            )));
        }
        if cfg.head_dim == 0 || !cfg.head_dim.is_multiple_of(16) {
            return Err(EngramError::InvalidConfig(format!(
                "head_dim={} must be a non-zero multiple of 16",
                cfg.head_dim
            )));
        }
        if !matches!(cfg.element_bytes, 1 | 2 | 4) {
            return Err(EngramError::InvalidConfig(format!(
                "element_bytes={} must be 1, 2, or 4",
                cfg.element_bytes
            )));
        }
        if cfg.ngram_orders.is_empty() {
            return Err(EngramError::InvalidConfig(
                "ngram_orders must not be empty".into(),
            ));
        }
        for &order in &cfg.ngram_orders {
            if !(2..=4).contains(&order) {
                return Err(EngramError::UnsupportedOrder(order));
            }
        }
        if cfg.head_primes.len() < cfg.num_heads {
            return Err(EngramError::InvalidConfig(
                "head_primes length < num_heads".into(),
            ));
        }
        for &prime in cfg.head_primes.iter().take(cfg.num_heads) {
            if prime < 3 || prime.is_multiple_of(2) {
                return Err(EngramError::InvalidConfig(format!(
                    "head prime {prime} must be an odd integer >= 3"
                )));
            }
        }
        let row_bytes = cfg
            .head_dim
            .checked_mul(cfg.element_bytes)
            .ok_or(EngramError::Overflow)?;
        if u32::try_from(row_bytes).is_err() {
            return Err(EngramError::Overflow);
        }

        let layout = Self {
            base_host_va,
            engram_layers: cfg.engram_layers.clone(),
            table_rows: cfg.table_rows,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            element_bytes: cfg.element_bytes,
            ngram_orders: cfg.ngram_orders.clone(),
            head_primes: cfg.head_primes[..cfg.num_heads].to_vec(),
            max_coalesce_bytes: DEFAULT_MAX_COALESCE_BYTES,
            pad_token_id: DEFAULT_PAD_TOKEN_SENTINEL,
        };
        // Verify no u64 overflow in total address space & respect max_host_ram_bytes
        let total = layout.total_host_bytes().ok_or(EngramError::Overflow)?;
        if total > cfg.max_host_ram_bytes {
            return Err(EngramError::InvalidConfig(format!(
                "Engram host table size {total} exceeds max_host_ram_bytes={}",
                cfg.max_host_ram_bytes
            )));
        }
        if base_host_va.checked_add(total).is_none() {
            return Err(EngramError::Overflow);
        }
        Ok(layout)
    }

    /// Overrides the explicit missing-context padding token ID (e.g., from `ModelSpec::pad_token_id`).
    pub fn with_pad_token_id(mut self, pad_token_id: u32) -> Self {
        self.pad_token_id = pad_token_id;
        self
    }

    #[inline]
    pub const fn row_bytes(&self) -> usize {
        self.head_dim * self.element_bytes
    }

    #[inline]
    pub fn head_table_bytes(&self) -> Option<u64> {
        (self.table_rows as u64).checked_mul(self.row_bytes() as u64)
    }

    #[inline]
    pub fn layer_table_bytes(&self) -> Option<u64> {
        (self.num_heads as u64).checked_mul(self.head_table_bytes()?)
    }

    #[inline]
    pub fn total_host_bytes(&self) -> Option<u64> {
        (self.engram_layers.len() as u64).checked_mul(self.layer_table_bytes()?)
    }

    /// Computes exact host-RAM byte offset relative to `base_host_va` for `(layer_slot, head, row)`.
    #[inline]
    pub fn row_host_offset(&self, layer_slot: usize, head: usize, row: usize) -> Option<u64> {
        let layer_off = (layer_slot as u64).checked_mul(self.layer_table_bytes()?)?;
        let head_off = (head as u64).checked_mul(self.head_table_bytes()?)?;
        let row_off = (row as u64).checked_mul(self.row_bytes() as u64)?;
        layer_off.checked_add(head_off)?.checked_add(row_off)
    }

    /// Deterministic N-gram rolling hash for a single window (`bigram`, `trigram`, or `4-gram`)
    /// modulo `table_rows`, parameterized by `head_prime` and `layer_id`.
    #[inline]
    pub fn hash_ngram_row(&self, layer_id: u32, head: usize, order: usize, window: &[u32]) -> usize {
        let order_salt = match order {
            2 => ORDER_SALT_BIGRAM,
            3 => ORDER_SALT_TRIGRAM,
            4 => ORDER_SALT_4GRAM,
            _ => ORDER_SALT_4GRAM ^ (order as u64),
        };
        let prime = self.head_primes[head];
        let layer_mix = (layer_id as u64).wrapping_add(1).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mut acc = order_salt ^ prime.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ layer_mix;
        for &tok in window {
            acc = acc.wrapping_mul(prime).wrapping_add((tok as u64).wrapping_add(1));
            acc ^= acc >> 29;
        }
        acc = acc.wrapping_mul(MIX_FINALIZER);
        acc ^= acc >> 32;
        (acc % (self.table_rows as u64)) as usize
    }

    /// Plans deterministic host-CPU N-gram hashes and coalesced Direct-SCAL async PDMA
    /// descriptors for every Engram layer `L` in a linear step.
    ///
    /// - `history_tail`: up to 3 preceding tokens from the sequence so single-token decode
    ///   steps compute exact boundary-crossing bigrams, trigrams, and 4-grams.
    /// - `step_tokens`: token IDs entering the current step (length 1 for AR, `1+K` for spec,
    ///   `B_diff` for block-diffusion, or prefill chunk length).
    pub fn plan_step_prefetch(
        &self,
        step_id: u64,
        history_tail: &[u32],
        step_tokens: &[u32],
    ) -> EngramPrefetchPlan {
        // Concatenate up to 3 trailing history tokens with current step tokens for exact N-grams.
        let tail_take = history_tail.len().min(3);
        let tail_slice = &history_tail[history_tail.len() - tail_take..];
        let mut stream = Vec::with_capacity(tail_slice.len() + step_tokens.len());
        stream.extend_from_slice(tail_slice);
        stream.extend_from_slice(step_tokens);

        let mut windows = Vec::with_capacity(step_tokens.len());
        for token_pos in 0..step_tokens.len() {
            let stream_idx = tail_slice.len() + token_pos;
            let mut win = [self.pad_token_id; 4];
            for back in 0..4 {
                win[3 - back] = if stream_idx >= back {
                    stream[stream_idx - back]
                } else {
                    self.pad_token_id
                };
            }
            windows.push(win);
        }
        self.build_plan_from_windows(step_id, &windows)
    }

    /// Plans deterministic Engram prefetches for `DSpark` tree-speculative verification where
    /// node `i` hashes along its tree ancestry (`[..., grandparent, parent, token_ids[i]]`)
    /// rather than linear `i - 1`.
    ///
    /// - `parent_indices`: parent node index for each tree node (`< 0` connects to `history_tail`).
    /// - `token_ids`: candidate token ID at each tree node.
    /// - `history_tail`: preceding committed context tokens (up to last 3 used at tree root).
    pub fn plan_step_tree(
        &self,
        parent_indices: &[i32],
        token_ids: &[u32],
        history_tail: &[u32],
    ) -> EngramPrefetchPlan {
        self.plan_step_tree_with_id(0, parent_indices, token_ids, history_tail)
    }

    /// Fallible variant of [`Self::plan_step_tree_with_id`] that rejects mismatched
    /// `parent_indices.len() != token_ids.len()` and guards against arbitrary ancestor cycles
    /// (self-loops, 2-cycles, 3-cycles) via visited tracking.
    pub fn try_plan_step_tree_with_id(
        &self,
        step_id: u64,
        parent_indices: &[i32],
        token_ids: &[u32],
        history_tail: &[u32],
    ) -> Result<EngramPrefetchPlan, EngramError> {
        if parent_indices.len() != token_ids.len() {
            return Err(EngramError::InvalidConfig(format!(
                "parent_indices.len()={} != token_ids.len()={}",
                parent_indices.len(),
                token_ids.len()
            )));
        }
        let n = token_ids.len();
        let mut windows = Vec::with_capacity(n);

        for i in 0..n {
            let mut win = [self.pad_token_id; 4];
            win[3] = token_ids[i];

            let mut cur_node: Option<usize> = Some(i);
            let mut visited = [usize::MAX; 4];
            visited[0] = i;
            let mut visited_len: usize = 1;
            let mut hist_back: usize = 0;

            for slot in (0..3).rev() {
                if let Some(node) = cur_node {
                    let p = parent_indices[node];
                    if p >= 0 && (p as usize) < n {
                        let parent_idx = p as usize;
                        // Cycle guard: reject self-loops, 2-cycles, 3-cycles cleanly.
                        if !visited[..visited_len].contains(&parent_idx) {
                            visited[visited_len] = parent_idx;
                            visited_len += 1;
                            win[slot] = token_ids[parent_idx];
                            cur_node = Some(parent_idx);
                            continue;
                        }
                    }
                    // Reached root or detected cycle -> step backward into committed history_tail.
                    cur_node = None;
                }
                if hist_back < history_tail.len() {
                    win[slot] = history_tail[history_tail.len() - 1 - hist_back];
                    hist_back += 1;
                } else {
                    win[slot] = self.pad_token_id;
                }
            }
            windows.push(win);
        }

        Ok(self.build_plan_from_windows(step_id, &windows))
    }

    /// Same as [`Self::plan_step_tree`] with an explicit `step_id`.
    /// Returns an empty plan if `parent_indices.len() != token_ids.len()`.
    pub fn plan_step_tree_with_id(
        &self,
        step_id: u64,
        parent_indices: &[i32],
        token_ids: &[u32],
        history_tail: &[u32],
    ) -> EngramPrefetchPlan {
        self.try_plan_step_tree_with_id(step_id, parent_indices, token_ids, history_tail)
            .unwrap_or_else(|_| self.build_plan_from_windows(step_id, &[]))
    }

    fn build_plan_from_windows(&self, step_id: u64, windows: &[[u32; 4]]) -> EngramPrefetchPlan {
        let row_bytes = self.row_bytes();
        let row_bytes_u64 = row_bytes as u64;
        let max_u32_rows = ((u32::MAX as usize) / row_bytes.max(1)).max(1);
        let max_coalesce_rows = (self.max_coalesce_bytes / row_bytes.max(1))
            .clamp(1, max_u32_rows);

        let mut layers = Vec::with_capacity(self.engram_layers.len());
        let mut total_raw_lookups = 0usize;
        let mut total_unique_rows = 0usize;
        let mut total_pdma_transfers = 0usize;
        let mut total_transfer_bytes = 0u64;

        for (layer_slot, &target_layer) in self.engram_layers.iter().enumerate() {
            // Collect all (token_pos, order, head) -> (head, row) lookups and deduplicate via BTreeMap.
            let mut raw_entries: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(
                windows.len() * self.ngram_orders.len() * self.num_heads,
            );
            let mut unique_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();

            for (token_pos, win) in windows.iter().enumerate() {
                for &order in &self.ngram_orders {
                    let slice = &win[4 - order..4];
                    for head in 0..self.num_heads {
                        let row = self.hash_ngram_row(target_layer, head, order, slice);
                        raw_entries.push((token_pos, order, head, row));
                        unique_map.entry((head, row)).or_insert(0);
                    }
                }
            }

            // Assign deterministic staging buffer slot indices in sorted (head, row) order.
            for (slot_idx, slot_val) in unique_map.values_mut().enumerate() {
                *slot_val = slot_idx;
            }

            let gather_indices: Vec<EngramGatherIndex> = raw_entries
                .iter()
                .map(|&(token_pos, ngram_order, head_index, row_index)| EngramGatherIndex {
                    token_pos,
                    ngram_order,
                    head_index,
                    row_index,
                    staging_slot: unique_map[&(head_index, row_index)],
                })
                .collect();

            // Coalesce adjacent rows within the same head into contiguous PDMA descriptors!
            let unique_keys: Vec<(usize, usize)> = unique_map.keys().copied().collect();
            let mut pdma_descriptors = Vec::new();
            let mut idx = 0usize;
            while idx < unique_keys.len() {
                let (head, first_row) = unique_keys[idx];
                let first_slot = unique_map[&(head, first_row)];
                let mut run_len = 1usize;
                while idx + run_len < unique_keys.len() && run_len < max_coalesce_rows {
                    let (next_head, next_row) = unique_keys[idx + run_len];
                    if next_head == head && next_row == first_row + run_len {
                        run_len += 1;
                    } else {
                        break;
                    }
                }
                let host_offset_bytes = self
                    .row_host_offset(layer_slot, head, first_row)
                    .expect("validated layout cannot overflow");
                let transfer_bytes_usize = run_len
                    .checked_mul(row_bytes)
                    .expect("coalesced transfer bytes cannot overflow usize");
                let transfer_bytes = u32::try_from(transfer_bytes_usize)
                    .expect("coalesced transfer bytes capped within u32");
                let device_staging_offset_bytes = (first_slot as u64) * row_bytes_u64;
                pdma_descriptors.push(PdmaTransferDesc {
                    host_va: self.base_host_va + host_offset_bytes,
                    host_offset_bytes,
                    device_staging_offset_bytes,
                    transfer_bytes,
                    head_index: head,
                    first_row_index: first_row,
                    num_rows: run_len,
                    scal_engine_group: SCAL_PDMA_TX_DATA_GROUP,
                });
                idx += run_len;
            }

            let layer_raw = gather_indices.len();
            let layer_unique = unique_keys.len();
            let layer_transfers = pdma_descriptors.len();
            let layer_bytes: u64 = pdma_descriptors
                .iter()
                .map(|d| u64::from(d.transfer_bytes))
                .sum();

            total_raw_lookups += layer_raw;
            total_unique_rows += layer_unique;
            total_pdma_transfers += layer_transfers;
            total_transfer_bytes += layer_bytes;

            layers.push(LayerPrefetchPlan {
                target_layer,
                issue_during_layer: target_layer.checked_sub(1),
                gather_indices,
                pdma_descriptors,
                raw_lookups: layer_raw,
                unique_rows: layer_unique,
                coalesced_transfers: layer_transfers,
                total_transfer_bytes: layer_bytes,
            });
        }

        EngramPrefetchPlan {
            step_id,
            num_tokens: windows.len(),
            layers,
            total_raw_lookups,
            total_unique_rows,
            total_pdma_transfers,
            total_transfer_bytes,
        }
    }
}

/// Maps one `(token_pos, ngram_order, head_index)` lookup to its deduplicated device staging slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramGatherIndex {
    pub token_pos: usize,
    pub ngram_order: usize,
    pub head_index: usize,
    pub row_index: usize,
    pub staging_slot: usize,
}

/// Coalesced Direct-SCAL async PDMA transfer descriptor from pinned Host RAM to device staging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdmaTransferDesc {
    pub host_va: u64,
    pub host_offset_bytes: u64,
    pub device_staging_offset_bytes: u64,
    pub transfer_bytes: u32,
    pub head_index: usize,
    pub first_row_index: usize,
    pub num_rows: usize,
    pub scal_engine_group: &'static str,
}

/// Per-layer Engram prefetch plan scheduled on `SCAL_PDMA_TX_DATA_GROUP` during layer `L-1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPrefetchPlan {
    /// Transformer layer `L` that consumes the prefetched Engram vectors.
    pub target_layer: u32,
    /// Preceding layer `L-1` during whose MME+TPC compute this async PDMA executes.
    pub issue_during_layer: Option<u32>,
    /// Gather indirection table for the device Engram fusion kernel.
    pub gather_indices: Vec<EngramGatherIndex>,
    /// Sorted, deduplicated, adjacency-coalesced PDMA transfer descriptors.
    pub pdma_descriptors: Vec<PdmaTransferDesc>,
    pub raw_lookups: usize,
    pub unique_rows: usize,
    pub coalesced_transfers: usize,
    pub total_transfer_bytes: u64,
}

/// Complete step-level Engram prefetch plan across all Engram layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramPrefetchPlan {
    pub step_id: u64,
    pub num_tokens: usize,
    pub layers: Vec<LayerPrefetchPlan>,
    pub total_raw_lookups: usize,
    pub total_unique_rows: usize,
    pub total_pdma_transfers: usize,
    pub total_transfer_bytes: u64,
}

// ============================================================================
// Qwen4 PLE Consecutive-Prime Per-Head Host-DDR Layout (`P0-12`)
// ============================================================================

/// Storage dtype of a host-DDR PLE / Engram n-gram embedding table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleStorageDtype {
    Bf16,
    F8E4M3,
    F8E4M3E8M0,
}

impl PleStorageDtype {
    pub fn from_spec_str(s: &str) -> Result<Self, EngramError> {
        match s {
            "BF16" | "bf16" => Ok(Self::Bf16),
            "F8_E4M3" | "FP8_E4M3" | "f8_e4m3" => Ok(Self::F8E4M3),
            "F8_E4M3_E8M0" | "f8_e4m3_e8m0" => Ok(Self::F8E4M3E8M0),
            other => Err(EngramError::InvalidConfig(format!(
                "unsupported PLE storage_dtype {other:?}; expected BF16, F8_E4M3, or F8_E4M3_E8M0"
            ))),
        }
    }

    #[inline]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F8E4M3 | Self::F8E4M3E8M0 => 1,
        }
    }
}

#[inline]
fn mul_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(m)) as u64
}

fn pow_mod_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_mod_u64(acc, base, m);
        }
        base = mul_mod_u64(base, base, m);
        exp >>= 1;
    }
    acc
}

/// Deterministic primality test valid for all `u64` integers (6k +/- 1 wheel + deterministic
/// Miller-Rabin bases for 64-bit integers).
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in SMALL {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    if n < 1_000_000_000 {
        let mut d = 41u64;
        while d.saturating_mul(d) <= n {
            if n.is_multiple_of(d) || n.is_multiple_of(d + 2) {
                return false;
            }
            d += 6;
        }
        return true;
    }
    let d_shift = (n - 1).trailing_zeros();
    let d = (n - 1) >> d_shift;
    for a in SMALL {
        if a >= n {
            continue;
        }
        let mut x = pow_mod_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut witness = true;
        for _ in 1..d_shift {
            x = mul_mod_u64(x, x, n);
            if x == n - 1 {
                witness = false;
                break;
            }
        }
        if witness {
            return false;
        }
    }
    true
}

/// Computes `count` consecutive prime table sizes strictly greater than `ngram_vocab_size_base - 1`
/// (i.e., `>= ngram_vocab_size_base` when `ngram_vocab_size_base >= 2`).
pub fn consecutive_primes_after(
    ngram_vocab_size_base: u64,
    count: usize,
) -> Result<Vec<u64>, EngramError> {
    if count == 0 {
        return Err(EngramError::InvalidConfig(
            "PLE consecutive prime count must be > 0".into(),
        ));
    }
    let mut primes = Vec::with_capacity(count);
    let mut cand = ngram_vocab_size_base.max(2);
    while primes.len() < count {
        if is_prime_u64(cand) {
            primes.push(cand);
        }
        cand = cand.checked_add(1).ok_or(EngramError::Overflow)?;
    }
    Ok(primes)
}

/// PyTorch-style non-negative Euclidean remainder (`value.rem_euclid(modulus)`), guaranteeing
/// output in `[0, modulus)` even when signed 64-bit multiplication overflows to negative (`P0-12`).
#[inline]
pub fn torch_remainder_i64(value: i64, modulus: i64) -> Result<u64, EngramError> {
    if modulus <= 0 {
        return Err(EngramError::InvalidConfig(format!(
            "PLE prime modulus {modulus} must be > 0"
        )));
    }
    Ok(value.rem_euclid(modulus) as u64)
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Qwen4 PLE / prime-sized per-head host-DDR n-gram table layout (`P0-12`).
///
/// Unlike uniform [`EngramTableLayout`], Qwen4 PLE assigns each hash column its own consecutive
/// prime table size starting after `ngram_vocab_size_base - 1`, packs columns contiguously with
/// cumulative `head_row_offsets`, uses signed `i64` seeded multipliers (loadable directly from
/// checkpoint `I64` metadata buffers), computes non-negative PyTorch `rem_euclid` remainders,
/// carries `storage_dtype` (`F8_E4M3` / `BF16`) + `weight_scale_f32` for dequantization, and pads
/// missing left context with an explicit configurable `pad_token_id` (default `u32::MAX` sentinel).
#[derive(Debug, Clone, PartialEq)]
pub struct PlePrimeLayout {
    pub base_host_va: u64,
    pub layer_id: u32,
    pub ngram_orders: Vec<usize>,
    pub heads_per_order: usize,
    /// Per-head consecutive prime table sizes (`len == hash_cols`).
    pub head_table_sizes: Vec<u64>,
    /// Cumulative global row offset for each head table (`len == hash_cols`).
    pub head_row_offsets: Vec<u64>,
    /// Total contiguous rows across all prime-sized head tables.
    pub total_rows: u64,
    /// Signed 64-bit hash multipliers `[col][position]`, loadable from checkpoint `I64` metadata.
    pub multipliers: Vec<Vec<i64>>,
    pub head_dim: usize,
    pub packed_row_bytes: usize,
    pub storage_dtype: PleStorageDtype,
    pub weight_scale_f32: f32,
    /// Explicit missing-context padding token ID (default `DEFAULT_PAD_TOKEN_SENTINEL`).
    pub pad_token_id: u32,
    pub split_ngram_parts: Option<usize>,
    pub rows_per_shard: Option<usize>,
}

impl PlePrimeLayout {
    /// Derives a validated consecutive-prime [`PlePrimeLayout`] from a `ModelSpec`'s [`EngramConfig`]
    /// using a deterministic `seed` for signed odd `i64` multipliers (overrideable via
    /// [`Self::from_checkpoint_metadata`] once checkpoint `I64` buffers are read).
    pub fn from_engram_config(
        cfg: &EngramConfig,
        layer_id: u32,
        base_host_va: u64,
        seed: u64,
        pad_token_id: Option<u32>,
    ) -> Result<Self, EngramError> {
        if cfg.ngram_orders.is_empty() {
            return Err(EngramError::InvalidConfig(
                "ngram_orders must not be empty".into(),
            ));
        }
        for &order in &cfg.ngram_orders {
            if !(2..=4).contains(&order) {
                return Err(EngramError::UnsupportedOrder(order));
            }
        }
        if cfg.num_heads == 0 || cfg.num_heads > 16 {
            return Err(EngramError::InvalidConfig(format!(
                "num_heads={} must be in 1..=16",
                cfg.num_heads
            )));
        }
        if cfg.head_dim == 0 || !cfg.head_dim.is_multiple_of(16) {
            return Err(EngramError::InvalidConfig(format!(
                "head_dim={} must be a non-zero multiple of 16",
                cfg.head_dim
            )));
        }
        let storage_dtype = PleStorageDtype::from_spec_str(&cfg.storage_dtype)?;
        let expected_cols = cfg
            .ngram_orders
            .len()
            .checked_mul(cfg.num_heads)
            .ok_or(EngramError::Overflow)?;
        let hash_cols = cfg.hash_cols.unwrap_or(expected_cols);
        if hash_cols != expected_cols {
            return Err(EngramError::InvalidConfig(format!(
                "hash_cols={hash_cols} does not equal ngram_orders.len() * num_heads = {expected_cols}"
            )));
        }
        let base_vocab = cfg
            .ngram_vocab_size_base
            .unwrap_or(cfg.table_rows) as u64;
        if base_vocab < 2 {
            return Err(EngramError::InvalidConfig(format!(
                "ngram_vocab_size_base={base_vocab} must be >= 2"
            )));
        }
        let head_table_sizes = consecutive_primes_after(base_vocab, hash_cols)?;
        let mut head_row_offsets = Vec::with_capacity(hash_cols);
        let mut cursor = 0u64;
        for &sz in &head_table_sizes {
            head_row_offsets.push(cursor);
            cursor = cursor.checked_add(sz).ok_or(EngramError::Overflow)?;
        }

        let max_order = *cfg.ngram_orders.iter().max().unwrap_or(&2);
        let mut rng = seed ^ (u64::from(layer_id).wrapping_mul(0x94D0_49BB_1331_11EB));
        let mut multipliers = Vec::with_capacity(hash_cols);
        for _ in 0..hash_cols {
            let mut row = Vec::with_capacity(max_order);
            for _ in 0..max_order {
                // Positive odd signed i64 multipliers in [3, i64::MAX].
                let raw = (splitmix64_next(&mut rng) & (i64::MAX as u64)) | 1;
                row.push((raw.max(3)) as i64);
            }
            multipliers.push(row);
        }

        let packed_row_bytes = cfg
            .packed_row_bytes
            .unwrap_or(cfg.head_dim * storage_dtype.element_bytes());
        let weight_scale_f32 = cfg.weight_scale.unwrap_or(1.0);

        Self::from_checkpoint_metadata(
            base_host_va,
            layer_id,
            cfg.ngram_orders.clone(),
            cfg.num_heads,
            head_table_sizes,
            head_row_offsets,
            multipliers,
            cfg.head_dim,
            packed_row_bytes,
            storage_dtype,
            weight_scale_f32,
            pad_token_id.unwrap_or(DEFAULT_PAD_TOKEN_SENTINEL),
            cfg.split_ngram_parts,
            cfg.rows_per_shard,
        )
    }

    /// Constructs a validated [`PlePrimeLayout`] directly from checkpoint `I64` metadata buffers
    /// (`primes` / table sizes, per-head row `offsets`, and signed `i64` `multipliers`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint_metadata(
        base_host_va: u64,
        layer_id: u32,
        ngram_orders: Vec<usize>,
        heads_per_order: usize,
        head_table_sizes: Vec<u64>,
        head_row_offsets: Vec<u64>,
        multipliers: Vec<Vec<i64>>,
        head_dim: usize,
        packed_row_bytes: usize,
        storage_dtype: PleStorageDtype,
        weight_scale_f32: f32,
        pad_token_id: u32,
        split_ngram_parts: Option<usize>,
        rows_per_shard: Option<usize>,
    ) -> Result<Self, EngramError> {
        let expected_cols = ngram_orders
            .len()
            .checked_mul(heads_per_order)
            .ok_or(EngramError::Overflow)?;
        if expected_cols == 0 {
            return Err(EngramError::InvalidConfig(
                "PLE layout requires at least one (order, head) column".into(),
            ));
        }
        if head_table_sizes.len() != expected_cols
            || head_row_offsets.len() != expected_cols
            || multipliers.len() != expected_cols
        {
            return Err(EngramError::InvalidConfig(format!(
                "PLE metadata length mismatch: expected {expected_cols} columns"
            )));
        }
        let max_order = *ngram_orders.iter().max().unwrap_or(&2);
        let mut total_rows = 0u64;
        for col in 0..expected_cols {
            let sz = head_table_sizes[col];
            if sz < 2 || i64::try_from(sz).is_err() || !is_prime_u64(sz) {
                return Err(EngramError::InvalidConfig(format!(
                    "PLE head_table_sizes[{col}]={sz} must be a positive prime fitting in i64"
                )));
            }
            let off = head_row_offsets[col];
            if off < total_rows {
                return Err(EngramError::InvalidConfig(format!(
                    "PLE head_row_offsets[{col}]={off} overlaps previous end {total_rows}"
                )));
            }
            total_rows = off.checked_add(sz).ok_or(EngramError::Overflow)?;
            if multipliers[col].len() < max_order {
                return Err(EngramError::InvalidConfig(format!(
                    "PLE multipliers[{col}].len()={} < max_order={max_order}",
                    multipliers[col].len()
                )));
            }
        }
        if packed_row_bytes < head_dim.saturating_mul(storage_dtype.element_bytes())
            || packed_row_bytes == 0
        {
            return Err(EngramError::InvalidConfig(format!(
                "invalid packed_row_bytes={packed_row_bytes} for head_dim={head_dim} dtype={storage_dtype:?}"
            )));
        }
        if !weight_scale_f32.is_finite() || weight_scale_f32 <= 0.0 {
            return Err(EngramError::InvalidConfig(format!(
                "PLE weight_scale_f32={weight_scale_f32} must be finite and > 0"
            )));
        }
        let total_bytes = total_rows
            .checked_mul(packed_row_bytes as u64)
            .ok_or(EngramError::Overflow)?;
        if base_host_va.checked_add(total_bytes).is_none() {
            return Err(EngramError::Overflow);
        }

        Ok(Self {
            base_host_va,
            layer_id,
            ngram_orders,
            heads_per_order,
            head_table_sizes,
            head_row_offsets,
            total_rows,
            multipliers,
            head_dim,
            packed_row_bytes,
            storage_dtype,
            weight_scale_f32,
            pad_token_id,
            split_ngram_parts,
            rows_per_shard,
        })
    }

    /// Total host-DDR table footprint in bytes across all prime-sized head tables.
    #[inline]
    pub fn total_host_bytes(&self) -> Option<u64> {
        self.total_rows.checked_mul(self.packed_row_bytes as u64)
    }

    /// Total number of `(ngram_order, head)` hash columns (`16` for Qwen4 PLE).
    #[inline]
    pub fn hash_cols(&self) -> usize {
        self.head_table_sizes.len()
    }

    /// Validates this layout against raw `I64` checkpoint buffers loaded from disk.
    pub fn validate_checkpoint_buffers(
        &self,
        ckpt_primes: &[i64],
        ckpt_offsets: &[i64],
        ckpt_multipliers: &[Vec<i64>],
    ) -> Result<(), EngramError> {
        if ckpt_primes.len() != self.head_table_sizes.len()
            || ckpt_offsets.len() != self.head_row_offsets.len()
            || ckpt_multipliers.len() != self.multipliers.len()
        {
            return Err(EngramError::InvalidConfig(
                "checkpoint PLE buffer length mismatch".into(),
            ));
        }
        for i in 0..self.head_table_sizes.len() {
            if ckpt_primes[i] != self.head_table_sizes[i] as i64 {
                return Err(EngramError::InvalidConfig(format!(
                    "checkpoint prime[{i}]={} != layout {}",
                    ckpt_primes[i], self.head_table_sizes[i]
                )));
            }
            if ckpt_offsets[i] != self.head_row_offsets[i] as i64 {
                return Err(EngramError::InvalidConfig(format!(
                    "checkpoint offset[{i}]={} != layout {}",
                    ckpt_offsets[i], self.head_row_offsets[i]
                )));
            }
            if ckpt_multipliers[i] != self.multipliers[i] {
                return Err(EngramError::InvalidConfig(format!(
                    "checkpoint multipliers[{i}] differ from layout"
                )));
            }
        }
        Ok(())
    }

    /// Computes the local per-head row index in `[0, head_table_sizes[col])` using signed `i64`
    /// wrapping multiplier mixing and PyTorch-style non-negative `rem_euclid` remainder.
    pub fn hash_column_local_row(
        &self,
        col: usize,
        window_tokens: &[i64],
    ) -> Result<u64, EngramError> {
        let Some(&prime) = self.head_table_sizes.get(col) else {
            return Err(EngramError::InvalidConfig(format!(
                "PLE column {col} out of range (hash_cols={})",
                self.head_table_sizes.len()
            )));
        };
        let mults = &self.multipliers[col];
        if window_tokens.is_empty() || window_tokens.len() > mults.len() {
            return Err(EngramError::InvalidConfig(format!(
                "PLE window len {} out of bounds (max={})",
                window_tokens.len(),
                mults.len()
            )));
        }
        let mut acc: i64 = 0;
        for (&tok, &mult) in window_tokens.iter().zip(mults.iter()) {
            acc ^= tok.wrapping_mul(mult);
        }
        torch_remainder_i64(acc, prime as i64)
    }

    /// Computes the packed global row index (`head_row_offsets[col] + local_row`).
    pub fn hash_column_global_row(
        &self,
        col: usize,
        window_tokens: &[i64],
    ) -> Result<u64, EngramError> {
        let local = self.hash_column_local_row(col, window_tokens)?;
        self.head_row_offsets[col]
            .checked_add(local)
            .ok_or(EngramError::Overflow)
    }

    /// Resolves host-DDR virtual address for a packed global row index.
    #[inline]
    pub fn global_row_host_va(&self, global_row: u64) -> Option<u64> {
        if global_row >= self.total_rows {
            return None;
        }
        let off = global_row.checked_mul(self.packed_row_bytes as u64)?;
        self.base_host_va.checked_add(off)
    }

    /// Applies the table's scalar FP8 dequantization multiplier (`weight_scale_f32`).
    #[inline]
    pub fn scale_dequant_f32(&self, value: f32) -> f32 {
        value * self.weight_scale_f32
    }

    /// Plans packed global row indices `[token_pos][col]` for `step_tokens` preceded by
    /// `history_tail`, padding missing left context with `self.pad_token_id` (never hardcoded `0`).
    pub fn plan_step_global_rows(
        &self,
        history_tail: &[u32],
        step_tokens: &[u32],
    ) -> Result<Vec<Vec<u64>>, EngramError> {
        let max_order = *self.ngram_orders.iter().max().unwrap_or(&2);
        let tail_take = history_tail.len().min(max_order.saturating_sub(1));
        let tail_slice = &history_tail[history_tail.len() - tail_take..];
        let mut stream = Vec::with_capacity(tail_slice.len() + step_tokens.len());
        stream.extend_from_slice(tail_slice);
        stream.extend_from_slice(step_tokens);

        let mut per_token = Vec::with_capacity(step_tokens.len());
        let mut win_buf = vec![0i64; max_order];
        for token_pos in 0..step_tokens.len() {
            let stream_idx = tail_slice.len() + token_pos;
            let mut cols = Vec::with_capacity(self.hash_cols());
            let mut col_idx = 0usize;
            for &order in &self.ngram_orders {
                for back in 0..order {
                    let tok = if stream_idx >= back {
                        stream[stream_idx - back]
                    } else {
                        self.pad_token_id
                    };
                    win_buf[order - 1 - back] = i64::from(tok);
                }
                for _head in 0..self.heads_per_order {
                    cols.push(self.hash_column_global_row(col_idx, &win_buf[..order])?);
                    col_idx += 1;
                }
            }
            per_token.push(cols);
        }
        Ok(per_token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_registry::ModelSpec;

    #[test]
    fn deterministic_multihead_ngram_hashes_and_layer_l_minus_1_overlap() {
        let spec = ModelSpec::preset_deepseek_v4_engram();
        let cfg = spec.engram.as_ref().unwrap();
        let layout = EngramTableLayout::from_config(cfg, 0x0000_7000_0000_0000).unwrap();

        let history = [101u32, 202, 303];
        let step_tokens = [404u32, 505, 606, 707];
        let p1 = layout.plan_step_prefetch(1, &history, &step_tokens);
        let p2 = layout.plan_step_prefetch(1, &history, &step_tokens);
        assert_eq!(p1, p2); // 100% deterministic

        // DeepSeek-V4 Engram has layers [1, 14] -> prefetched during [0, 13]
        assert_eq!(p1.layers.len(), 2);
        assert_eq!(p1.layers[0].target_layer, 1);
        assert_eq!(p1.layers[0].issue_during_layer, Some(0));
        assert_eq!(p1.layers[1].target_layer, 14);
        assert_eq!(p1.layers[1].issue_during_layer, Some(13));

        // 4 tokens * 3 orders (2,3,4) * 8 heads = 96 raw lookups per layer
        assert_eq!(p1.layers[0].raw_lookups, 96);
        assert_eq!(p1.total_raw_lookups, 192);

        // Every descriptor stays within host-RAM table bounds and targets SCAL_PDMA_TX_DATA_GROUP
        let total_host = layout.total_host_bytes().unwrap();
        for layer in &p1.layers {
            let mut prev_end = 0u64;
            for desc in &layer.pdma_descriptors {
                assert_eq!(desc.scal_engine_group, SCAL_PDMA_TX_DATA_GROUP);
                assert!(desc.host_offset_bytes >= prev_end);
                assert!(desc.host_offset_bytes + u64::from(desc.transfer_bytes) <= total_host);
                assert_eq!(desc.host_va, layout.base_host_va + desc.host_offset_bytes);
                prev_end = desc.host_offset_bytes + u64::from(desc.transfer_bytes);
            }
        }
    }

    #[test]
    fn deduplicates_repeated_ngrams_and_coalesces_adjacent_rows() {
        // Tiny table_rows=4 guarantees collisions & adjacent rows so we directly test dedup + coalescing!
        let cfg = EngramConfig {
            engram_layers: vec![3],
            table_rows: 4,
            num_heads: 2,
            head_dim: 64,
            ngram_orders: vec![2, 3, 4],
            head_primes: vec![1_000_003, 1_000_033],
            element_bytes: 2,
            max_host_ram_bytes: 1024 * 1024,
            storage_dtype: "BF16".into(),
            weight_scale: None,
            hash_cols: None,
            split_ngram_parts: None,
            rows_per_shard: None,
            ngram_vocab_size_base: None,
            packed_row_bytes: None,
        };
        let layout = EngramTableLayout::from_config(&cfg, 0x1000_0000).unwrap();
        // Repeated identical tokens produce identical N-gram windows + cover all 4 rows in each head
        let tokens: Vec<u32> = (10..42).collect();
        let plan = layout.plan_step_prefetch(7, &[], &tokens);
        let l0 = &plan.layers[0];
        assert_eq!(l0.raw_lookups, 32 * 3 * 2);
        assert!(l0.unique_rows <= 8); // at most 2 heads * 4 rows
        assert!(l0.coalesced_transfers <= l0.unique_rows);
        // When all 4 rows of a head are touched, they coalesce into a single 4-row PDMA transfer!
        assert!(l0.coalesced_transfers <= 2);
        let expected_bytes = (l0.unique_rows * layout.row_bytes()) as u64;
        assert_eq!(l0.total_transfer_bytes, expected_bytes);
    }

    #[test]
    fn streaming_decode_with_history_matches_full_sequence_hash() {
        let spec = ModelSpec::preset_qwen_engram();
        let layout = EngramTableLayout::from_config(spec.engram.as_ref().unwrap(), 0).unwrap();

        let full = [11u32, 22, 33, 44, 55];
        let full_plan = layout.plan_step_prefetch(1, &[], &full);
        // Last token (pos=4, token=55) with history [11, 22, 33, 44]
        let decode_plan = layout.plan_step_prefetch(2, &full[..4], &full[4..]);

        for (fl, dl) in full_plan.layers.iter().zip(decode_plan.layers.iter()) {
            let full_last_rows: Vec<(usize, usize, usize)> = fl
                .gather_indices
                .iter()
                .filter(|g| g.token_pos == 4)
                .map(|g| (g.ngram_order, g.head_index, g.row_index))
                .collect();
            let decode_rows: Vec<(usize, usize, usize)> = dl
                .gather_indices
                .iter()
                .map(|g| (g.ngram_order, g.head_index, g.row_index))
                .collect();
            assert_eq!(full_last_rows, decode_rows);
        }
    }

    #[test]
    fn tree_prefetch_matches_linear_on_chain_and_diverges_on_branches() {
        let spec = ModelSpec::preset_deepseek_v4_engram();
        let layout = EngramTableLayout::from_config(spec.engram.as_ref().unwrap(), 0x2000_0000)
            .unwrap();

        let history = [10u32, 20, 30];
        let chain_tokens = [40u32, 50, 60, 70];
        let chain_parents = [-1i32, 0, 1, 2];

        // 1. On a linear chain, plan_step_tree must be 100% bit-identical to plan_step_prefetch!
        let linear_plan = layout.plan_step_prefetch(0, &history, &chain_tokens);
        let tree_chain_plan = layout.plan_step_tree(&chain_parents, &chain_tokens, &history);
        assert_eq!(tree_chain_plan, linear_plan);

        // 2. On a branching DSpark tree:
        //      root 0 (tok=40, parent=-1)
        //        ├── 1 (tok=50, parent=0) ── 3 (tok=70, parent=1)
        //        └── 2 (tok=60, parent=0) ── 4 (tok=80, parent=2)
        let tree_tokens = [40u32, 50, 60, 70, 80];
        let tree_parents = [-1i32, 0, 0, 1, 2];
        let tree_plan = layout.plan_step_tree(&tree_parents, &tree_tokens, &history);
        let linear_wrong = layout.plan_step_prefetch(0, &history, &tree_tokens);

        // Compare node 2 ([20,30,40,60]) and node 4 ([30,40,60,80]) against exact standalone branch plans
        let branch_b = [40u32, 60, 80];
        let branch_b_ref = layout.plan_step_prefetch(0, &history, &branch_b);
        let branch_a = [40u32, 50, 70];
        let branch_a_ref = layout.plan_step_prefetch(0, &history, &branch_a);

        for l_idx in 0..tree_plan.layers.len() {
            let rows_for = |plan: &EngramPrefetchPlan, pos: usize| -> Vec<(usize, usize, usize)> {
                plan.layers[l_idx]
                    .gather_indices
                    .iter()
                    .filter(|g| g.token_pos == pos)
                    .map(|g| (g.ngram_order, g.head_index, g.row_index))
                    .collect()
            };

            // Node 0, 1, 3 follow branch A [10,20,30 | 40,50,70]
            assert_eq!(rows_for(&tree_plan, 0), rows_for(&branch_a_ref, 0));
            assert_eq!(rows_for(&tree_plan, 1), rows_for(&branch_a_ref, 1));
            assert_eq!(rows_for(&tree_plan, 3), rows_for(&branch_a_ref, 2));

            // Node 2, 4 follow branch B [10,20,30 | 40,60,80] (grandparent=40, parent=60, self=80)
            assert_eq!(rows_for(&tree_plan, 2), rows_for(&branch_b_ref, 1));
            assert_eq!(rows_for(&tree_plan, 4), rows_for(&branch_b_ref, 2));

            // Must diverge from naive linear hashing on sibling branch nodes 2, 3, and 4!
            assert_ne!(rows_for(&tree_plan, 2), rows_for(&linear_wrong, 2));
            assert_ne!(rows_for(&tree_plan, 3), rows_for(&linear_wrong, 3));
            assert_ne!(rows_for(&tree_plan, 4), rows_for(&linear_wrong, 4));
        }
    }

    #[test]
    fn tree_prefetch_detects_cycles_and_length_mismatch_and_validates_config() {
        let spec = ModelSpec::preset_deepseek_v4_engram();
        let layout = EngramTableLayout::from_config(spec.engram.as_ref().unwrap(), 0x2000_0000)
            .unwrap();

        // Mismatched lengths rejected cleanly via try_plan_step_tree_with_id
        assert!(matches!(
            layout.try_plan_step_tree_with_id(1, &[-1, 0], &[10, 20, 30], &[]),
            Err(EngramError::InvalidConfig(_))
        ));
        // Infallible wrapper returns empty plan instead of silently truncating
        assert_eq!(layout.plan_step_tree(&[-1, 0], &[10, 20, 30], &[]).num_tokens, 0);

        // 2-cycle (0 <-> 1) and 3-cycle (0 -> 1 -> 2 -> 0) and self-loop (0 -> 0) terminate cleanly
        // and fall back to history_tail instead of re-reading cycled nodes!
        let history = [7u32, 8, 9];
        let p_two_cycle = layout
            .try_plan_step_tree_with_id(1, &[1, 0], &[100, 200], &history)
            .expect("2-cycle handled cleanly");
        // For node 0 with parent=1, parent[1]=0 (cycle!) -> window must be [8, 9, 200, 100]
        let expected_node0 = layout.plan_step_prefetch(1, &[8, 9, 200], &[100]);
        let node0_rows: Vec<(usize, usize, usize)> = p_two_cycle.layers[0]
            .gather_indices
            .iter()
            .filter(|g| g.token_pos == 0)
            .map(|g| (g.ngram_order, g.head_index, g.row_index))
            .collect();
        let exp0_rows: Vec<(usize, usize, usize)> = expected_node0.layers[0]
            .gather_indices
            .iter()
            .map(|g| (g.ngram_order, g.head_index, g.row_index))
            .collect();
        assert_eq!(node0_rows, exp0_rows);

        // 3-cycle (0 -> 1 -> 2 -> 0): node 0 walks 1 -> 2 -> cycle breaks to history [9]
        let p_three_cycle = layout
            .try_plan_step_tree_with_id(2, &[1, 2, 0], &[100, 200, 300], &history)
            .expect("3-cycle handled cleanly");
        assert_eq!(p_three_cycle.num_tokens, 3);

        // from_config mirrors full validate_engram checks (unsorted layers, even prime, unaligned head_dim, budget)
        let mut bad = spec.engram.clone().unwrap();
        bad.engram_layers = vec![14, 1];
        assert!(EngramTableLayout::from_config(&bad, 0).is_err());

        let mut bad_prime = spec.engram.clone().unwrap();
        bad_prime.head_primes[0] = 4; // even!
        assert!(EngramTableLayout::from_config(&bad_prime, 0).is_err());

        let mut bad_hd = spec.engram.clone().unwrap();
        bad_hd.head_dim = 18; // not multiple of 16
        assert!(EngramTableLayout::from_config(&bad_hd, 0).is_err());

        let mut bad_ram = spec.engram.clone().unwrap();
        bad_ram.max_host_ram_bytes = 64;
        assert!(EngramTableLayout::from_config(&bad_ram, 0).is_err());
    }

    #[test]
    fn sentinel_padding_does_not_collide_with_real_vocab_token_zero() {
        let spec = ModelSpec::preset_qwen_engram();
        let layout = EngramTableLayout::from_config(spec.engram.as_ref().unwrap(), 0).unwrap();
        assert_eq!(layout.pad_token_id, DEFAULT_PAD_TOKEN_SENTINEL);
        assert_ne!(layout.pad_token_id, 0);

        // First token with missing history uses u32::MAX sentinel, NOT real vocab token 0!
        let missing_ctx = layout.plan_step_prefetch(1, &[], &[42]);
        let real_zero_ctx = layout.plan_step_prefetch(1, &[0, 0, 0], &[42]);
        assert_ne!(
            missing_ctx.layers[0].gather_indices,
            real_zero_ctx.layers[0].gather_indices,
            "missing left context must not collide with real vocab token ID 0"
        );

        // Explicit pad_token_id override matches history filled with that pad token.
        let explicit_pad = layout.clone().with_pad_token_id(248_044);
        let p_missing = explicit_pad.plan_step_prefetch(1, &[], &[42]);
        let p_padded = explicit_pad.plan_step_prefetch(1, &[248_044, 248_044, 248_044], &[42]);
        assert_eq!(
            p_missing.layers[0].gather_indices,
            p_padded.layers[0].gather_indices
        );
    }

    #[test]
    fn ple_prime_layout_models_qwen4_consecutive_primes_rem_euclid_and_f8_scale() {
        // First 4 consecutive primes after 10 - 1 = 9 are 11, 13, 17, 19.
        assert_eq!(consecutive_primes_after(10, 4).unwrap(), vec![11, 13, 17, 19]);
        // Exact prime base 11 starts at 11 (strictly greater than 11 - 1 = 10).
        assert_eq!(consecutive_primes_after(11, 3).unwrap(), vec![11, 13, 17]);

        // Torch-style rem_euclid safety on negative signed i64 values & i64::MIN!
        assert_eq!(torch_remainder_i64(-1, 10_000_019).unwrap(), 10_000_018);
        assert_eq!(torch_remainder_i64(-11, 11).unwrap(), 0);
        let min_rem = torch_remainder_i64(i64::MIN, 10_000_019).unwrap();
        assert!(min_rem < 10_000_019);
        assert!(torch_remainder_i64(5, 0).is_err());
        assert!(torch_remainder_i64(5, -7).is_err());

        // Real Qwen4-35B-A3B spec from embedded models/qwen4_35b_a3b.json
        let qwen4 = ModelSpec::preset_qwen4_35b_a3b();
        let eng = qwen4.engram.as_ref().expect("qwen4 PLE config");
        let ple = PlePrimeLayout::from_engram_config(
            eng,
            1,
            0x0000_6000_0000_0000,
            1337,
            qwen4.pad_token_id,
        )
        .expect("build Qwen4 PLE prime layout");

        assert_eq!(ple.hash_cols(), 16); // orders [2, 3] * 8 heads
        assert_eq!(ple.storage_dtype, PleStorageDtype::F8E4M3);
        assert!((ple.weight_scale_f32 - (21.0_f32 / 4096.0)).abs() < 1e-12);
        assert_eq!(ple.split_ngram_parts, Some(128));
        assert_eq!(ple.rows_per_shard, Some(1_250_028));
        assert_eq!(ple.pad_token_id, 248_044);
        assert_eq!(ple.head_table_sizes[0], 10_000_019);
        for w in ple.head_table_sizes.windows(2) {
            assert!(w[0] < w[1]);
            assert!(is_prime_u64(w[0]) && is_prime_u64(w[1]));
        }
        // Negative multiplier / overflowing token multiplication stays strictly in [0, prime).
        let mut neg_mults = ple.multipliers.clone();
        neg_mults[0][0] = -9_123_456_789_012_345_677;
        let ple_ckpt = PlePrimeLayout::from_checkpoint_metadata(
            0x0000_6000_0000_0000,
            1,
            ple.ngram_orders.clone(),
            ple.heads_per_order,
            ple.head_table_sizes.clone(),
            ple.head_row_offsets.clone(),
            neg_mults.clone(),
            ple.head_dim,
            ple.packed_row_bytes,
            ple.storage_dtype,
            ple.weight_scale_f32,
            DEFAULT_PAD_TOKEN_SENTINEL,
            ple.split_ngram_parts,
            ple.rows_per_shard,
        )
        .expect("checkpoint metadata layout");
        let local = ple_ckpt
            .hash_column_local_row(0, &[i64::from(u32::MAX), 123_456])
            .unwrap();
        assert!(local < ple_ckpt.head_table_sizes[0]);
        assert!(ple_ckpt.global_row_host_va(ple_ckpt.total_rows - 1).is_some());
        assert!(ple_ckpt.global_row_host_va(ple_ckpt.total_rows).is_none());

        // Checkpoint buffer cross-validation succeeds on match and fails on tampering.
        let p_i64: Vec<i64> = ple_ckpt.head_table_sizes.iter().map(|&x| x as i64).collect();
        let o_i64: Vec<i64> = ple_ckpt.head_row_offsets.iter().map(|&x| x as i64).collect();
        ple_ckpt
            .validate_checkpoint_buffers(&p_i64, &o_i64, &neg_mults)
            .expect("matching buffers validate");
        let mut bad_p = p_i64.clone();
        bad_p[0] += 2;
        assert!(ple_ckpt.validate_checkpoint_buffers(&bad_p, &o_i64, &neg_mults).is_err());

        // Step planning distinguishes missing context (sentinel) from real vocab token 0.
        let r_missing = ple_ckpt.plan_step_global_rows(&[], &[77]).unwrap();
        let r_zero = ple_ckpt.plan_step_global_rows(&[0, 0], &[77]).unwrap();
        assert_eq!(r_missing[0].len(), 16);
        assert_ne!(r_missing[0], r_zero[0]);
        assert!((ple_ckpt.scale_dequant_f32(2.0) - (21.0_f32 / 2048.0)).abs() < 1e-12);
    }
}
