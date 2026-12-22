// SPDX-License-Identifier: Apache-2.0
//! Clean-room async framed-JSONL subprocess backend (`RunnerBridge`) for live Gaudi 2 fast runners
//! (`banz_glm53_runner`, `banz_qwen4_runner`, `banz_qwen4_tp_runner`) via `--serve-stdio`.
//!
//! Zero `unsafe`, zero extra Cargo features (uses `std::process::Command` + dedicated reader,
//! writer, and stderr-drain OS threads bridged to Tokio `mpsc` channels for `--offline` builds).
//!
//! Features:
//! - Persistent multiplexed daemon (`--serve-stdio`), supporting concurrent requests keyed by `id`.
//! - Framed JSONL protocol (1 JSON object + `\n` per line) for `generate`, `cancel`, `ping`, `shutdown`.
//! - Streaming `<think>...</think>` reasoning tag & `<tool_call>...</tool_call>` parser for runners
//!   that emit raw token text (while passing through explicit `is_thinking` / `tool_call` fields).
//! - [`TokenStreamGuard`]: aborts cleanly on non-finite (`NaN`/`Inf`) token scores/logprobs,
//!   out-of-vocab token IDs, or exact infinite repetition loops (period-1 / period-4 over
//!   `--max-repeat-window`, default `64`, `0` disables).
//! - Heartbeat ping/pong watchdog with automatic kill + restart on hung runners.
//! - Crash auto-restart with exponential backoff and recent stderr tail capture.
//! - Explicit request cancellation (including automatic cancel-on-drop when HTTP SSE disconnects).
//! - Backpressure via bounded in-flight semaphore & bounded writer/event queues.
//! - Graceful shutdown (`{"cmd":"shutdown"}` -> grace wait -> force kill; zero zombie processes).

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

use crate::short_tail_batch::{CoalesceDecision, ShortTailBatchPolicy, ShortTailRequestMeta};
use crate::vocab_bitmask::VocabBitmaskMetadata;

/// Default `--max-repeat-window` guarding against degenerate infinite repetition loops (`0` disables).
pub const DEFAULT_MAX_REPEAT_WINDOW: usize = 64;

/// Default runner cold-startup timeout in seconds before `{"event":"ready"}` (`300s`).
pub const DEFAULT_RUNNER_STARTUP_TIMEOUT_SECS: u64 = 300;

/// Default steady-state post-ready runner watchdog silence timeout in seconds (`30s`).
pub const DEFAULT_RUNNER_WATCHDOG_TIMEOUT_SECS: u64 = 30;

/// Default extended watchdog timeout in seconds while an in-flight request awaits first token (`120s`).
pub const DEFAULT_RUNNER_PREFILL_TIMEOUT_SECS: u64 = 120;

/// Wave-7 default auto prefill budget (tokens) when solo (`active_decode_slots == 0`).
pub const DEFAULT_PREFILL_BUDGET_SOLO_TOKENS: usize = 2048;
/// Wave-7 default auto prefill budget (tokens) when concurrent (`active_decode_slots >= 1`).
pub const DEFAULT_PREFILL_BUDGET_CONCURRENT_TOKENS: usize = 1024;
/// Default chunked-prefill preemption budget (tokens) sent on v2 `enqueue` when active decode slots exist (`P6-23` / Wave-7).
pub const DEFAULT_PREFILL_BUDGET_TOKENS: usize = DEFAULT_PREFILL_BUDGET_CONCURRENT_TOKENS;

/// Resolves the target chunked-prefill token budget for auto (`None` / `Some(0)`) or explicit (`Some(n > 0)`) mode.
///
/// - Auto (`None` or `Some(0)`): `2048` when `active_decode_slots == 0` (maximum solo prefill throughput),
///   and `1024` when `active_decode_slots >= 1` (~2x tighter decode ITL without excessive quadratic KV slicing).
/// - Explicit (`Some(n > 0)`): honors the caller's `--prefill-budget-tokens <N>` override directly.
pub fn resolve_prefill_budget_tokens(
    active_decode_slots: usize,
    configured_budget: Option<usize>,
) -> usize {
    match configured_budget.filter(|&b| b > 0) {
        Some(explicit) => explicit,
        None if active_decode_slots == 0 => DEFAULT_PREFILL_BUDGET_SOLO_TOKENS,
        None => DEFAULT_PREFILL_BUDGET_CONCURRENT_TOKENS,
    }
}

/// Computes the per-step `prefill_budget_tokens` hint for NDJSON v2 chunked-prefill preemption (`P6-23` / Wave-7).
///
/// - When `active_decode_slots == 0` (solo) or `prompt_tokens == 0`, returns `None` (no wire preemption cap,
///   allowing the runner to use its full `2048`-token solo prefill chunk while remaining free to drop dynamically
///   to `prefill_interleave_slice` if a decode request arrives mid-prefill).
/// - When `active_decode_slots >= 1`:
///   - `configured_budget = None` or `Some(0)` (auto mode): caps at `1024` (`DEFAULT_PREFILL_BUDGET_CONCURRENT_TOKENS`).
///   - `configured_budget = Some(n > 0)` (explicit CLI override): caps at `n` directly.
/// - Returns `None` when `prompt_tokens <= effective_budget`.
pub fn compute_prefill_budget_tokens(
    prompt_tokens: usize,
    active_decode_slots: usize,
    configured_budget: Option<usize>,
) -> Option<usize> {
    if active_decode_slots == 0 || prompt_tokens == 0 {
        return None;
    }
    let effective = resolve_prefill_budget_tokens(active_decode_slots, configured_budget);
    (prompt_tokens > effective).then_some(effective)
}

/// Default burst-admission coalescing window in microseconds (`1500 us` = `1.5 ms`; `0` disables).
/// Configurable at runtime via `BANZ_ADMIT_COALESCE_US`.
pub const DEFAULT_ADMIT_COALESCE_US: u64 = 1500;

fn solo_bypass_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

fn solo_admit(batch: usize, inflight: usize, queued: usize) -> bool {
    batch == 1 && inflight == 1 && queued == 0
}

/// Resolves the burst-admission coalesce window from `BANZ_ADMIT_COALESCE_US` (`0` disables).
pub fn default_admit_coalesce_us() -> u64 {
    std::env::var("BANZ_ADMIT_COALESCE_US")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_ADMIT_COALESCE_US)
}

/// Computes the wire `prefill_budget_tokens` override sent on NDJSON v2 `enqueue` frames.
///
/// Omits the wire override (`None`) when requests share the runner's normal default budget
/// (`None`, `Some(0)`, or `Some(DEFAULT_PREFILL_BUDGET_CONCURRENT_TOKENS)`), preventing
/// `budget_override > 0` from disqualifying concurrent bursts from `plan_batched_prefill_group`.
/// Explicit non-default `--prefill-budget-tokens N` overrides are forwarded verbatim.
pub fn compute_wire_prefill_budget_override(
    prompt_tokens: usize,
    active_decode_slots: usize,
    configured_budget: Option<usize>,
) -> Option<usize> {
    let explicit = configured_budget.filter(|&b| b > 0)?;
    if explicit == DEFAULT_PREFILL_BUDGET_CONCURRENT_TOKENS {
        return None;
    }
    compute_prefill_budget_tokens(prompt_tokens, active_decode_slots, Some(explicit))
}

/// Negotiated `--serve-stdio` NDJSON protocol capabilities parsed from the runner's `ready` line (`P6-01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerProtocolCaps {
    /// Negotiated NDJSON version (`1` = legacy FIFO `generate`, `2` = continuous batching `enqueue`).
    pub protocol_version: u32,
    /// Runner-advertised active concurrent slot count (`1` when legacy v1 fallback is active).
    pub max_slots: usize,
    /// True strictly when `protocol_version >= 2 && max_slots > 1 && continuous_batching == true`.
    pub continuous_batching: bool,
    /// True when the runner accepts `prefill_budget_tokens` on v2 `enqueue` frames (`P2-7`: default `false`).
    pub chunked_prefill: bool,
    /// True when the runner accepts `checkpoint_id` / `evict_slot` / `evict_idle_slot` (`P2-7`: default `false`).
    pub prefix_checkpoints: bool,
    /// True when the runner guarantees periodic `{"event":"progress","req_id":N,"queued":true}`
    /// heartbeats at least every `ttft_timeout / 4` for all admitted queued requests (`P2-2`: default `false`).
    pub queued_progress: bool,
    /// True only when the runner advances grammar/tool-call bitmasks per token step instead of
    /// applying a single static initial `vocab_bitmask` on every decode step (Bug #8: default `false`).
    pub per_step_vocab_bitmask: bool,
}

impl Default for RunnerProtocolCaps {
    fn default() -> Self {
        Self::legacy_v1()
    }
}

impl RunnerProtocolCaps {
    pub const fn legacy_v1() -> Self {
        Self {
            protocol_version: 1,
            max_slots: 1,
            continuous_batching: false,
            chunked_prefill: false,
            prefix_checkpoints: false,
            queued_progress: false,
            per_step_vocab_bitmask: false,
        }
    }

    /// Parses negotiated capabilities from a runner `{"event":"ready",...}` JSON object.
    /// Falls back cleanly to legacy FIFO v1 unless `protocol_version >= 2`, `max_slots > 1`,
    /// and `continuous_batching == true`. Optional sub-capabilities default to `false` (`P2-7`).
    pub fn from_ready_json(val: &Value) -> Self {
        let ver = val
            .get("protocol_version")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(1);
        let max_slots = val
            .get("max_slots")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(1);
        let cb = val
            .get("continuous_batching")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let per_step_vocab_bitmask = val
            .get("per_step_vocab_bitmask")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if ver >= 2 && max_slots > 1 && cb {
            let chunked_prefill = val
                .get("chunked_prefill")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let prefix_checkpoints = val
                .get("prefix_checkpoints")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let queued_progress = val
                .get("queued_progress")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Self {
                protocol_version: ver,
                max_slots,
                continuous_batching: true,
                chunked_prefill,
                prefix_checkpoints,
                queued_progress,
                per_step_vocab_bitmask,
            }
        } else {
            Self {
                per_step_vocab_bitmask,
                ..Self::legacy_v1()
            }
        }
    }
}

/// Maximum stderr lines retained in memory for crash diagnostics.
const STDERR_RING_CAPACITY: usize = 32;

/// Maximum byte length allowed for a single runner stdout or stderr line (`4 MiB`, P2-14).
const MAX_RUNNER_LINE_BYTES: usize = 4 * 1024 * 1024;

static NEXT_TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);
static PROCESS_TOOL_ID_PREFIX: OnceLock<String> = OnceLock::new();

fn process_tool_id_prefix() -> &'static str {
    PROCESS_TOOL_ID_PREFIX.get_or_init(|| {
        let pid = u64::from(std::process::id());
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let mut x = nanos ^ pid.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        let tag = (x ^ (x >> 32)) as u32;
        format!("{tag:08x}")
    })
}

/// Validates that a tool-call ID matches `^[A-Za-z0-9_-]{1,64}$` (P2-2).
pub fn is_valid_tool_call_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Allocates a unique tool-call ID (`call_banz_<8hex>_<N>`) with a per-process random prefix
/// so IDs do not repeat across server restarts, matching Anthropic (`^[A-Za-z0-9_-]{1,64}$`)
/// and OpenAI (`<= 40` chars) constraints (P2-2).
pub fn next_unique_tool_call_id() -> String {
    let seq = NEXT_TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("call_banz_{}_{}", process_tool_id_prefix(), seq)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundedLineStatus {
    Eof,
    Line,
    Overflow,
}

/// Reads a single `\n`-delimited line into `out` without ever allocating beyond `max_bytes`.
/// When a line exceeds `max_bytes`, drains the remainder up to the next `\n` (or EOF) and
/// returns `BoundedLineStatus::Overflow` (P2-14).
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<BoundedLineStatus> {
    out.clear();
    let mut overflowed = false;
    let mut read_any = false;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            return Ok(if !read_any {
                BoundedLineStatus::Eof
            } else if overflowed {
                BoundedLineStatus::Overflow
            } else {
                BoundedLineStatus::Line
            });
        }
        read_any = true;
        if let Some(nl_pos) = chunk.iter().position(|&b| b == b'\n') {
            let line_part = &chunk[..nl_pos];
            if !overflowed {
                let remaining = max_bytes.saturating_sub(out.len());
                if line_part.len() <= remaining {
                    out.extend_from_slice(line_part);
                } else {
                    out.extend_from_slice(&line_part[..remaining]);
                    overflowed = true;
                }
            }
            reader.consume(nl_pos + 1);
            if out.ends_with(b"\r") {
                out.pop();
            }
            return Ok(if overflowed {
                BoundedLineStatus::Overflow
            } else {
                BoundedLineStatus::Line
            });
        }
        let len = chunk.len();
        if !overflowed {
            let remaining = max_bytes.saturating_sub(out.len());
            if len <= remaining {
                out.extend_from_slice(chunk);
            } else {
                out.extend_from_slice(&chunk[..remaining]);
                overflowed = true;
            }
        }
        reader.consume(len);
    }
}

/// Configuration for [`RunnerBridge`].
#[derive(Debug, Clone)]
pub struct RunnerBridgeConfig {
    pub runner_bin: String,
    pub runner_args: Vec<String>,
    /// Maximum concurrent in-flight generate requests allowed through backpressure semaphore.
    pub max_inflight: usize,
    /// Bounded per-request token event channel capacity.
    pub event_channel_capacity: usize,
    /// Bounded stdin writer queue capacity.
    pub stdin_queue_capacity: usize,
    /// Interval between `{"cmd":"ping","seq":N}` heartbeats (`Duration::ZERO` disables watchdog).
    pub heartbeat_interval: Duration,
    /// Maximum silence allowed during cold startup before `{"event":"ready"}` (`Duration::ZERO` disables).
    pub startup_timeout: Duration,
    /// Maximum post-ready silence (no stdout line / pong) before watchdog kills and restarts the child.
    pub watchdog_timeout: Duration,
    /// Optional extended post-ready silence ceiling while any in-flight request is still in prefill
    /// (awaiting its first streamed event). `None` uses `watchdog_timeout`.
    pub prefill_watchdog_timeout: Option<Duration>,
    /// Base delay for exponential crash auto-restart backoff.
    pub restart_backoff_base: Duration,
    /// Maximum delay cap for crash auto-restart backoff.
    pub restart_backoff_max: Duration,
    /// Consecutive uptime after becoming ready required to reset restart backoff counter to 0.
    pub healthy_reset_window: Duration,
    /// Maximum consecutive restarts before stopping (`None` = unlimited, `Some(0)` = no restart).
    pub max_restarts: Option<u64>,
    /// Grace period after sending `{"cmd":"shutdown"}` before force-killing child.
    pub shutdown_grace: Duration,
    /// Maximum time `submit()` waits in the FIFO ready/slot gate (`Duration::ZERO` = unlimited, `P2-3`).
    pub slot_wait_timeout: Duration,
    /// Burst-coalescing window in microseconds when flushing v2 `enqueue` frames (`0` disables;
    /// defaults to `BANZ_ADMIT_COALESCE_US` or `1500` us).
    pub admit_coalesce_us: u64,
    /// Opt-in concurrent short-tail warm-prefix batch prefill policy (`BANZ_SHORT_TAIL_*`,
    /// fail-closed OFF by default).
    pub short_tail_policy: ShortTailBatchPolicy,
}

impl RunnerBridgeConfig {
    pub fn new(runner_bin: impl Into<String>, runner_args: Vec<String>) -> Self {
        Self {
            runner_bin: runner_bin.into(),
            runner_args,
            max_inflight: 32,
            event_channel_capacity: 2048,
            stdin_queue_capacity: 256,
            heartbeat_interval: Duration::from_secs(5),
            startup_timeout: Duration::from_secs(DEFAULT_RUNNER_STARTUP_TIMEOUT_SECS),
            watchdog_timeout: Duration::from_secs(DEFAULT_RUNNER_WATCHDOG_TIMEOUT_SECS),
            prefill_watchdog_timeout: None,
            restart_backoff_base: Duration::from_millis(100),
            restart_backoff_max: Duration::from_secs(5),
            healthy_reset_window: Duration::from_secs(30),
            max_restarts: Some(8),
            shutdown_grace: Duration::from_secs(2),
            slot_wait_timeout: Duration::from_secs(DEFAULT_RUNNER_STARTUP_TIMEOUT_SECS),
            admit_coalesce_us: default_admit_coalesce_us(),
            short_tail_policy: ShortTailBatchPolicy::from_env(),
        }
    }
}

/// Host -> Runner `--serve-stdio` generate (v1) / enqueue (v2) command payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerGenerateRequest {
    pub cmd: String,
    pub id: u64,
    /// Protocol v2 explicit request identifier (populated automatically on v2 `enqueue`, omitted on v1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub req_id: Option<u64>,
    pub prompt_ids: Vec<u32>,
    pub max_tokens: usize,
    pub temperature: f64,
    pub top_k: u32,
    pub top_p: f64,
    pub min_p: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    pub reasoning_effort: String,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub cached_prefix_tokens: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefix_block_hashes: Vec<String>,
    /// Optional radix prefix checkpoint ID hint (sent on v2 `enqueue`, omitted on v1, `P6-18`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<u64>,
    /// Exact token depth covered by `checkpoint_id` (sent on v2 `enqueue`, omitted on v1, `P2-5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_tokens: Option<usize>,
    /// Optional runner KV slot affinity hint from radix tree (sent on v2 `enqueue`, omitted on v1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_affinity: Option<usize>,
    /// Optional chunked-prefill preemption budget when active decode slots exist (v2 only, `P6-23`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_budget_tokens: Option<usize>,
    /// Up to 2 exact monotonic token-offset secondary prefix checkpoint boundaries (`[ckpt1, ckpt2]`,
    /// Wave 8.1 `P1-2`): end of `system + tools` and end of leading boilerplate inside `messages[0]`.
    /// Omitted from JSONL when empty for clean backward compatibility.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sys_ckpt_ends: Vec<usize>,
    /// Non-serialized runner generation captured at radix lookup (`P1-2`). Inside `submit()`'s
    /// gate map lock, if this differs from `metrics.restarts`, `checkpoint_id`,
    /// `checkpoint_tokens`, `slot_affinity`, and `cached_prefix_tokens` are stripped!
    #[serde(skip)]
    pub fence_generation: Option<u64>,
    /// Non-serialized configured prefill preemption budget computed fresh right at slot-gate
    /// admission time using exact live `active_decode_slots` (`NIT 7`).
    #[serde(skip)]
    pub prefill_budget_config: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_bitmask: Option<VocabBitmaskMetadata>,
    #[serde(default, skip_serializing_if = "is_empty_levers_value")]
    pub levers: Value,
    /// Optional per-request runtime steering toggle (`false` disables active steering on this slot;
    /// omitted when `None` to preserve 100% OpenAI/Anthropic wire parity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steer: Option<bool>,
    /// Optional per-request runtime patch name/header selector (omitted when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<String>,
    /// DeepSeek V4.1 image hand-off file (`dsv41_vision::stage_bytes`), sent only with images.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_stage: Option<String>,
    /// Per position types (-1 text, 0 image start, 1 image, 2 row end, 3 image end), only with images.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_types: Vec<i8>,
}

impl Default for RunnerGenerateRequest {
    fn default() -> Self {
        Self {
            cmd: "generate".to_owned(),
            id: 0,
            req_id: None,
            prompt_ids: Vec::new(),
            max_tokens: 16,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            stop: Vec::new(),
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            reasoning_effort: "high".to_owned(),
            cached_prefix_tokens: 0,
            prefix_block_hashes: Vec::new(),
            checkpoint_id: None,
            checkpoint_tokens: None,
            slot_affinity: None,
            prefill_budget_tokens: None,
            sys_ckpt_ends: Vec::new(),
            fence_generation: None,
            prefill_budget_config: None,
            vocab_bitmask: None,
            levers: Value::Null,
            steer: None,
            patch: None,
            vision_stage: None,
            token_types: Vec::new(),
        }
    }
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

fn is_empty_levers_value(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Object(map) => map.is_empty(),
        _ => false,
    }
}

const DEC_DIGITS_LUT: &[u8; 200] = b"0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
fn push_u64_ascii(buf: &mut Vec<u8>, mut n: u64) {
    if n < 10 {
        buf.push(b'0' + n as u8);
        return;
    }
    if n < 100 {
        let idx = (n as usize) * 2;
        buf.push(DEC_DIGITS_LUT[idx]);
        buf.push(DEC_DIGITS_LUT[idx + 1]);
        return;
    }
    let mut tmp = [0u8; 20];
    let mut pos = tmp.len();
    while n >= 100 {
        let rem = (n % 100) as usize * 2;
        n /= 100;
        pos -= 2;
        tmp[pos] = DEC_DIGITS_LUT[rem];
        tmp[pos + 1] = DEC_DIGITS_LUT[rem + 1];
    }
    if n < 10 {
        pos -= 1;
        tmp[pos] = b'0' + n as u8;
    } else {
        let idx = (n as usize) * 2;
        pos -= 2;
        tmp[pos] = DEC_DIGITS_LUT[idx];
        tmp[pos + 1] = DEC_DIGITS_LUT[idx + 1];
    }
    buf.extend_from_slice(&tmp[pos..]);
}

#[inline]
fn push_i8_ascii(buf: &mut Vec<u8>, v: i8) {
    if v < 0 {
        buf.push(b'-');
        push_u64_ascii(buf, u64::from(v.unsigned_abs()));
    } else {
        push_u64_ascii(buf, v as u64);
    }
}

/// Fast, pre-sized NDJSON serializer for [`RunnerGenerateRequest`].
///
/// Produces JSON semantically identical to `serde_json::to_string(req)` while avoiding
/// repeated buffer reallocations and per-element `serde` dispatch across large `prompt_ids`
/// arrays (8K-128K+ tokens).
pub(crate) fn serialize_generate_request_fast(
    req: &RunnerGenerateRequest,
) -> Result<String, String> {
    let est_cap = 512usize
        .saturating_add(req.prompt_ids.len().saturating_mul(7))
        .saturating_add(req.token_types.len().saturating_mul(3))
        .saturating_add(req.prefix_block_hashes.len().saturating_mul(36))
        .saturating_add(req.stop.len().saturating_mul(16));
    let mut buf = Vec::with_capacity(est_cap);

    buf.extend_from_slice(b"{\"cmd\":");
    serde_json::to_writer(&mut buf, &req.cmd).map_err(|e| e.to_string())?;
    buf.extend_from_slice(b",\"id\":");
    push_u64_ascii(&mut buf, req.id);
    if let Some(rid) = req.req_id {
        buf.extend_from_slice(b",\"req_id\":");
        push_u64_ascii(&mut buf, rid);
    }

    buf.extend_from_slice(b",\"prompt_ids\":[");
    for (idx, &tid) in req.prompt_ids.iter().enumerate() {
        if idx > 0 {
            buf.push(b',');
        }
        push_u64_ascii(&mut buf, u64::from(tid));
    }
    buf.push(b']');

    buf.extend_from_slice(b",\"max_tokens\":");
    push_u64_ascii(&mut buf, req.max_tokens as u64);
    buf.extend_from_slice(b",\"temperature\":");
    serde_json::to_writer(&mut buf, &req.temperature).map_err(|e| e.to_string())?;
    buf.extend_from_slice(b",\"top_k\":");
    push_u64_ascii(&mut buf, u64::from(req.top_k));
    buf.extend_from_slice(b",\"top_p\":");
    serde_json::to_writer(&mut buf, &req.top_p).map_err(|e| e.to_string())?;
    buf.extend_from_slice(b",\"min_p\":");
    serde_json::to_writer(&mut buf, &req.min_p).map_err(|e| e.to_string())?;

    if let Some(seed) = req.seed {
        buf.extend_from_slice(b",\"seed\":");
        push_u64_ascii(&mut buf, seed);
    }
    if !req.stop.is_empty() {
        buf.extend_from_slice(b",\"stop\":");
        serde_json::to_writer(&mut buf, &req.stop).map_err(|e| e.to_string())?;
    }
    if let Some(rp) = req.repetition_penalty {
        buf.extend_from_slice(b",\"repetition_penalty\":");
        serde_json::to_writer(&mut buf, &rp).map_err(|e| e.to_string())?;
    }
    if let Some(pp) = req.presence_penalty {
        buf.extend_from_slice(b",\"presence_penalty\":");
        serde_json::to_writer(&mut buf, &pp).map_err(|e| e.to_string())?;
    }
    if let Some(fp) = req.frequency_penalty {
        buf.extend_from_slice(b",\"frequency_penalty\":");
        serde_json::to_writer(&mut buf, &fp).map_err(|e| e.to_string())?;
    }

    buf.extend_from_slice(b",\"reasoning_effort\":");
    serde_json::to_writer(&mut buf, &req.reasoning_effort).map_err(|e| e.to_string())?;

    if req.cached_prefix_tokens != 0 {
        buf.extend_from_slice(b",\"cached_prefix_tokens\":");
        push_u64_ascii(&mut buf, req.cached_prefix_tokens as u64);
    }
    if !req.prefix_block_hashes.is_empty() {
        buf.extend_from_slice(b",\"prefix_block_hashes\":");
        serde_json::to_writer(&mut buf, &req.prefix_block_hashes).map_err(|e| e.to_string())?;
    }
    if let Some(ck_id) = req.checkpoint_id {
        buf.extend_from_slice(b",\"checkpoint_id\":");
        push_u64_ascii(&mut buf, ck_id);
    }
    if let Some(ck_toks) = req.checkpoint_tokens {
        buf.extend_from_slice(b",\"checkpoint_tokens\":");
        push_u64_ascii(&mut buf, ck_toks as u64);
    }
    if let Some(slot) = req.slot_affinity {
        buf.extend_from_slice(b",\"slot_affinity\":");
        push_u64_ascii(&mut buf, slot as u64);
    }
    if let Some(budget) = req.prefill_budget_tokens {
        buf.extend_from_slice(b",\"prefill_budget_tokens\":");
        push_u64_ascii(&mut buf, budget as u64);
    }
    if !req.sys_ckpt_ends.is_empty() {
        buf.extend_from_slice(b",\"sys_ckpt_ends\":[");
        for (idx, &end_off) in req.sys_ckpt_ends.iter().enumerate() {
            if idx > 0 {
                buf.push(b',');
            }
            push_u64_ascii(&mut buf, end_off as u64);
        }
        buf.push(b']');
    }
    if let Some(ref bm) = req.vocab_bitmask {
        buf.extend_from_slice(b",\"vocab_bitmask\":");
        serde_json::to_writer(&mut buf, bm).map_err(|e| e.to_string())?;
    }
    if !is_empty_levers_value(&req.levers) {
        buf.extend_from_slice(b",\"levers\":");
        serde_json::to_writer(&mut buf, &req.levers).map_err(|e| e.to_string())?;
    }
    if let Some(steer) = req.steer {
        buf.extend_from_slice(if steer {
            b",\"steer\":true"
        } else {
            b",\"steer\":false"
        });
    }
    if let Some(ref patch) = req.patch {
        buf.extend_from_slice(b",\"patch\":");
        serde_json::to_writer(&mut buf, patch).map_err(|e| e.to_string())?;
    }
    if let Some(ref stage) = req.vision_stage {
        buf.extend_from_slice(b",\"vision_stage\":");
        serde_json::to_writer(&mut buf, stage).map_err(|e| e.to_string())?;
    }
    if !req.token_types.is_empty() {
        buf.extend_from_slice(b",\"token_types\":[");
        for (idx, &tt) in req.token_types.iter().enumerate() {
            if idx > 0 {
                buf.push(b',');
            }
            push_i8_ascii(&mut buf, tt);
        }
        buf.push(b']');
    }
    buf.push(b'}');

    String::from_utf8(buf).map_err(|e| e.to_string())
}

/// Optional structured tool-call delta emitted natively by a runner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerToolCallEvent {
    #[serde(default)]
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments_delta: Option<String>,
}

/// Optional per-step or terminal telemetry emitted inside `stats` by a runner.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunnerEventStats {
    #[serde(default)]
    pub prompt_tokens: Option<usize>,
    #[serde(default)]
    pub cached_tokens: Option<usize>,
    /// True only when the runner genuinely restored KV/recurrent state and skipped prefill tokens.
    #[serde(default)]
    pub prefix_prefill_skipped: Option<bool>,
    #[serde(default)]
    pub output_tokens: Option<usize>,
    #[serde(default)]
    pub draft_k: Option<u32>,
    #[serde(default)]
    pub accepted_drafts: Option<f64>,
    #[serde(default)]
    pub step_ms: Option<f64>,
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub decode_tok_s: Option<f64>,
    #[serde(default)]
    pub free_hbm_bytes: Option<u64>,
    #[serde(default)]
    pub free_hbm_gib: Option<f64>,
    /// Optional runner-saved prefix checkpoint ID for radix multi-turn reuse (`P6-18`).
    #[serde(default)]
    pub checkpoint_id: Option<u64>,
    /// Exact number of leading prompt tokens captured in `checkpoint_id` (e.g. aligned grain before
    /// `<|assistant|>` generation header; defaults to full `prompt_tokens.len()` when omitted).
    #[serde(default)]
    pub checkpoint_tokens: Option<usize>,
    /// Actual HBM byte footprint of `checkpoint_id` reported by the runner (`P2-8`).
    #[serde(default)]
    pub checkpoint_bytes: Option<u64>,
    /// Optional runner slot ID hosting the checkpoint (`P6-18`).
    #[serde(default)]
    pub slot_id: Option<usize>,
    /// True when checkpoint includes DSA kpool / sparse state (enables `>4K` reuse).
    #[serde(default)]
    pub dsa_kpool_saved: Option<bool>,
    /// True when checkpoint includes speculative drafter context ring (`DFlash2` / `MTP`).
    #[serde(default)]
    pub spec_compatible: Option<bool>,
}

/// Runner -> Host streaming JSONL event for a single request (supports both v1 `id` and v2 `req_id`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunnerTokenEvent {
    #[serde(default)]
    pub id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub req_id: Option<u64>,
    #[serde(default)]
    pub tok: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_id: Option<i64>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub is_thinking: Option<bool>,
    #[serde(default)]
    pub prob: Option<f64>,
    #[serde(default)]
    pub logprob: Option<f64>,
    #[serde(default)]
    pub score_nan: Option<bool>,
    #[serde(default)]
    pub done: bool,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_id: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_prefill_skipped: Option<bool>,
    #[serde(default)]
    pub tool_call: Option<RunnerToolCallEvent>,
    #[serde(default)]
    pub stats: Option<RunnerEventStats>,
}

/// Bounded per-generation ring of runner-announced LRU `checkpoint_evicted` IDs (`P2-7`)
/// used to suppress both stale `evict_slot` commands and concurrent in-flight re-insertions.
const RECENT_RUNNER_EVICTIONS_CAP: usize = 2048;

/// O(1) bounded FIFO set storing `(generation, checkpoint_id)` pairs dropped by the runner's LRU.
struct EvictionRing {
    order: VecDeque<(u64, u64)>,
    set: HashSet<(u64, u64)>,
}

impl EvictionRing {
    fn with_capacity(cap: usize) -> Self {
        Self {
            order: VecDeque::with_capacity(cap),
            set: HashSet::with_capacity(cap),
        }
    }

    fn insert(&mut self, key: (u64, u64)) {
        if self.set.insert(key) {
            if self.order.len() >= RECENT_RUNNER_EVICTIONS_CAP
                && let Some(oldest) = self.order.pop_front()
            {
                self.set.remove(&oldest);
            }
            self.order.push_back(key);
        }
    }

    fn contains(&self, key: &(u64, u64)) -> bool {
        self.set.contains(key)
    }

    fn clear(&mut self) {
        self.order.clear();
        self.set.clear();
    }
}

/// Callback invoked non-blockingly when the runner emits `{"event":"checkpoint_evicted",...}`:
/// receives `(checkpoint_id, runner_generation)`.
pub type CheckpointEvictedCallback = Arc<dyn Fn(u64, u64) + Send + Sync>;

/// JSON-serializable telemetry snapshot for `/v1/engine/status` and `/metrics`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunnerBridgeSnapshot {
    pub active: bool,
    pub runner_bin: String,
    pub alive: bool,
    pub ready: bool,
    pub supervisor_exhausted: bool,
    pub protocol_version: u32,
    pub runner_max_slots: usize,
    pub continuous_batching: bool,
    pub inflight: u64,
    pub active_decode_slots: u64,
    pub max_inflight: usize,
    pub requests_started: u64,
    pub requests_completed: u64,
    pub requests_cancelled: u64,
    pub requests_failed: u64,
    pub stalled_client_drops: u64,
    pub slot_timeouts: u64,
    pub zombie_slots: u64,
    pub runner_command_errors: u64,
    pub slot_evictions_sent: u64,
    pub late_checkpoint_evictions: u64,
    pub runner_checkpoint_evictions: u64,
    pub idle_offloads_sent: u64,
    pub terminal_slot_deliveries: u64,
    pub tokens_streamed: u64,
    pub restarts: u64,
    pub watchdog_kills: u64,
    /// Runner restarts forced because the runner reported its card or compute stream poisoned.
    pub poison_restarts: u64,
    pub pings_sent: u64,
    pub pongs_received: u64,
}

#[derive(Debug)]
struct RunnerMetrics {
    runner_bin: String,
    max_inflight: usize,
    alive: AtomicBool,
    ready: AtomicBool,
    supervisor_exhausted: AtomicBool,
    protocol_version: AtomicU32,
    runner_max_slots: AtomicUsize,
    continuous_batching: AtomicBool,
    chunked_prefill: AtomicBool,
    prefix_checkpoints: AtomicBool,
    queued_progress: AtomicBool,
    per_step_vocab_bitmask: AtomicBool,
    inflight: AtomicU64,
    awaiting_first_token: AtomicU64,
    zombie_slots: AtomicU64,
    requests_started: AtomicU64,
    requests_completed: AtomicU64,
    requests_cancelled: AtomicU64,
    requests_failed: AtomicU64,
    stalled_client_drops: AtomicU64,
    slot_timeouts: AtomicU64,
    runner_command_errors: AtomicU64,
    slot_evictions_sent: AtomicU64,
    late_checkpoint_evictions: AtomicU64,
    slot_evictions_acked: AtomicU64,
    runner_checkpoint_evictions: AtomicU64,
    idle_offloads_sent: AtomicU64,
    terminal_slot_deliveries: AtomicU64,
    tokens_streamed: AtomicU64,
    restarts: AtomicU64,
    watchdog_kills: AtomicU64,
    poison_restarts: AtomicU64,
    /// Child generation + 1 of the last poison restart (0 = none): one restart per poisoned child.
    poison_restart_gen: AtomicU64,
    pings_sent: AtomicU64,
    pongs_received: AtomicU64,
    stdin_coalesced_batches: AtomicU64,
    stdin_coalesced_enqueues: AtomicU64,
    stdin_short_tail_batches: AtomicU64,
    stdin_short_tail_enqueues: AtomicU64,
    last_activity_ms: AtomicU64,
    /// Last actual request compute event (token/progress/done/error); NEVER refreshed by pong (P1-1).
    last_compute_progress_ms: AtomicU64,
    ready_at_ms: AtomicU64,
    last_pong_seq: AtomicU64,
}

impl RunnerMetrics {
    fn new(runner_bin: String, max_inflight: usize) -> Self {
        let now = now_epoch_ms();
        Self {
            runner_bin,
            max_inflight,
            alive: AtomicBool::new(false),
            ready: AtomicBool::new(false),
            supervisor_exhausted: AtomicBool::new(false),
            protocol_version: AtomicU32::new(1),
            runner_max_slots: AtomicUsize::new(1),
            continuous_batching: AtomicBool::new(false),
            chunked_prefill: AtomicBool::new(false),
            prefix_checkpoints: AtomicBool::new(false),
            queued_progress: AtomicBool::new(false),
            per_step_vocab_bitmask: AtomicBool::new(false),
            inflight: AtomicU64::new(0),
            awaiting_first_token: AtomicU64::new(0),
            zombie_slots: AtomicU64::new(0),
            requests_started: AtomicU64::new(0),
            requests_completed: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            stalled_client_drops: AtomicU64::new(0),
            slot_timeouts: AtomicU64::new(0),
            runner_command_errors: AtomicU64::new(0),
            slot_evictions_sent: AtomicU64::new(0),
            late_checkpoint_evictions: AtomicU64::new(0),
            slot_evictions_acked: AtomicU64::new(0),
            runner_checkpoint_evictions: AtomicU64::new(0),
            idle_offloads_sent: AtomicU64::new(0),
            terminal_slot_deliveries: AtomicU64::new(0),
            tokens_streamed: AtomicU64::new(0),
            restarts: AtomicU64::new(0),
            watchdog_kills: AtomicU64::new(0),
            poison_restarts: AtomicU64::new(0),
            poison_restart_gen: AtomicU64::new(0),
            pings_sent: AtomicU64::new(0),
            pongs_received: AtomicU64::new(0),
            stdin_coalesced_batches: AtomicU64::new(0),
            stdin_coalesced_enqueues: AtomicU64::new(0),
            stdin_short_tail_batches: AtomicU64::new(0),
            stdin_short_tail_enqueues: AtomicU64::new(0),
            last_activity_ms: AtomicU64::new(now),
            last_compute_progress_ms: AtomicU64::new(now),
            ready_at_ms: AtomicU64::new(0),
            last_pong_seq: AtomicU64::new(0),
        }
    }

    fn set_protocol_caps(&self, caps: RunnerProtocolCaps) {
        self.protocol_version
            .store(caps.protocol_version, Ordering::Release);
        self.runner_max_slots
            .store(caps.max_slots.max(1), Ordering::Release);
        self.chunked_prefill
            .store(caps.chunked_prefill, Ordering::Release);
        self.prefix_checkpoints
            .store(caps.prefix_checkpoints, Ordering::Release);
        self.queued_progress
            .store(caps.queued_progress, Ordering::Release);
        self.per_step_vocab_bitmask
            .store(caps.per_step_vocab_bitmask, Ordering::Release);
        // Publish `continuous_batching` last with Release so readers observing `true` also see updated `max_slots`.
        self.continuous_batching
            .store(caps.continuous_batching, Ordering::Release);
    }

    fn protocol_caps(&self) -> RunnerProtocolCaps {
        let cb = self.continuous_batching.load(Ordering::Acquire);
        let per_step_vocab_bitmask = self.per_step_vocab_bitmask.load(Ordering::Acquire);
        if cb {
            RunnerProtocolCaps {
                protocol_version: self.protocol_version.load(Ordering::Acquire).max(2),
                max_slots: self.runner_max_slots.load(Ordering::Acquire).max(2),
                continuous_batching: true,
                chunked_prefill: self.chunked_prefill.load(Ordering::Acquire),
                prefix_checkpoints: self.prefix_checkpoints.load(Ordering::Acquire),
                queued_progress: self.queued_progress.load(Ordering::Acquire),
                per_step_vocab_bitmask,
            }
        } else {
            RunnerProtocolCaps {
                per_step_vocab_bitmask,
                ..RunnerProtocolCaps::legacy_v1()
            }
        }
    }

    fn touch_activity(&self) {
        self.last_activity_ms
            .store(now_epoch_ms(), Ordering::Relaxed);
    }

    fn touch_compute_progress(&self, now_ms: u64) {
        self.last_compute_progress_ms
            .store(now_ms, Ordering::Release);
    }

    fn mark_ready_flag(&self) -> bool {
        // N-P1: ignore late stdout/pong lines after force_kill_current_child() sets alive=false
        // so ready_at_ms is never reset or overwritten before supervisor_loop inspects it.
        if !self.alive.load(Ordering::Acquire) {
            return false;
        }
        if !self.ready.swap(true, Ordering::AcqRel) {
            let now = now_epoch_ms();
            let _ =
                self.ready_at_ms
                    .compare_exchange(0, now, Ordering::Release, Ordering::Relaxed);
            self.last_compute_progress_ms.store(now, Ordering::Release);
            true
        } else {
            false
        }
    }

    fn snapshot(&self) -> RunnerBridgeSnapshot {
        let alive = self.alive.load(Ordering::Acquire);
        let caps = self.protocol_caps();
        let inflight = self.inflight.load(Ordering::Acquire);
        let awaiting = self.awaiting_first_token.load(Ordering::Acquire);
        RunnerBridgeSnapshot {
            active: true,
            runner_bin: self.runner_bin.clone(),
            alive,
            ready: alive && self.ready.load(Ordering::Acquire),
            supervisor_exhausted: self.supervisor_exhausted.load(Ordering::Acquire),
            protocol_version: caps.protocol_version,
            runner_max_slots: caps.max_slots,
            continuous_batching: caps.continuous_batching,
            inflight,
            active_decode_slots: inflight.saturating_sub(awaiting),
            max_inflight: self.max_inflight,
            requests_started: self.requests_started.load(Ordering::Relaxed),
            requests_completed: self.requests_completed.load(Ordering::Relaxed),
            requests_cancelled: self.requests_cancelled.load(Ordering::Relaxed),
            requests_failed: self.requests_failed.load(Ordering::Relaxed),
            stalled_client_drops: self.stalled_client_drops.load(Ordering::Relaxed),
            slot_timeouts: self.slot_timeouts.load(Ordering::Relaxed),
            zombie_slots: self.zombie_slots.load(Ordering::Acquire),
            runner_command_errors: self.runner_command_errors.load(Ordering::Relaxed),
            slot_evictions_sent: self.slot_evictions_sent.load(Ordering::Relaxed),
            late_checkpoint_evictions: self.late_checkpoint_evictions.load(Ordering::Relaxed),
            runner_checkpoint_evictions: self.runner_checkpoint_evictions.load(Ordering::Relaxed),
            idle_offloads_sent: self.idle_offloads_sent.load(Ordering::Relaxed),
            terminal_slot_deliveries: self.terminal_slot_deliveries.load(Ordering::Relaxed),
            tokens_streamed: self.tokens_streamed.load(Ordering::Relaxed),
            restarts: self.restarts.load(Ordering::Relaxed),
            watchdog_kills: self.watchdog_kills.load(Ordering::Relaxed),
            poison_restarts: self.poison_restarts.load(Ordering::Relaxed),
            pings_sent: self.pings_sent.load(Ordering::Relaxed),
            pongs_received: self.pongs_received.load(Ordering::Relaxed),
        }
    }
}

/// Single mutex-guarded state for active entries, unconfirmed cancelled v2 zombie slots (`P2-1`),
/// and strict FIFO slot-gate admission order (`P2-3`). Keeping all three under one mutex eliminates
/// any lock-order inversion risk while preserving exact atomic telemetry gauges.
#[derive(Default)]
struct InflightTable {
    entries: HashMap<u64, InflightEntry>,
    /// Cancelled v2 request IDs -> `cancelled_at_ms`, held against `active_limit` until the runner
    /// emits `{"event":"cancelled","req_id":N}` or a terminal frame (`P2-1`).
    zombies: HashMap<u64, u64>,
    /// Strict FIFO waiter queue of request IDs waiting for `ready` / slot capacity (`P2-3`).
    wait_queue: VecDeque<u64>,
}

impl InflightTable {
    fn occupied_slots(&self) -> usize {
        self.entries.len().saturating_add(self.zombies.len())
    }
}

/// Synchronizes `inflight`, `awaiting_first_token`, and `zombie_slots` strictly while holding
/// `inflight_map`'s write lock so counters can never drift or wrap to `u64::MAX` (`P1-2` / `P2-1`).
fn sync_inflight_metrics_locked(metrics: &RunnerMetrics, table: &InflightTable) {
    let total = table.entries.len() as u64;
    let awaiting = table
        .entries
        .values()
        .filter(|e| e.awaiting_first_token.load(Ordering::Acquire))
        .count() as u64;
    let zombies = table.zombies.len() as u64;
    metrics.inflight.store(total, Ordering::Release);
    metrics
        .awaiting_first_token
        .store(awaiting, Ordering::Release);
    metrics.zombie_slots.store(zombies, Ordering::Release);
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis().min(u128::from(u64::MAX)) as u64)
}

struct StdinCommand {
    line: String,
    coalesce_enqueue: bool,
    coalesce_window_us_override: Option<u64>,
    short_tail_tokens: usize,
    is_short_tail: bool,
}

struct ChildSlot {
    stdin_tx: Option<std::sync::mpsc::SyncSender<StdinCommand>>,
    child: Option<Arc<Mutex<Option<Child>>>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

struct InflightEntry {
    tx: mpsc::Sender<RunnerTokenEvent>,
    /// Dedicated reserved 1-slot terminal delivery channel (`P6-26`): guarantees a terminal `done`
    /// or `error` frame arriving on a full `event_channel_capacity` queue is NEVER dropped or
    /// turned into a false overflow error.
    terminal_tx: Option<oneshot::Sender<RunnerTokenEvent>>,
    overflowed: Arc<AtomicBool>,
    awaiting_first_token: AtomicBool,
    last_progress_ms: AtomicU64,
}

/// Non-blocking terminal delivery helper (`P6-26`): tries the ordered `mpsc` first; if the data
/// buffer is completely full (`2048` buffered tokens), writes the terminal event into the reserved
/// `oneshot` slot BEFORE dropping `tx` so the consumer drains all buffered tokens in order and
/// then receives the exact terminal `done`/`error` event.
///
/// Returns `(delivered, used_reserved_slot)`.
fn deliver_terminal_event(
    tx: mpsc::Sender<RunnerTokenEvent>,
    terminal_tx: Option<oneshot::Sender<RunnerTokenEvent>>,
    ev: RunnerTokenEvent,
) -> (bool, bool) {
    match tx.try_send(ev) {
        Ok(()) => {
            drop(terminal_tx);
            drop(tx);
            (true, false)
        }
        Err(mpsc::error::TrySendError::Full(returned_ev)) => {
            let delivered = terminal_tx.is_some_and(|ttx| ttx.send(returned_ev).is_ok());
            drop(tx);
            (delivered, delivered)
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            drop(terminal_tx);
            drop(tx);
            (false, false)
        }
    }
}

struct SharedState {
    cfg: RunnerBridgeConfig,
    next_id: AtomicU64,
    next_ping_seq: AtomicU64,
    next_cmd_seq: AtomicU64,
    shutting_down: AtomicBool,
    inflight_sem: Arc<Semaphore>,
    slot_freed_notify: Notify,
    inflight_map: RwLock<InflightTable>,
    child_slot: Mutex<ChildSlot>,
    metrics: RunnerMetrics,
    last_spawn_err: Mutex<Option<String>>,
    last_free_hbm_bytes: AtomicU64,
    has_free_hbm_report: AtomicBool,
    checkpoint_evicted_cb: Mutex<Option<CheckpointEvictedCallback>>,
    /// Generation-fenced O(1) ring of `(generation, checkpoint_id)` already dropped by the runner's
    /// internal LRU (`P2-7`), avoiding doomed `evict_slot` commands and phantom re-inserts.
    recent_runner_evictions: Mutex<EvictionRing>,
}

impl SharedState {
    fn protocol_caps(&self) -> RunnerProtocolCaps {
        self.metrics.protocol_caps()
    }

    fn format_cancel_line(&self, id: u64) -> String {
        if self.metrics.continuous_batching.load(Ordering::Acquire) {
            format!("{{\"cmd\":\"cancel\",\"req_id\":{id},\"id\":{id}}}")
        } else {
            format!("{{\"cmd\":\"cancel\",\"id\":{id}}}")
        }
    }

    fn mark_ready_with_caps(&self, caps: RunnerProtocolCaps) {
        if self.metrics.alive.load(Ordering::Acquire) {
            self.metrics.set_protocol_caps(caps);
        }
        self.mark_ready();
        self.slot_freed_notify.notify_waiters();
    }

    fn mark_ready(&self) {
        if self.metrics.mark_ready_flag() {
            if let Ok(table) = self.inflight_map.read() {
                // Reset queued request progress anchors so cold weight-load time is never charged
                // against TTFT progress deadlines (P1-1).
                let now = now_epoch_ms();
                for entry in table.entries.values() {
                    entry.last_progress_ms.store(now, Ordering::Relaxed);
                }
            }
            self.slot_freed_notify.notify_waiters();
        }
    }

    fn fail_all_inflight(&self, reason: &str) {
        let (drained, had_zombies): (Vec<(u64, InflightEntry)>, bool) = {
            match self.inflight_map.write() {
                Ok(mut t) => {
                    let items: Vec<(u64, InflightEntry)> = t.entries.drain().collect();
                    let hz = !t.zombies.is_empty();
                    t.zombies.clear();
                    sync_inflight_metrics_locked(&self.metrics, &t);
                    (items, hz)
                }
                Err(_) => (Vec::new(), false),
            }
        };
        if !drained.is_empty() || had_zombies {
            self.slot_freed_notify.notify_waiters();
        }
        for (id, entry) in drained {
            self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
            let (_, used_slot) = deliver_terminal_event(
                entry.tx,
                entry.terminal_tx,
                RunnerTokenEvent {
                    id,
                    req_id: Some(id),
                    done: true,
                    error: Some(reason.to_owned()),
                    ..RunnerTokenEvent::default()
                },
            );
            if used_slot {
                self.metrics
                    .terminal_slot_deliveries
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn cancel_stalled_consumer(&self, id: u64, overflowed: &Arc<AtomicBool>, is_overflow: bool) {
        if is_overflow {
            overflowed.store(true, Ordering::Release);
        }
        let is_v2 = self.metrics.continuous_batching.load(Ordering::Acquire);
        let removed = self
            .inflight_map
            .write()
            .ok()
            .and_then(|mut t| {
                let r = t.entries.remove(&id);
                if r.is_some() && is_v2 {
                    // P2-1: Hold cancelled v2 slot as zombie until runner confirms cancellation.
                    t.zombies.insert(id, now_epoch_ms());
                }
                sync_inflight_metrics_locked(&self.metrics, &t);
                r
            })
            .is_some();
        if removed {
            if !is_v2 {
                self.slot_freed_notify.notify_waiters();
            }
            self.metrics
                .requests_cancelled
                .fetch_add(1, Ordering::Relaxed);
            if is_overflow {
                self.metrics
                    .stalled_client_drops
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let _ = self.send_line(self.format_cancel_line(id));
    }

    /// Atomically verifies `metrics.restarts == expected_gen` while holding `child_slot.lock()`
    /// before cloning `stdin_tx`, preventing cross-respawn command leaks (Audit #38b NIT 3).
    /// Uses non-blocking `try_send` after dropping the lock.
    fn send_cmd_for_gen(
        &self,
        cmd: StdinCommand,
        expected_gen: u64,
    ) -> Result<bool, String> {
        let tx = {
            let guard = self
                .child_slot
                .lock()
                .map_err(|_| "runner child_slot mutex poisoned".to_owned())?;
            if self.metrics.restarts.load(Ordering::Acquire) != expected_gen {
                return Ok(false);
            }
            guard.stdin_tx.clone()
        };
        let Some(tx) = tx else {
            let detail = self
                .last_spawn_err
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| "runner process is not running".to_owned());
            return Err(detail);
        };
        tx.try_send(cmd)
        .map(|()| true)
        .map_err(|e| match e {
            std::sync::mpsc::TrySendError::Full(_) => {
                "runner stdin queue full (backpressure limit reached)".to_owned()
            }
            std::sync::mpsc::TrySendError::Disconnected(_) => {
                "runner stdin closed unexpectedly".to_owned()
            }
        })
    }

    fn send_line_for_gen(&self, line: String, expected_gen: u64) -> Result<bool, String> {
        self.send_cmd_for_gen(
            StdinCommand {
                line,
                coalesce_enqueue: false,
                coalesce_window_us_override: None,
                short_tail_tokens: 0,
                is_short_tail: false,
            },
            expected_gen,
        )
    }

    fn record_runner_checkpoint_evicted(&self, checkpoint_id: u64, generation: u64) {
        if checkpoint_id == 0 {
            return;
        }
        if let Ok(mut ring) = self.recent_runner_evictions.lock() {
            ring.insert((generation, checkpoint_id));
        }
        self.metrics
            .runner_checkpoint_evictions
            .fetch_add(1, Ordering::Relaxed);
        let cb = self
            .checkpoint_evicted_cb
            .lock()
            .ok()
            .and_then(|g| g.clone());
        if let Some(cb) = cb {
            cb(checkpoint_id, generation);
        }
    }

    fn was_checkpoint_evicted_for_gen(&self, checkpoint_id: u64, generation: u64) -> bool {
        if checkpoint_id == 0 {
            return false;
        }
        self.recent_runner_evictions
            .lock()
            .ok()
            .is_some_and(|ring| ring.contains(&(generation, checkpoint_id)))
    }

    /// Generation-fenced non-blocking eviction of a late or buffered `checkpoint_id` (`P1-N1`, `P2-38c-1`).
    fn try_evict_late_checkpoint_for_gen(&self, checkpoint_id: u64, expected_gen: u64) {
        if checkpoint_id == 0
            || self.shutting_down.load(Ordering::Acquire)
            || self.was_checkpoint_evicted_for_gen(checkpoint_id, expected_gen)
        {
            return;
        }
        let caps = self.protocol_caps();
        if !caps.continuous_batching || !caps.prefix_checkpoints {
            return;
        }
        let seq = self.next_cmd_seq.fetch_add(1, Ordering::Relaxed);
        let line = format!(
            "{{\"cmd\":\"evict_slot\",\"checkpoint_id\":{checkpoint_id},\"cmd_seq\":{seq}}}"
        );
        if matches!(self.send_line_for_gen(line, expected_gen), Ok(true)) {
            self.metrics
                .slot_evictions_sent
                .fetch_add(1, Ordering::Relaxed);
            self.metrics
                .late_checkpoint_evictions
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    fn send_line(&self, line: String) -> Result<(), String> {
        let tx = {
            let guard = self
                .child_slot
                .lock()
                .map_err(|_| "runner child_slot mutex poisoned".to_owned())?;
            guard.stdin_tx.clone()
        };
        let Some(tx) = tx else {
            let detail = self
                .last_spawn_err
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| "runner process is not running".to_owned());
            return Err(detail);
        };
        tx.try_send(StdinCommand {
            line,
            coalesce_enqueue: false,
            coalesce_window_us_override: None,
            short_tail_tokens: 0,
            is_short_tail: false,
        })
        .map_err(|e| match e {
            std::sync::mpsc::TrySendError::Full(_) => {
                "runner stdin queue full (backpressure limit reached)".to_owned()
            }
            std::sync::mpsc::TrySendError::Disconnected(_) => {
                "runner stdin closed unexpectedly".to_owned()
            }
        })
    }

    /// R194: a poisoned card fails every request until its runner process restarts. Kill the
    /// child once per generation (off the stdout reader thread) and let `supervisor_loop`
    /// respawn it under the usual backoff and `max_restarts` budget.
    fn restart_poisoned_runner(self: &Arc<Self>, child_gen: u64, msg: &str) {
        if self.metrics.restarts.load(Ordering::Acquire) != child_gen {
            return; // a stale frame from a child that is already gone
        }
        let marker = child_gen.saturating_add(1);
        if self.metrics.poison_restart_gen.swap(marker, Ordering::AcqRel) == marker {
            return; // this child is already being restarted
        }
        self.metrics.poison_restarts.fetch_add(1, Ordering::Relaxed);
        eprintln!("[warn] runner reported a poisoned card ({msg}); restarting runner gen {child_gen}");
        let shared = Arc::clone(self);
        let spawned = thread::Builder::new()
            .name("banz-poison-restart".to_owned())
            .spawn(move || {
                if shared.metrics.restarts.load(Ordering::Acquire) == child_gen {
                    shared.force_kill_current_child();
                }
            });
        if let Err(e) = spawned {
            eprintln!("[warn] could not start the poison restart thread: {e}");
        }
    }

    fn force_kill_current_child(&self) {
        let child_arc = {
            self.child_slot
                .lock()
                .ok()
                .and_then(|mut g| {
                    g.stdin_tx = None;
                    g.child.take()
                })
        };
        if let Some(arc) = child_arc
            && let Ok(mut cg) = arc.lock()
            && let Some(mut ch) = cg.take()
        {
            let _ = ch.kill();
            let _ = ch.wait();
        }
        // N-P1: do NOT clear `ready` here; supervisor_loop owns `ready.swap(false)` and
        // `ready_at_ms.swap(0)` so healthy runners killed by watchdog recover their restart budget.
        self.metrics.alive.store(false, Ordering::Release);
    }

    fn record_hbm_from_stats(&self, stats: &RunnerEventStats) {
        if let Some(bytes) = stats.free_hbm_bytes {
            self.last_free_hbm_bytes.store(bytes, Ordering::Relaxed);
            self.has_free_hbm_report.store(true, Ordering::Relaxed);
        } else if let Some(gib) = stats.free_hbm_gib
            && gib.is_finite()
            && gib >= 0.0
        {
            let bytes = (gib * (1024.0 * 1024.0 * 1024.0)).round() as u64;
            self.last_free_hbm_bytes.store(bytes, Ordering::Relaxed);
            self.has_free_hbm_report.store(true, Ordering::Relaxed);
        }
    }
}

/// Active request stream returned by [`RunnerBridge::submit`].
/// Dropping the handle before completion automatically sends `{"cmd":"cancel","id":...}`.
pub struct RunnerStreamHandle {
    id: u64,
    admitted_generation: u64,
    rx: mpsc::Receiver<RunnerTokenEvent>,
    terminal_rx: Option<oneshot::Receiver<RunnerTokenEvent>>,
    overflowed: Arc<AtomicBool>,
    shared: Arc<SharedState>,
    permit: Option<OwnedSemaphorePermit>,
    finished: bool,
    cancelled: bool,
}

impl RunnerStreamHandle {
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the exact runner restart generation that admitted this request (`Audit #38b NIT 2`).
    pub fn admitted_generation(&self) -> u64 {
        self.admitted_generation
    }

    /// Receives the next streaming event from the runner subprocess.
    ///
    /// When the bounded data queue (`event_channel_capacity`) filled up right before a terminal
    /// `done`/`error` event, all buffered data tokens drain first in exact order and then the
    /// reserved `terminal_rx` slot delivers the guaranteed final frame (`P6-26`).
    pub async fn recv(&mut self) -> Option<RunnerTokenEvent> {
        if self.finished {
            return None;
        }
        if self.overflowed.load(Ordering::Acquire) {
            self.finished = true;
            self.terminal_rx = None;
            self.permit.take();
            return Some(RunnerTokenEvent {
                id: self.id,
                req_id: Some(self.id),
                done: true,
                error: Some(
                    "runner stream cancelled: stalled client event buffer overflow".to_owned(),
                ),
                ..RunnerTokenEvent::default()
            });
        }
        let ev = self.rx.recv().await;
        if let Some(ref e) = ev
            && (e.done || e.error.is_some())
        {
            self.finished = true;
            self.terminal_rx = None;
            self.permit.take();
            return ev;
        }
        if ev.is_none() {
            // NIT 2: cancel-safe poll of `terminal_rx.as_mut()`; clear ONLY after `.await` resolves.
            if let Some(trx) = self.terminal_rx.as_mut() {
                let res = trx.await;
                self.terminal_rx = None;
                if let Ok(term_ev) = res {
                    self.finished = true;
                    self.permit.take();
                    return Some(term_ev);
                }
            }
            self.finished = true;
            self.permit.take();
            if self.overflowed.load(Ordering::Acquire) {
                return Some(RunnerTokenEvent {
                    id: self.id,
                    req_id: Some(self.id),
                    done: true,
                    error: Some(
                        "runner stream cancelled: stalled client event buffer overflow".to_owned(),
                    ),
                    ..RunnerTokenEvent::default()
                });
            }
        }
        ev
    }

    /// Cancels this in-flight request explicitly, emitting `cancel` (`req_id`+`id` on v2, `id` on v1).
    /// When the stdout reader already removed the entry from `inflight_map` and buffered a terminal
    /// `done`/`error` frame carrying a non-zero `checkpoint_id` in `rx` or `terminal_rx`, closes and
    /// drains both channels non-blocking and evicts that checkpoint (`P2-38c-1`).
    pub fn cancel(&mut self) {
        if self.finished || self.cancelled {
            return;
        }
        self.cancelled = true;
        let mut terminal_rx = self.terminal_rx.take();
        self.permit.take();
        let is_v2 = self
            .shared
            .metrics
            .continuous_batching
            .load(Ordering::Acquire);
        let removed = self
            .shared
            .inflight_map
            .write()
            .ok()
            .and_then(|mut t| {
                let r = t.entries.remove(&self.id);
                if r.is_some() && is_v2 {
                    // P2-1: Hold cancelled v2 slot as zombie until runner confirms cancellation.
                    t.zombies.insert(self.id, now_epoch_ms());
                }
                sync_inflight_metrics_locked(&self.shared.metrics, &t);
                r
            })
            .is_some();
        if removed {
            if !is_v2 {
                self.shared.slot_freed_notify.notify_waiters();
            }
            self.shared
                .metrics
                .requests_cancelled
                .fetch_add(1, Ordering::Relaxed);
            let _ = self.shared.send_line_for_gen(
                self.shared.format_cancel_line(self.id),
                self.admitted_generation,
            );
        } else {
            // P2-38c-1: Close `rx` and `terminal_rx` BEFORE draining with `try_recv` so the check
            // linearizes cleanly with `deliver_terminal_event`: any send before `close()` is drained
            // and evicted here; any send after `close()` sees `delivered == false` and is evicted by
            // `P1-N1` in `handle_stdout_line`.
            self.rx.close();
            let mut last_evicted_ck: Option<u64> = None;
            while let Ok(ev) = self.rx.try_recv() {
                if (ev.done || ev.error.is_some())
                    && let Some(ck_id) = extract_event_checkpoint_id(&ev)
                    && last_evicted_ck != Some(ck_id)
                {
                    last_evicted_ck = Some(ck_id);
                    self.shared
                        .try_evict_late_checkpoint_for_gen(ck_id, self.admitted_generation);
                }
            }
            if let Some(mut trx) = terminal_rx.take() {
                trx.close();
                if let Ok(ev) = trx.try_recv()
                    && (ev.done || ev.error.is_some())
                    && let Some(ck_id) = extract_event_checkpoint_id(&ev)
                    && last_evicted_ck != Some(ck_id)
                {
                    self.shared
                        .try_evict_late_checkpoint_for_gen(ck_id, self.admitted_generation);
                }
            }
        }
    }
}

fn extract_event_checkpoint_id(ev: &RunnerTokenEvent) -> Option<u64> {
    ev.stats
        .as_ref()
        .and_then(|s| s.checkpoint_id)
        .or(ev.checkpoint_id)
        .filter(|&id| id != 0)
}

impl Drop for RunnerStreamHandle {
    fn drop(&mut self) {
        if !self.finished && !self.cancelled {
            self.cancel();
        }
    }
}

/// Persistent clean-room async `--serve-stdio` JSONL bridge wrapping a live fast runner binary.
#[derive(Clone)]
pub struct RunnerBridge {
    shared: Arc<SharedState>,
}

impl std::fmt::Debug for RunnerBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunnerBridge")
            .field("snapshot", &self.shared.metrics.snapshot())
            .finish()
    }
}

impl RunnerBridge {
    /// Spawns the `--serve-stdio` runner subprocess and background supervisor + watchdog tasks.
    /// Must be called inside a Tokio runtime context.
    pub fn spawn(cfg: RunnerBridgeConfig) -> Result<Self, String> {
        if cfg.runner_bin.trim().is_empty() {
            return Err("runner_bin must not be empty".to_owned());
        }
        let max_inflight = cfg.max_inflight.max(1);
        let shared = Arc::new(SharedState {
            metrics: RunnerMetrics::new(cfg.runner_bin.clone(), max_inflight),
            cfg,
            next_id: AtomicU64::new(1),
            next_ping_seq: AtomicU64::new(1),
            next_cmd_seq: AtomicU64::new(1),
            shutting_down: AtomicBool::new(false),
            inflight_sem: Arc::new(Semaphore::new(max_inflight)),
            slot_freed_notify: Notify::new(),
            inflight_map: RwLock::new(InflightTable::default()),
            child_slot: Mutex::new(ChildSlot {
                stdin_tx: None,
                child: None,
                stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_RING_CAPACITY))),
            }),
            last_spawn_err: Mutex::new(None),
            last_free_hbm_bytes: AtomicU64::new(0),
            has_free_hbm_report: AtomicBool::new(false),
            checkpoint_evicted_cb: Mutex::new(None),
            recent_runner_evictions: Mutex::new(EvictionRing::with_capacity(
                RECENT_RUNNER_EVICTIONS_CAP,
            )),
        });

        // Verify initial spawn synchronously so bad binary paths fail closed immediately!
        let initial_rx = spawn_child_once(&shared, false)?;
        let sup_shared = Arc::clone(&shared);
        thread::Builder::new()
            .name("banz-runner-supervisor".to_owned())
            .spawn(move || supervisor_loop(sup_shared, initial_rx))
            .map_err(|e| format!("failed to spawn runner supervisor thread: {e}"))?;

        if !shared.cfg.heartbeat_interval.is_zero()
            && (!shared.cfg.watchdog_timeout.is_zero() || !shared.cfg.startup_timeout.is_zero())
        {
            let wd_shared = Arc::clone(&shared);
            tokio::spawn(async move {
                watchdog_loop(wd_shared).await;
            });
        }

        Ok(Self { shared })
    }

    pub fn snapshot(&self) -> RunnerBridgeSnapshot {
        self.shared.metrics.snapshot()
    }

    /// Returns `(coalesced_batches, coalesced_enqueues)` flushed via burst-coalesced stdin admission.
    pub fn stdin_coalesced_stats(&self) -> (u64, u64) {
        (
            self.shared
                .metrics
                .stdin_coalesced_batches
                .load(Ordering::Relaxed),
            self.shared
                .metrics
                .stdin_coalesced_enqueues
                .load(Ordering::Relaxed),
        )
    }

    /// Returns `(short_tail_batches, short_tail_enqueues)` flushed via short-tail warm-prefix
    /// coalesced stdin admission (`BANZ_SHORT_TAIL_BATCH_PREFILL=1`).
    pub fn stdin_short_tail_stats(&self) -> (u64, u64) {
        (
            self.shared
                .metrics
                .stdin_short_tail_batches
                .load(Ordering::Relaxed),
            self.shared
                .metrics
                .stdin_short_tail_enqueues
                .load(Ordering::Relaxed),
        )
    }

    /// Registers a non-blocking callback invoked whenever the runner proactively drops a prefix
    /// checkpoint via `{"event":"checkpoint_evicted","checkpoint_id":N}` (or `"checkpoint_ids":[...]`).
    /// Must never block or perform I/O because it runs on the stdout reader thread.
    pub fn set_checkpoint_evicted_callback(&self, cb: CheckpointEvictedCallback) {
        if let Ok(mut g) = self.shared.checkpoint_evicted_cb.lock() {
            *g = Some(cb);
        }
    }

    /// Returns `true` if the runner has already emitted `checkpoint_evicted` for `(checkpoint_id, generation)`.
    pub fn was_checkpoint_evicted_for_gen(&self, checkpoint_id: u64, generation: u64) -> bool {
        self.shared
            .was_checkpoint_evicted_for_gen(checkpoint_id, generation)
    }

    pub fn is_alive(&self) -> bool {
        self.shared.metrics.alive.load(Ordering::Acquire)
    }

    /// Returns `true` once the current alive child process has emitted `{"event":"ready"}`
    /// (or answered its first JSONL pong/token event).
    pub fn is_ready(&self) -> bool {
        self.shared.metrics.alive.load(Ordering::Acquire)
            && self.shared.metrics.ready.load(Ordering::Acquire)
    }

    /// Returns `true` if the supervisor has permanently given up after exhausting `max_restarts` (P2-5).
    pub fn is_exhausted(&self) -> bool {
        self.shared
            .metrics
            .supervisor_exhausted
            .load(Ordering::Acquire)
    }

    /// Returns `true` once [`RunnerBridge::shutdown`] has been invoked.
    pub fn is_shutting_down(&self) -> bool {
        self.shared.shutting_down.load(Ordering::Acquire)
    }

    /// Returns the negotiated NDJSON stdio protocol capabilities (`v1` FIFO vs `v2` continuous batching).
    pub fn protocol_caps(&self) -> RunnerProtocolCaps {
        self.shared.protocol_caps()
    }

    /// Returns the current number of active decoding slots (in-flight minus awaiting first token).
    pub fn active_decode_slots(&self) -> usize {
        let inflight = self.shared.metrics.inflight.load(Ordering::Acquire);
        let awaiting = self
            .shared
            .metrics
            .awaiting_first_token
            .load(Ordering::Acquire);
        inflight.saturating_sub(awaiting) as usize
    }

    /// Returns the monotonic child process generation counter (equals `restarts`, incremented
    /// strictly inside `spawn_child_once` BEFORE `alive` and `stdin_tx` are published, `P1-2`).
    pub fn generation(&self) -> u64 {
        self.shared.metrics.restarts.load(Ordering::Acquire)
    }

    /// Sends NDJSON v2 `{"cmd":"evict_slot","checkpoint_id":N,"cmd_seq":S}` when `expected_gen`
    /// matches the live runner generation and `continuous_batching && prefix_checkpoints` are active
    /// (`P1-2`, `P1-4`, `P6-18`). Returns `Ok(false)` gracefully on mismatch or legacy v1 runners.
    pub fn evict_slot_for_gen(&self, checkpoint_id: u64, expected_gen: u64) -> Result<bool, String> {
        if checkpoint_id == 0
            || self.shared.shutting_down.load(Ordering::Acquire)
            || self.generation() != expected_gen
            || self
                .shared
                .was_checkpoint_evicted_for_gen(checkpoint_id, expected_gen)
        {
            return Ok(false);
        }
        let caps = self.shared.protocol_caps();
        if !caps.continuous_batching || !caps.prefix_checkpoints {
            return Ok(false);
        }
        let seq = self.shared.next_cmd_seq.fetch_add(1, Ordering::Relaxed);
        let sent = self.shared.send_line_for_gen(
            format!(
                "{{\"cmd\":\"evict_slot\",\"checkpoint_id\":{checkpoint_id},\"cmd_seq\":{seq}}}"
            ),
            expected_gen,
        )?;
        if sent {
            self.shared
                .metrics
                .slot_evictions_sent
                .fetch_add(1, Ordering::Relaxed);
        }
        Ok(sent)
    }

    /// Sends NDJSON v2 `evict_slot` for the current runner generation (`P6-18`).
    pub fn evict_slot(&self, checkpoint_id: u64) -> Result<bool, String> {
        self.evict_slot_for_gen(checkpoint_id, self.generation())
    }

    /// Generation-fenced NDJSON v2 `evict_idle_slot` (`P1-2`, `P1-4`, `P6-23`).
    /// Returns `Ok(false)` gracefully on generation mismatch or when unsupported.
    pub fn evict_idle_slot_for_gen(
        &self,
        checkpoint_id: u64,
        slot_affinity: Option<usize>,
        offload_to_ddr: bool,
        expected_gen: u64,
    ) -> Result<bool, String> {
        if checkpoint_id == 0
            || self.shared.shutting_down.load(Ordering::Acquire)
            || self.generation() != expected_gen
            || self
                .shared
                .was_checkpoint_evicted_for_gen(checkpoint_id, expected_gen)
        {
            return Ok(false);
        }
        let caps = self.shared.protocol_caps();
        if !caps.continuous_batching || !caps.prefix_checkpoints {
            return Ok(false);
        }
        let seq = self.shared.next_cmd_seq.fetch_add(1, Ordering::Relaxed);
        let line = match slot_affinity {
            Some(slot) => format!(
                "{{\"cmd\":\"evict_idle_slot\",\"checkpoint_id\":{checkpoint_id},\"slot_affinity\":{slot},\"offload_to_ddr\":{offload_to_ddr},\"cmd_seq\":{seq}}}"
            ),
            None => format!(
                "{{\"cmd\":\"evict_idle_slot\",\"checkpoint_id\":{checkpoint_id},\"offload_to_ddr\":{offload_to_ddr},\"cmd_seq\":{seq}}}"
            ),
        };
        let sent = self.shared.send_line_for_gen(line, expected_gen)?;
        if sent {
            self.shared
                .metrics
                .idle_offloads_sent
                .fetch_add(1, Ordering::Relaxed);
        }
        Ok(sent)
    }

    /// Sends NDJSON v2 `evict_idle_slot` for the current runner generation (`P6-23`).
    pub fn evict_idle_slot(
        &self,
        checkpoint_id: u64,
        slot_affinity: Option<usize>,
        offload_to_ddr: bool,
    ) -> Result<bool, String> {
        self.evict_idle_slot_for_gen(checkpoint_id, slot_affinity, offload_to_ddr, self.generation())
    }

    /// Returns the most recent free HBM byte count reported by the runner (if any).
    pub fn last_free_hbm_bytes(&self) -> Option<u64> {
        if self.shared.has_free_hbm_report.load(Ordering::Relaxed) {
            Some(self.shared.last_free_hbm_bytes.load(Ordering::Relaxed))
        } else {
            None
        }
    }

    /// Allocates the next unique monotonic request ID.
    pub fn next_request_id(&self) -> u64 {
        self.shared.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Sends one heartbeat ping immediately and returns its sequence number.
    pub fn send_ping(&self) -> Result<u64, String> {
        let seq = self.shared.next_ping_seq.fetch_add(1, Ordering::Relaxed);
        self.shared
            .send_line(format!("{{\"cmd\":\"ping\",\"seq\":{seq}}}") )?;
        self.shared
            .metrics
            .pings_sent
            .fetch_add(1, Ordering::Relaxed);
        Ok(seq)
    }

    /// Submits a request with bounded backpressure, strict FIFO ready/slot-gate queuing (`P2-3`,
    /// `P2-4`), duplicate `req_id` rejection (`NIT 1`), unconfirmed zombie-slot accounting (`P2-1`),
    /// and atomic restart-generation checkpoint fencing (`P1-2`).
    pub async fn submit(&self, mut req: RunnerGenerateRequest) -> Result<RunnerStreamHandle, String> {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err("runner bridge is shutting down".to_owned());
        }
        let permit = Arc::clone(&self.shared.inflight_sem)
            .try_acquire_owned()
            .map_err(|_| {
                format!(
                    "runner backpressure limit reached (max_inflight={})",
                    self.shared.cfg.max_inflight
                )
            })?;

        if req.id == 0 {
            req.id = self.next_request_id();
        }
        let id = req.id;

        // RAII guard ensures a dropped/cancelled `submit()` future always removes itself from the
        // FIFO waiter queue and wakes the next waiter (`P2-3`).
        struct WaitQueueGuard {
            shared: Arc<SharedState>,
            id: u64,
            active: bool,
        }
        impl Drop for WaitQueueGuard {
            fn drop(&mut self) {
                if self.active {
                    if let Ok(mut t) = self.shared.inflight_map.write()
                        && let Some(pos) = t.wait_queue.iter().position(|&x| x == self.id)
                    {
                        t.wait_queue.remove(pos);
                    }
                    self.shared.slot_freed_notify.notify_waiters();
                }
            }
        }

        // Register in FIFO wait queue and reject duplicate in-flight / zombie / queued IDs (`NIT 1`).
        {
            let mut table = self
                .shared
                .inflight_map
                .write()
                .map_err(|_| "runner inflight_map rwlock poisoned".to_owned())?;
            if table.entries.contains_key(&id)
                || table.zombies.contains_key(&id)
                || table.wait_queue.contains(&id)
            {
                return Err(format!("duplicate in-flight runner request id {id}"));
            }
            table.wait_queue.push_back(id);
        }
        let mut wait_guard = WaitQueueGuard {
            shared: Arc::clone(&self.shared),
            id,
            active: true,
        };

        let (tx, rx) = mpsc::channel(self.shared.cfg.event_channel_capacity.max(4));
        let (terminal_tx, terminal_rx) = oneshot::channel();
        let overflowed = Arc::new(AtomicBool::new(false));
        let mut opt_entry = Some(InflightEntry {
            tx,
            terminal_tx: Some(terminal_tx),
            overflowed: Arc::clone(&overflowed),
            awaiting_first_token: AtomicBool::new(true),
            last_progress_ms: AtomicU64::new(now_epoch_ms()),
        });
        let queue_deadline = (!self.shared.cfg.slot_wait_timeout.is_zero())
            .then(|| tokio::time::Instant::now() + self.shared.cfg.slot_wait_timeout);

        let (
            negotiated_caps,
            active_decode_at_admit,
            admitted_gen,
            coalesce_enqueue,
            coalesce_window_us_override,
            short_tail_tokens,
            is_short_tail,
        ) = loop {
            let notified = self.shared.slot_freed_notify.notified();
            tokio::pin!(notified);
            // Register waiter BEFORE inspecting state so zero wakeups can be missed.
            notified.as_mut().enable();
            if self.shared.shutting_down.load(Ordering::Acquire) {
                return Err("runner bridge is shutting down".to_owned());
            }
            if self
                .shared
                .metrics
                .supervisor_exhausted
                .load(Ordering::Acquire)
            {
                return Err("runner supervisor exhausted max_restarts".to_owned());
            }
            // P2-4: Wait until the live runner child has emitted `ready` so we never send legacy
            // v1 `generate` frames to a v2 continuous-batching runner during cold load or respawn.
            let child_ready = self.shared.metrics.alive.load(Ordering::Acquire)
                && self.shared.metrics.ready.load(Ordering::Acquire);
            if child_ready {
                let caps = self.shared.protocol_caps();
                let active_limit = if caps.continuous_batching {
                    caps.max_slots.min(self.shared.cfg.max_inflight).max(1)
                } else {
                    self.shared.cfg.max_inflight.max(1)
                };
                let mut table = self
                    .shared
                    .inflight_map
                    .write()
                    .map_err(|_| "runner inflight_map rwlock poisoned".to_owned())?;
                let is_front = table.wait_queue.front() == Some(&id);
                if is_front && table.occupied_slots() < active_limit {
                    // P1-2: Fence radix checkpoint hints strictly against the live child generation
                    // right under the admission lock (after ready & slot wait complete!).
                    let cur_gen = self.shared.metrics.restarts.load(Ordering::Acquire);
                    if let Some(expected_gen) = req.fence_generation
                        && expected_gen != cur_gen
                    {
                        req.checkpoint_id = None;
                        req.checkpoint_tokens = None;
                        req.slot_affinity = None;
                        req.cached_prefix_tokens = 0;
                    }
                    let decode_now = table
                        .entries
                        .values()
                        .filter(|e| !e.awaiting_first_token.load(Ordering::Acquire))
                        .count();
                    let was_empty = table.entries.is_empty();
                    let awaiting_before = table.entries.len().saturating_sub(decode_now);
                    match table.entries.entry(id) {
                        Entry::Occupied(_) => {
                            return Err(format!("duplicate in-flight runner request id {id}"));
                        }
                        Entry::Vacant(vac) => {
                            let now_ms = now_epoch_ms();
                            let entry = opt_entry.take().expect("entry inserted once");
                            entry.last_progress_ms.store(now_ms, Ordering::Relaxed);
                            vac.insert(entry);
                            table.wait_queue.pop_front();
                            wait_guard.active = false;
                            sync_inflight_metrics_locked(&self.shared.metrics, &table);
                            if was_empty {
                                self.shared.metrics.touch_compute_progress(now_ms);
                            }
                        }
                    }
                    // Coalesce burst window:
                    // - When `BANZ_SHORT_TAIL_BATCH_PREFILL=1` (`short_tail_policy.enabled`),
                    //   classify warm-prefix short-tail requests (including guided-decoding):
                    //   * Solo `B=1` (`peer_queue_depth == 0`) gets `SoloFastBypass` (0 us delay!).
                    //   * Concurrent `ShortTail` (`peer_queue_depth >= 1`) uses `coalesce_window_us`.
                    //   * Cold/long prefills bypass short-tail coalescing cleanly (0 us delay).
                    // - Otherwise the writer checks for a solo admit after draining ready lines.
                    let st_policy = self.shared.cfg.short_tail_policy;
                    let (should_coalesce, win_override, st_tail_tokens, is_st) =
                        if caps.continuous_batching && st_policy.enabled {
                            let st_meta = ShortTailRequestMeta {
                                prompt_tokens: req.prompt_ids.len(),
                                cached_prefix_tokens: req.cached_prefix_tokens,
                                resume_pos: req.checkpoint_tokens.unwrap_or(0),
                                has_guided_decoding: req.vocab_bitmask.is_some(),
                            };
                            let peer_depth = awaiting_before
                                .saturating_add(table.wait_queue.len())
                                .saturating_add(decode_now);
                            match st_policy.coalesce_decision(&st_meta, peer_depth) {
                                CoalesceDecision::Coalesce {
                                    window_us,
                                    uncached_tail_tokens,
                                    ..
                                } => (window_us > 0, Some(window_us), uncached_tail_tokens, true),
                                CoalesceDecision::SoloFastBypass
                                | CoalesceDecision::BypassNonShortTail
                                | CoalesceDecision::Disabled => (false, None, 0, false),
                            }
                        } else {
                            let legacy = caps.continuous_batching
                                && self.shared.cfg.admit_coalesce_us > 0
                                && (was_empty || awaiting_before >= 1 || !table.wait_queue.is_empty());
                            (legacy, None, 0, false)
                        };
                    drop(table);
                    // Wake next FIFO waiter in case >1 slot is open simultaneously.
                    self.shared.slot_freed_notify.notify_waiters();
                    break (
                        caps,
                        decode_now,
                        cur_gen,
                        should_coalesce,
                        win_override,
                        st_tail_tokens,
                        is_st,
                    );
                }
            }
            if let Some(dl) = queue_deadline {
                if tokio::time::timeout_at(dl, notified.as_mut())
                    .await
                    .is_err()
                {
                    return Err(format!(
                        "runner slot gate queue timeout after {} ms",
                        self.shared.cfg.slot_wait_timeout.as_millis()
                    ));
                }
            } else {
                notified.as_mut().await;
            }
        };

        if negotiated_caps.continuous_batching {
            req.cmd = "enqueue".to_owned();
            req.req_id = Some(id);
            // Unblock `plan_batched_prefill_group`: only emit `prefill_budget_tokens` on the wire
            // for explicit non-default overrides (`budget_override > 0`), leaving normal default
            // budgets omitted so concurrent bursts pack into ONE batched prefill pass!
            if req.prefill_budget_tokens.is_none()
                && let Some(budget_cfg) = req.prefill_budget_config
            {
                let uncached_len = req
                    .prompt_ids
                    .len()
                    .saturating_sub(req.cached_prefix_tokens);
                req.prefill_budget_tokens = compute_wire_prefill_budget_override(
                    uncached_len,
                    active_decode_at_admit,
                    Some(budget_cfg),
                );
            }
            if !negotiated_caps.chunked_prefill {
                req.prefill_budget_tokens = None;
            }
            if !negotiated_caps.prefix_checkpoints {
                req.checkpoint_id = None;
                req.checkpoint_tokens = None;
                req.slot_affinity = None;
                req.sys_ckpt_ends.clear();
            }
        } else {
            req.cmd = "generate".to_owned();
            req.req_id = None;
            req.checkpoint_id = None;
            req.checkpoint_tokens = None;
            req.slot_affinity = None;
            req.prefill_budget_tokens = None;
            req.sys_ckpt_ends.clear();
        }
        // Bug #8 defense-in-depth: Never dispatch a pruned single-step `vocab_bitmask` to a runner
        // that does not advertise `per_step_vocab_bitmask: true` (even across respawn races).
        if !negotiated_caps.per_step_vocab_bitmask
            && let Some(ref mut bm) = req.vocab_bitmask
            && bm.enforced_via_vocab_scan
        {
            let defer = bm.defer_until_think_close;
            *bm = VocabBitmaskMetadata::all_allowed(bm.active_cols, bm.constraint.clone())
                .with_defer_until_think_close(defer);
        }
        let line = match serialize_generate_request_fast(&req) {
            Ok(s) => s,
            Err(e) => {
                if let Ok(mut table) = self.shared.inflight_map.write() {
                    let _ = table.entries.remove(&id);
                    sync_inflight_metrics_locked(&self.shared.metrics, &table);
                }
                self.shared.slot_freed_notify.notify_waiters();
                return Err(format!("failed to serialize runner generate request: {e}"));
            }
        };
        self.shared
            .metrics
            .requests_started
            .fetch_add(1, Ordering::Relaxed);

        match self.shared.send_cmd_for_gen(
            StdinCommand {
                line,
                coalesce_enqueue,
                coalesce_window_us_override,
                short_tail_tokens,
                is_short_tail,
            },
            admitted_gen,
        ) {
            Ok(true) => {}
            Ok(false) => {
                if let Ok(mut table) = self.shared.inflight_map.write() {
                    let _ = table.entries.remove(&id);
                    sync_inflight_metrics_locked(&self.shared.metrics, &table);
                }
                self.shared.slot_freed_notify.notify_waiters();
                self.shared
                    .metrics
                    .requests_failed
                    .fetch_add(1, Ordering::Relaxed);
                return Err("runner restarted during request dispatch; please retry".to_owned());
            }
            Err(e) => {
                if let Ok(mut table) = self.shared.inflight_map.write() {
                    let _ = table.entries.remove(&id);
                    sync_inflight_metrics_locked(&self.shared.metrics, &table);
                }
                self.shared.slot_freed_notify.notify_waiters();
                self.shared
                    .metrics
                    .requests_failed
                    .fetch_add(1, Ordering::Relaxed);
                let preview: String = e.chars().take(256).collect();
                eprintln!("[warn] runner submit failed (req_id={id}): {preview}");
                return Err(e);
            }
        }

        Ok(RunnerStreamHandle {
            id,
            admitted_generation: admitted_gen,
            rx,
            terminal_rx: Some(terminal_rx),
            overflowed,
            shared: Arc::clone(&self.shared),
            permit: Some(permit),
            finished: false,
            cancelled: false,
        })
    }

    /// Gracefully shuts down the runner daemon (`{"cmd":"shutdown"}` -> grace wait -> force kill).
    pub fn shutdown(&self) {
        if self.shared.shutting_down.swap(true, Ordering::SeqCst) {
            return;
        }
        self.shared.slot_freed_notify.notify_waiters();
        let _ = self.shared.send_line("{\"cmd\":\"shutdown\"}".to_owned());
        let child_arc = {
            self.shared.child_slot.lock().ok().and_then(|mut g| {
                // Dropping stdin_tx closes child stdin so daemon sees EOF after shutdown cmd.
                g.stdin_tx = None;
                g.child.take()
            })
        };
        if let Some(arc) = child_arc {
            let deadline = Instant::now() + self.shared.cfg.shutdown_grace;
            loop {
                let exited = arc
                    .lock()
                    .ok()
                    .map(|mut g| match g.as_mut() {
                        Some(ch) => match ch.try_wait() {
                            Ok(Some(_)) => {
                                *g = None;
                                true
                            }
                            Ok(None) => false,
                            Err(_) => {
                                *g = None;
                                true
                            }
                        },
                        None => true,
                    })
                    .unwrap_or(true);
                if exited {
                    break;
                }
                if Instant::now() >= deadline {
                    if let Ok(mut g) = arc.lock()
                        && let Some(mut ch) = g.take()
                    {
                        let _ = ch.kill();
                        let _ = ch.wait();
                    }
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
        }
        self.shared.metrics.alive.store(false, Ordering::Relaxed);
        self.shared.metrics.ready.store(false, Ordering::Release);
        self.shared
            .fail_all_inflight("runner bridge shut down cleanly");
    }
}

struct ExitSignal {
    started_at: Instant,
    reason: String,
}

fn validate_input(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("runner_bin must not be empty".to_owned());
    }
    if trimmed.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err("runner_bin contains invalid control characters".to_owned());
    }
    if trimmed.contains('/') || trimmed.contains('\\') {
        let p = std::path::Path::new(trimmed);
        if let Ok(canon) = std::path::Path::canonicalize(p) {
            return Ok(canon.to_string_lossy().into_owned());
        }
    }
    Ok(trimmed.to_owned())
}

fn spawn_child_once(
    shared: &Arc<SharedState>,
    is_respawn: bool,
) -> Result<std::sync::mpsc::Receiver<ExitSignal>, String> {
    let runner_bin = validate_input(&shared.cfg.runner_bin).inspect_err(|msg| {
        if let Ok(mut g) = shared.last_spawn_err.lock() {
            *g = Some(msg.clone());
        }
    })?;
    let mut cmd = Command::new(&runner_bin);
    let mut has_serve_flag = false;
    for arg in &shared.cfg.runner_args {
        if arg == "--serve-stdio" {
            has_serve_flag = true;
        }
        cmd.arg(arg);
    }
    if !has_serve_flag {
        cmd.arg("--serve-stdio");
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        let msg = format!("failed to spawn runner {:?}: {e}", shared.cfg.runner_bin);
        if let Ok(mut g) = shared.last_spawn_err.lock() {
            *g = Some(msg.clone());
        }
        msg
    })?;

    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "runner child missing piped stdin".to_owned())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "runner child missing piped stdout".to_owned())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "runner child missing piped stderr".to_owned())?;

    let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_RING_CAPACITY)));
    let stderr_tail_reader = Arc::clone(&stderr_tail);
    let stderr_shared = Arc::clone(shared);
    let _ = thread::Builder::new()
        .name("banz-runner-stderr".to_owned())
        .spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut raw = Vec::new();
            loop {
                match read_bounded_line(&mut reader, &mut raw, MAX_RUNNER_LINE_BYTES) {
                    Ok(BoundedLineStatus::Eof) | Err(_) => break,
                    Ok(status) => {
                        // Touch transport heartbeat on stderr during cold startup only (or active
                        // prefill transport liveness); NEVER updates last_compute_progress_ms (P1-1).
                        if !stderr_shared.metrics.ready.load(Ordering::Acquire) {
                            stderr_shared.metrics.touch_activity();
                        }
                        let mut line = String::from_utf8_lossy(&raw).into_owned();
                        if status == BoundedLineStatus::Overflow {
                            line.truncate(line.floor_char_boundary(4096));
                            line.push_str("... [truncated >4 MiB]");
                        }
                        if let Ok(mut ring) = stderr_tail_reader.lock() {
                            if ring.len() >= STDERR_RING_CAPACITY {
                                ring.pop_front();
                            }
                            ring.push_back(line);
                        }
                    }
                }
            }
        });

    let (stdin_tx, stdin_rx) =
        std::sync::mpsc::sync_channel::<StdinCommand>(shared.cfg.stdin_queue_capacity.max(8));
    let stdin_shared = Arc::clone(shared);
    let _ = thread::Builder::new()
        .name("banz-runner-stdin".to_owned())
        .spawn(move || {
            let mut writer = BufWriter::with_capacity(256 * 1024, stdin);
            let coalesce_dur = Duration::from_micros(stdin_shared.cfg.admit_coalesce_us);
            let bypass_solo =
                solo_bypass_enabled(std::env::var("BANZ_ADMIT_SOLO_BYPASS").ok().as_deref());
            let st_policy = stdin_shared.cfg.short_tail_policy.clamped();
            while let Ok(first) = stdin_rx.recv() {
                if writer.write_all(first.line.as_bytes()).is_err()
                    || writer.write_all(b"\n").is_err()
                {
                    break;
                }
                let mut batch_enqueues = usize::from(first.coalesce_enqueue);
                let mut short_tail_enqueues = usize::from(first.is_short_tail);
                let mut batch_tail_tokens = if first.is_short_tail {
                    first.short_tail_tokens.max(1)
                } else {
                    0
                };
                let mut hit_control = !first.coalesce_enqueue;
                let mut write_err = false;
                let eff_coalesce_dur = first
                    .coalesce_window_us_override
                    .map(Duration::from_micros)
                    .unwrap_or(coalesce_dur);
                let max_batch = {
                    let runner_slots = stdin_shared
                        .metrics
                        .runner_max_slots
                        .load(Ordering::Acquire)
                        .max(2);
                    if first.is_short_tail {
                        runner_slots.min(st_policy.max_slots).max(2)
                    } else {
                        runner_slots
                    }
                };
                // Drain any already-queued lines immediately with zero wait.
                while let Ok(next) = stdin_rx.try_recv() {
                    if writer.write_all(next.line.as_bytes()).is_err()
                        || writer.write_all(b"\n").is_err()
                    {
                        write_err = true;
                        break;
                    }
                    if next.coalesce_enqueue {
                        batch_enqueues += 1;
                        if next.is_short_tail {
                            short_tail_enqueues += 1;
                            batch_tail_tokens = batch_tail_tokens
                                .saturating_add(next.short_tail_tokens.max(1));
                        }
                        if first.is_short_tail
                            && (!next.is_short_tail
                                || batch_enqueues >= max_batch
                                || batch_tail_tokens >= st_policy.max_batch_tokens)
                        {
                            hit_control = true;
                            break;
                        }
                    } else {
                        hit_control = true;
                        break;
                    }
                }
                if write_err {
                    break;
                }
                // Optional burst-coalesce window (`BANZ_ADMIT_COALESCE_US` or
                // `BANZ_SHORT_TAIL_COALESCE_US`): packs simultaneous bursts into ONE stdin flush!
                if !hit_control
                    && first.coalesce_enqueue
                    && !eff_coalesce_dur.is_zero()
                    && batch_enqueues < max_batch
                    && (!first.is_short_tail || batch_tail_tokens < st_policy.max_batch_tokens)
                    // Keep the full window on contention or if a peer arrived during serialization.
                    && !(bypass_solo
                        && batch_enqueues == 1
                        && stdin_shared.inflight_map.try_read().is_ok_and(|table| {
                            table.zombies.is_empty()
                                && solo_admit(batch_enqueues, table.entries.len(), table.wait_queue.len())
                        }))
                {
                    let deadline = Instant::now() + eff_coalesce_dur;
                    while batch_enqueues < max_batch
                        && (!first.is_short_tail || batch_tail_tokens < st_policy.max_batch_tokens)
                    {
                        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                            break;
                        };
                        if rem.is_zero() {
                            break;
                        }
                        match stdin_rx.recv_timeout(rem) {
                            Ok(next) => {
                                if writer.write_all(next.line.as_bytes()).is_err()
                                    || writer.write_all(b"\n").is_err()
                                {
                                    write_err = true;
                                    break;
                                }
                                if next.coalesce_enqueue {
                                    batch_enqueues += 1;
                                    if next.is_short_tail {
                                        short_tail_enqueues += 1;
                                        batch_tail_tokens = batch_tail_tokens
                                            .saturating_add(next.short_tail_tokens.max(1));
                                    } else if first.is_short_tail {
                                        // Non-short-tail request arrived during short-tail window: flush now!
                                        break;
                                    }
                                } else {
                                    // Control frame (`ping`, `cancel`, `shutdown`) or bypass: flush now!
                                    break;
                                }
                            }
                            Err(
                                std::sync::mpsc::RecvTimeoutError::Timeout
                                | std::sync::mpsc::RecvTimeoutError::Disconnected,
                            ) => break,
                        }
                    }
                    if write_err {
                        break;
                    }
                }
                if writer.flush().is_err() {
                    break;
                }
                if batch_enqueues > 1 {
                    stdin_shared
                        .metrics
                        .stdin_coalesced_batches
                        .fetch_add(1, Ordering::Relaxed);
                    stdin_shared
                        .metrics
                        .stdin_coalesced_enqueues
                        .fetch_add(batch_enqueues as u64, Ordering::Relaxed);
                }
                if short_tail_enqueues > 1 {
                    stdin_shared
                        .metrics
                        .stdin_short_tail_batches
                        .fetch_add(1, Ordering::Relaxed);
                    stdin_shared
                        .metrics
                        .stdin_short_tail_enqueues
                        .fetch_add(short_tail_enqueues as u64, Ordering::Relaxed);
                }
            }
        });

    let child_arc = Arc::new(Mutex::new(Some(child)));
    let started_at = Instant::now();
    // P1-2: Increment `restarts` (generation) strictly BEFORE publishing `stdin_tx` and `alive`
    // so zero concurrent requests can observe the new child under the previous generation number!
    if is_respawn {
        shared.metrics.restarts.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut ring) = shared.recent_runner_evictions.lock() {
            ring.clear();
        }
    }
    let child_gen = shared.metrics.restarts.load(Ordering::Acquire);
    if let Ok(mut table) = shared.inflight_map.write() {
        table.zombies.clear();
        sync_inflight_metrics_locked(&shared.metrics, &table);
    }
    shared.metrics.set_protocol_caps(RunnerProtocolCaps::legacy_v1());
    shared.metrics.ready.store(false, Ordering::Release);
    shared.metrics.ready_at_ms.store(0, Ordering::Release);
    {
        let mut slot = shared
            .child_slot
            .lock()
            .map_err(|_| "runner child_slot mutex poisoned".to_owned())?;
        slot.stdin_tx = Some(stdin_tx);
        slot.child = Some(Arc::clone(&child_arc));
        slot.stderr_tail = Arc::clone(&stderr_tail);
    }
    if let Ok(mut g) = shared.last_spawn_err.lock() {
        *g = None;
    }
    shared.metrics.touch_activity();
    shared.metrics.alive.store(true, Ordering::Release);

    let (exit_tx, exit_rx) = std::sync::mpsc::channel::<ExitSignal>();
    let rd_shared = Arc::clone(shared);
    let _ = thread::Builder::new()
        .name("banz-runner-stdout".to_owned())
        .spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut raw = Vec::new();
            loop {
                match read_bounded_line(&mut reader, &mut raw, MAX_RUNNER_LINE_BYTES) {
                    Ok(BoundedLineStatus::Eof) | Err(_) => break,
                    Ok(BoundedLineStatus::Overflow) => {
                        rd_shared.metrics.touch_activity();
                        let msg = format!(
                            "runner stdout line exceeded {MAX_RUNNER_LINE_BYTES} byte limit; failing in-flight requests"
                        );
                        if let Ok(mut g) = rd_shared.last_spawn_err.lock() {
                            *g = Some(msg.clone());
                        }
                        rd_shared.fail_all_inflight(&msg);
                    }
                    Ok(BoundedLineStatus::Line) => {
                        rd_shared.metrics.touch_activity();
                        if let Ok(text) = std::str::from_utf8(&raw) {
                            let trimmed = text.trim();
                            if !trimmed.is_empty() {
                                handle_stdout_line_for_gen(&rd_shared, trimmed, child_gen);
                            }
                        }
                    }
                }
            }

            let status_str = child_arc
                .lock()
                .ok()
                .and_then(|mut g| g.take())
                .map(|mut ch| match ch.wait() {
                    Ok(st) => format!("{st}"),
                    Err(e) => format!("wait error: {e}"),
                })
                .unwrap_or_else(|| "terminated".to_owned());
            let tail = stderr_tail
                .lock()
                .ok()
                .map(|r| r.iter().cloned().collect::<Vec<_>>().join(" | "))
                .unwrap_or_default();
            let reason = if tail.is_empty() {
                format!("runner exited ({status_str})")
            } else {
                format!("runner exited ({status_str}); stderr: {tail}")
            };
            let _ = exit_tx.send(ExitSignal { started_at, reason });
        });

    Ok(exit_rx)
}

#[derive(Debug, Deserialize)]
struct WireReadyFrame {
    #[serde(default)]
    protocol_version: Option<u32>,
    #[serde(default)]
    max_slots: Option<usize>,
    #[serde(default)]
    continuous_batching: Option<bool>,
    #[serde(default)]
    chunked_prefill: Option<bool>,
    #[serde(default)]
    prefix_checkpoints: Option<bool>,
    #[serde(default)]
    queued_progress: Option<bool>,
    #[serde(default)]
    per_step_vocab_bitmask: Option<bool>,
}

impl WireReadyFrame {
    fn into_caps(self) -> RunnerProtocolCaps {
        let ver = self.protocol_version.unwrap_or(1);
        let max_slots = self.max_slots.unwrap_or(1);
        let cb = self.continuous_batching.unwrap_or(false);
        let per_step_vocab_bitmask = self.per_step_vocab_bitmask.unwrap_or(false);
        if ver >= 2 && max_slots > 1 && cb {
            RunnerProtocolCaps {
                protocol_version: ver,
                max_slots,
                continuous_batching: true,
                chunked_prefill: self.chunked_prefill.unwrap_or(false),
                prefix_checkpoints: self.prefix_checkpoints.unwrap_or(false),
                queued_progress: self.queued_progress.unwrap_or(false),
                per_step_vocab_bitmask,
            }
        } else {
            RunnerProtocolCaps {
                per_step_vocab_bitmask,
                ..RunnerProtocolCaps::legacy_v1()
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct WireCheckpointEvictedFrame {
    #[serde(default)]
    checkpoint_id: Option<u64>,
    #[serde(default)]
    checkpoint_ids: Vec<u64>,
}

#[derive(Debug, Deserialize)]
struct WireCancelledStats {
    #[serde(default)]
    checkpoint_id: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct WireCancelledFrame {
    #[serde(default)]
    req_id: Option<u64>,
    #[serde(default)]
    id: Option<u64>,
    #[serde(default)]
    checkpoint_id: Option<u64>,
    #[serde(default)]
    stats: Option<WireCancelledStats>,
}

#[derive(Debug, Deserialize)]
struct WireProgressFrame {
    #[serde(default)]
    req_id: Option<u64>,
    #[serde(default)]
    id: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct WirePongFrame {
    #[serde(default)]
    seq: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct WireErrorFrame {
    #[serde(default)]
    req_id: Option<u64>,
    #[serde(default)]
    id: u64,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    fatal: bool,
    #[serde(default)]
    checkpoint_id: Option<u64>,
    #[serde(default)]
    checkpoint_tokens: Option<usize>,
    #[serde(default)]
    checkpoint_bytes: Option<u64>,
    #[serde(default)]
    slot_id: Option<usize>,
    #[serde(default)]
    cached_tokens: Option<usize>,
    #[serde(default)]
    prefix_prefill_skipped: Option<bool>,
    #[serde(default)]
    finish_reason: Option<String>,
    #[serde(default)]
    stats: Option<RunnerEventStats>,
}

#[derive(Debug, Deserialize)]
struct WireBatchEventItem {
    #[serde(default)]
    event: Option<String>,
    #[serde(default)]
    fatal: bool,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    id: u64,
    #[serde(default)]
    req_id: Option<u64>,
    #[serde(default)]
    tok: Option<i64>,
    #[serde(default)]
    token_id: Option<i64>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    is_thinking: Option<bool>,
    #[serde(default)]
    prob: Option<f64>,
    #[serde(default)]
    logprob: Option<f64>,
    #[serde(default)]
    score_nan: Option<bool>,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    finish_reason: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    checkpoint_id: Option<u64>,
    #[serde(default)]
    checkpoint_tokens: Option<usize>,
    #[serde(default)]
    checkpoint_bytes: Option<u64>,
    #[serde(default)]
    slot_id: Option<usize>,
    #[serde(default)]
    cached_tokens: Option<usize>,
    #[serde(default)]
    prefix_prefill_skipped: Option<bool>,
    #[serde(default)]
    tool_call: Option<RunnerToolCallEvent>,
    #[serde(default)]
    stats: Option<RunnerEventStats>,
}

impl WireBatchEventItem {
    fn into_normalized(self) -> (RunnerTokenEvent, bool) {
        let forced_done = matches!(self.event.as_deref(), Some("done" | "error"));
        let fallback_err = if self.event.as_deref() == Some("error") {
            Some(
                self.error
                    .clone()
                    .or_else(|| self.message.clone())
                    .unwrap_or_else(|| "unspecified runner bridge error".to_owned()),
            )
        } else {
            None
        };
        let mut ev = RunnerTokenEvent {
            id: self.id,
            req_id: self.req_id,
            tok: self.tok,
            token_id: self.token_id,
            text: self.text,
            is_thinking: self.is_thinking,
            prob: self.prob,
            logprob: self.logprob,
            score_nan: self.score_nan,
            done: self.done,
            finish_reason: self.finish_reason,
            error: self.error,
            checkpoint_id: self.checkpoint_id,
            checkpoint_tokens: self.checkpoint_tokens,
            checkpoint_bytes: self.checkpoint_bytes,
            slot_id: self.slot_id,
            cached_tokens: self.cached_tokens,
            prefix_prefill_skipped: self.prefix_prefill_skipped,
            tool_call: self.tool_call,
            stats: self.stats,
        };
        normalize_runner_token_event(&mut ev, forced_done, fallback_err);
        (ev, self.fatal)
    }
}

#[derive(Debug, Deserialize)]
struct WireTokenBatchFrame {
    #[serde(default)]
    events: Vec<WireBatchEventItem>,
}

/// Zero-DOM single-pass typed stdout wire frame (`#[serde(tag = "event")]`).
#[derive(Debug, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum TaggedRunnerWireFrame {
    Ready(WireReadyFrame),
    Loading {},
    #[serde(alias = "slot_offloaded")]
    SlotEvicted {},
    CheckpointEvicted(WireCheckpointEvictedFrame),
    Cancelled(WireCancelledFrame),
    Progress(WireProgressFrame),
    Pong(WirePongFrame),
    Token(RunnerTokenEvent),
    Done(RunnerTokenEvent),
    Error(WireErrorFrame),
    #[serde(alias = "token_batch", alias = "batch")]
    TokBatch(WireTokenBatchFrame),
    #[serde(other)]
    Unknown,
}

/// Zero-DOM backwards-compatible fallback for untagged legacy v1 NDJSON lines (`{"id":1,"tok":5}`,
/// `{"pong":3}`, or untagged batched `{"events":[...]}` frames).
#[derive(Debug, Deserialize)]
struct LegacyUntaggedWireFrame {
    #[serde(default)]
    pong: Option<u64>,
    #[serde(default)]
    fatal: bool,
    #[serde(default)]
    events: Option<Vec<WireBatchEventItem>>,
    #[serde(default)]
    id: u64,
    #[serde(default)]
    req_id: Option<u64>,
    #[serde(default)]
    tok: Option<i64>,
    #[serde(default)]
    token_id: Option<i64>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    is_thinking: Option<bool>,
    #[serde(default)]
    prob: Option<f64>,
    #[serde(default)]
    logprob: Option<f64>,
    #[serde(default)]
    score_nan: Option<bool>,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    finish_reason: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    checkpoint_id: Option<u64>,
    #[serde(default)]
    checkpoint_tokens: Option<usize>,
    #[serde(default)]
    checkpoint_bytes: Option<u64>,
    #[serde(default)]
    slot_id: Option<usize>,
    #[serde(default)]
    cached_tokens: Option<usize>,
    #[serde(default)]
    prefix_prefill_skipped: Option<bool>,
    #[serde(default)]
    tool_call: Option<RunnerToolCallEvent>,
    #[serde(default)]
    stats: Option<RunnerEventStats>,
}

fn resolve_req_id(req_id: Option<u64>, id: Option<u64>) -> u64 {
    req_id.filter(|&r| r != 0).or(id).unwrap_or(0)
}

fn normalize_runner_token_event(
    ev: &mut RunnerTokenEvent,
    forced_done: bool,
    fallback_error_msg: Option<String>,
) {
    if let Some(rid) = ev.req_id
        && rid != 0
    {
        ev.id = rid;
    }
    if ev.tok.is_none()
        && let Some(tid) = ev.token_id
    {
        ev.tok = Some(tid);
    }
    if forced_done {
        ev.done = true;
    }
    if ev.error.is_none()
        && let Some(msg) = fallback_error_msg
    {
        ev.error = Some(msg);
    }
    if ev.checkpoint_id.is_some()
        || ev.checkpoint_tokens.is_some()
        || ev.checkpoint_bytes.is_some()
        || ev.slot_id.is_some()
        || ev.cached_tokens.is_some()
        || ev.prefix_prefill_skipped.is_some()
    {
        let st = ev.stats.get_or_insert_with(RunnerEventStats::default);
        if st.checkpoint_id.is_none() {
            st.checkpoint_id = ev.checkpoint_id;
        }
        if st.checkpoint_tokens.is_none() {
            st.checkpoint_tokens = ev.checkpoint_tokens;
        }
        if st.checkpoint_bytes.is_none() {
            st.checkpoint_bytes = ev.checkpoint_bytes;
        }
        if st.slot_id.is_none() {
            st.slot_id = ev.slot_id;
        }
        if st.cached_tokens.is_none() {
            st.cached_tokens = ev.cached_tokens;
        }
        if st.prefix_prefill_skipped.is_none() {
            st.prefix_prefill_skipped = ev.prefix_prefill_skipped;
        }
    }
}

/// Phrases the Qwen and GLM runners use when a CG timeout or failed submit poisoned the card or
/// its compute stream. That state is sticky: only a new runner process clears it (R194).
const RUNNER_POISON_MARKERS: [&str; 5] = [
    "(restart runner)",
    "card poisoned",
    "card is poisoned",
    "card closed or poisoned",
    "context poisoned",
];

/// True when a runner error says its card or compute stream is poisoned for good.
fn is_runner_poison_error(msg: &str) -> bool {
    RUNNER_POISON_MARKERS.iter().any(|m| msg.contains(m))
}

fn handle_idless_runner_error(shared: &Arc<SharedState>, msg: &str, is_fatal: bool) {
    if is_runner_poison_error(msg) {
        let child_gen = shared.metrics.restarts.load(Ordering::Acquire);
        shared.restart_poisoned_runner(child_gen, msg);
    }
    let is_v2 = shared.metrics.continuous_batching.load(Ordering::Acquire);
    if is_v2 && !is_fatal {
        // P1-4: On NDJSON v2, non-fatal id-less errors (e.g. evict_slot for unknown checkpoint_id)
        // must NOT tear down healthy active sibling slots!
        shared
            .metrics
            .runner_command_errors
            .fetch_add(1, Ordering::Relaxed);
        eprintln!("[warn] runner v2 command error (id=0, non-fatal): {msg}");
        return;
    }
    let detail = format!("runner bridge fault (id=0): {msg}");
    if let Ok(mut g) = shared.last_spawn_err.lock() {
        *g = Some(detail.clone());
    }
    shared.fail_all_inflight(&detail);
}

type ResolvedEventTarget = Option<(
    mpsc::Sender<RunnerTokenEvent>,
    Option<oneshot::Sender<RunnerTokenEvent>>,
    Arc<AtomicBool>,
)>;

fn deliver_resolved_token_event(
    shared: &Arc<SharedState>,
    ev: RunnerTokenEvent,
    target: ResolvedEventTarget,
    child_gen: u64,
    now_ms: u64,
) {
    if let Some(err) = ev.error.as_deref().filter(|e| is_runner_poison_error(e)) {
        shared.restart_poisoned_runner(child_gen, err);
    }
    let terminal = ev.done || ev.error.is_some();
    let ev_id = ev.id;
    let late_ck_id = if terminal {
        extract_event_checkpoint_id(&ev)
    } else {
        None
    };
    let Some((tx, terminal_tx, overflowed)) = target else {
        // P1-N1: Terminal (`done`/`error`) frame for a cancelled (zombie) or already-removed
        // request: immediately evict its saved `checkpoint_id` non-blocking so zero HBM leaks!
        if let Some(ck_id) = late_ck_id {
            shared.try_evict_late_checkpoint_for_gen(ck_id, child_gen);
        }
        return;
    };
    shared.metrics.touch_compute_progress(now_ms);
    if let Some(ref st) = ev.stats {
        shared.record_hbm_from_stats(st);
    }
    if ev.tok.is_some() || ev.text.as_deref().is_some_and(|s| !s.is_empty()) {
        shared
            .metrics
            .tokens_streamed
            .fetch_add(1, Ordering::Relaxed);
    }
    // P0-1 / P6-26: NEVER block the shared stdout reader thread!
    if terminal {
        deliver_terminal_outcome(shared, ev, (tx, terminal_tx), late_ck_id, child_gen);
        return;
    }
    match tx.try_send(ev) {
        Ok(()) => {}
        Err(mpsc::error::TrySendError::Full(_)) => {
            shared.cancel_stalled_consumer(ev_id, &overflowed, true);
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            shared.cancel_stalled_consumer(ev_id, &overflowed, false);
        }
    }
}

/// Delivers a `done`/`error` frame and books it as completed or failed.
fn deliver_terminal_outcome(
    shared: &Arc<SharedState>,
    ev: RunnerTokenEvent,
    (tx, terminal_tx): (
        mpsc::Sender<RunnerTokenEvent>,
        Option<oneshot::Sender<RunnerTokenEvent>>,
    ),
    late_ck_id: Option<u64>,
    child_gen: u64,
) {
    let ev_id = ev.id;
    let err_preview: Option<String> = ev
        .error
        .as_deref()
        .map(|s| s.chars().take(256).collect());
    let (delivered, used_slot) = deliver_terminal_event(tx, terminal_tx, ev);
    if used_slot {
        shared
            .metrics
            .terminal_slot_deliveries
            .fetch_add(1, Ordering::Relaxed);
    }
    if !delivered {
        if let Some(ck_id) = late_ck_id {
            // P1-N1: Consumer dropped handle during the nanosecond between map.remove and try_send.
            shared.try_evict_late_checkpoint_for_gen(ck_id, child_gen);
        }
        return;
    }
    let Some(msg) = err_preview else {
        shared
            .metrics
            .requests_completed
            .fetch_add(1, Ordering::Relaxed);
        return;
    };
    shared
        .metrics
        .requests_failed
        .fetch_add(1, Ordering::Relaxed);
    eprintln!("[warn] runner request failed (req_id={ev_id}): {msg}");
}

fn dispatch_single_token_event(
    shared: &Arc<SharedState>,
    ev: RunnerTokenEvent,
    is_fatal: bool,
    child_gen: u64,
) {
    if ev.id == 0 {
        if let Some(err) = ev.error {
            handle_idless_runner_error(shared, &err, is_fatal);
        }
        return;
    }
    shared.mark_ready();
    let now_ms = now_epoch_ms();
    let terminal = ev.done || ev.error.is_some();
    let ev_id = ev.id;
    // NIT 3: Look up `inflight_map` FIRST so late frames for removed/cancelled request IDs never
    // pollute `last_compute_progress_ms` or inflate `tokens_streamed`! Non-terminal tokens take
    // ONLY a shared read lock (zero exclusive mutex contention on steady-state decode!).
    let (target, notify_freed) = if terminal {
        let Ok(mut table) = shared.inflight_map.write() else {
            return;
        };
        let removed = table.entries.remove(&ev_id);
        let rz = table.zombies.remove(&ev_id).is_some();
        if removed.is_some() || rz {
            sync_inflight_metrics_locked(&shared.metrics, &table);
        }
        let notify = removed.is_some() || rz;
        (
            removed.map(|entry| (entry.tx, entry.terminal_tx, entry.overflowed)),
            notify,
        )
    } else {
        let Ok(table) = shared.inflight_map.read() else {
            return;
        };
        let target = table.entries.get(&ev_id).map(|entry| {
            entry.last_progress_ms.store(now_ms, Ordering::Relaxed);
            if entry.awaiting_first_token.swap(false, Ordering::AcqRel) {
                shared
                    .metrics
                    .awaiting_first_token
                    .fetch_sub(1, Ordering::AcqRel);
            }
            (entry.tx.clone(), None, Arc::clone(&entry.overflowed))
        });
        (target, false)
    };
    if notify_freed {
        shared.slot_freed_notify.notify_waiters();
    }
    deliver_resolved_token_event(shared, ev, target, child_gen, now_ms);
}

fn dispatch_batched_token_events(
    shared: &Arc<SharedState>,
    items: Vec<WireBatchEventItem>,
    child_gen: u64,
) {
    if items.is_empty() {
        return;
    }
    let mut normalized: Vec<RunnerTokenEvent> = Vec::with_capacity(items.len());
    let mut any_terminal = false;
    for item in items {
        let (ev, is_fatal) = item.into_normalized();
        if ev.id == 0 {
            if let Some(err) = ev.error {
                handle_idless_runner_error(shared, &err, is_fatal);
            }
            continue;
        }
        if ev.done || ev.error.is_some() {
            any_terminal = true;
        }
        normalized.push(ev);
    }
    if normalized.is_empty() {
        return;
    }
    shared.mark_ready();
    let now_ms = now_epoch_ms();

    // Acquire `inflight_map` ONCE for the entire B-slot decode step (1 shared read lock on
    // steady-state non-terminal batches instead of B exclusive locks!).
    let mut resolved: Vec<(RunnerTokenEvent, ResolvedEventTarget)> =
        Vec::with_capacity(normalized.len());
    let mut notify_freed = false;
    if !any_terminal {
        let Ok(table) = shared.inflight_map.read() else {
            return;
        };
        for ev in normalized {
            let target = table.entries.get(&ev.id).map(|entry| {
                entry.last_progress_ms.store(now_ms, Ordering::Relaxed);
                if entry.awaiting_first_token.swap(false, Ordering::AcqRel) {
                    shared
                        .metrics
                        .awaiting_first_token
                        .fetch_sub(1, Ordering::AcqRel);
                }
                (entry.tx.clone(), None, Arc::clone(&entry.overflowed))
            });
            resolved.push((ev, target));
        }
    } else {
        let Ok(mut table) = shared.inflight_map.write() else {
            return;
        };
        let mut metrics_dirty = false;
        for ev in normalized {
            let terminal = ev.done || ev.error.is_some();
            let target = if terminal {
                let removed = table.entries.remove(&ev.id);
                let rz = table.zombies.remove(&ev.id).is_some();
                if removed.is_some() || rz {
                    metrics_dirty = true;
                    notify_freed = true;
                }
                removed.map(|entry| (entry.tx, entry.terminal_tx, entry.overflowed))
            } else {
                table.entries.get(&ev.id).map(|entry| {
                    entry.last_progress_ms.store(now_ms, Ordering::Relaxed);
                    if entry.awaiting_first_token.swap(false, Ordering::AcqRel) {
                        metrics_dirty = true;
                    }
                    (entry.tx.clone(), None, Arc::clone(&entry.overflowed))
                })
            };
            resolved.push((ev, target));
        }
        if metrics_dirty {
            sync_inflight_metrics_locked(&shared.metrics, &table);
        }
    }
    if notify_freed {
        shared.slot_freed_notify.notify_waiters();
    }
    for (ev, target) in resolved {
        deliver_resolved_token_event(shared, ev, target, child_gen, now_ms);
    }
}

fn handle_stdout_line_for_gen(shared: &Arc<SharedState>, line: &str, child_gen: u64) {
    // Fast zero-DOM single-pass path: deserialize tagged `"event"` wire frames directly without
    // allocating a `serde_json::Value` DOM or double-parsing!
    if let Ok(frame) = serde_json::from_str::<TaggedRunnerWireFrame>(line) {
        match frame {
            TaggedRunnerWireFrame::Ready(ready) => {
                shared.mark_ready_with_caps(ready.into_caps());
                return;
            }
            TaggedRunnerWireFrame::Loading {} => {
                shared.metrics.touch_activity();
                return;
            }
            TaggedRunnerWireFrame::SlotEvicted {} => {
                shared
                    .metrics
                    .slot_evictions_acked
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            TaggedRunnerWireFrame::CheckpointEvicted(ev) => {
                let mut single_seen = 0u64;
                if let Some(ck_id) = ev.checkpoint_id
                    && ck_id != 0
                {
                    single_seen = ck_id;
                    shared.record_runner_checkpoint_evicted(ck_id, child_gen);
                }
                for ck_id in ev.checkpoint_ids {
                    if ck_id != 0 && ck_id != single_seen {
                        shared.record_runner_checkpoint_evicted(ck_id, child_gen);
                    }
                }
                return;
            }
            TaggedRunnerWireFrame::Cancelled(ev) => {
                let rid = resolve_req_id(ev.req_id, ev.id);
                if rid != 0 {
                    let released = shared
                        .inflight_map
                        .write()
                        .ok()
                        .is_some_and(|mut t| {
                            let rz = t.zombies.remove(&rid).is_some();
                            if rz {
                                sync_inflight_metrics_locked(&shared.metrics, &t);
                            }
                            rz
                        });
                    if released {
                        shared.slot_freed_notify.notify_waiters();
                    }
                }
                if let Some(ck_id) = ev
                    .checkpoint_id
                    .or_else(|| ev.stats.and_then(|s| s.checkpoint_id))
                    && ck_id != 0
                {
                    shared.try_evict_late_checkpoint_for_gen(ck_id, child_gen);
                }
                return;
            }
            TaggedRunnerWireFrame::Progress(ev) => {
                let rid = resolve_req_id(ev.req_id, ev.id);
                if rid != 0 {
                    let now_ms = now_epoch_ms();
                    let updated = shared.inflight_map.read().ok().is_some_and(|t| {
                        if let Some(entry) = t.entries.get(&rid) {
                            entry.last_progress_ms.store(now_ms, Ordering::Relaxed);
                            true
                        } else {
                            false
                        }
                    });
                    if updated {
                        shared.metrics.touch_compute_progress(now_ms);
                    }
                }
                return;
            }
            TaggedRunnerWireFrame::Pong(ev) => {
                // NOTE: pong proves reader-thread liveness only; NEVER refresh compute progress (P1-1)!
                shared.mark_ready();
                if let Some(seq) = ev.seq {
                    shared.metrics.last_pong_seq.store(seq, Ordering::Relaxed);
                }
                shared
                    .metrics
                    .pongs_received
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            TaggedRunnerWireFrame::Token(mut ev) => {
                normalize_runner_token_event(&mut ev, false, None);
                dispatch_single_token_event(shared, ev, false, child_gen);
                return;
            }
            TaggedRunnerWireFrame::Done(mut ev) => {
                normalize_runner_token_event(&mut ev, true, None);
                dispatch_single_token_event(shared, ev, false, child_gen);
                return;
            }
            TaggedRunnerWireFrame::Error(err_frame) => {
                let rid = resolve_req_id(err_frame.req_id, Some(err_frame.id));
                let msg = err_frame
                    .error
                    .or(err_frame.message)
                    .unwrap_or_else(|| "unspecified runner bridge error".to_owned());
                if rid == 0 {
                    handle_idless_runner_error(shared, &msg, err_frame.fatal);
                    return;
                }
                let mut ev = RunnerTokenEvent {
                    id: rid,
                    req_id: Some(rid),
                    done: true,
                    finish_reason: err_frame.finish_reason,
                    error: Some(msg),
                    checkpoint_id: err_frame.checkpoint_id,
                    checkpoint_tokens: err_frame.checkpoint_tokens,
                    checkpoint_bytes: err_frame.checkpoint_bytes,
                    slot_id: err_frame.slot_id,
                    cached_tokens: err_frame.cached_tokens,
                    prefix_prefill_skipped: err_frame.prefix_prefill_skipped,
                    stats: err_frame.stats,
                    ..RunnerTokenEvent::default()
                };
                normalize_runner_token_event(&mut ev, true, None);
                dispatch_single_token_event(shared, ev, err_frame.fatal, child_gen);
                return;
            }
            TaggedRunnerWireFrame::TokBatch(batch) => {
                dispatch_batched_token_events(shared, batch.events, child_gen);
                return;
            }
            TaggedRunnerWireFrame::Unknown => {
                // Fall through to typed untagged parser for unknown `"event"` names with `id`.
            }
        }
    }

    // Backwards-compatible zero-DOM typed parser for untagged legacy v1 NDJSON lines
    // (`{"id":1,"tok":5}`, `{"pong":3}`, or untagged `{"events":[...]}` batched step frames).
    let Ok(legacy) = serde_json::from_str::<LegacyUntaggedWireFrame>(line) else {
        return;
    };
    if let Some(seq) = legacy.pong {
        shared.mark_ready();
        shared.metrics.last_pong_seq.store(seq, Ordering::Relaxed);
        shared
            .metrics
            .pongs_received
            .fetch_add(1, Ordering::Relaxed);
        return;
    }
    if let Some(events) = legacy.events {
        dispatch_batched_token_events(shared, events, child_gen);
        return;
    }
    let mut ev = RunnerTokenEvent {
        id: legacy.id,
        req_id: legacy.req_id,
        tok: legacy.tok,
        token_id: legacy.token_id,
        text: legacy.text,
        is_thinking: legacy.is_thinking,
        prob: legacy.prob,
        logprob: legacy.logprob,
        score_nan: legacy.score_nan,
        done: legacy.done,
        finish_reason: legacy.finish_reason,
        error: legacy.error,
        checkpoint_id: legacy.checkpoint_id,
        checkpoint_tokens: legacy.checkpoint_tokens,
        checkpoint_bytes: legacy.checkpoint_bytes,
        slot_id: legacy.slot_id,
        cached_tokens: legacy.cached_tokens,
        prefix_prefill_skipped: legacy.prefix_prefill_skipped,
        tool_call: legacy.tool_call,
        stats: legacy.stats,
    };
    normalize_runner_token_event(&mut ev, false, None);
    dispatch_single_token_event(shared, ev, legacy.fatal, child_gen);
}

fn supervisor_loop(shared: Arc<SharedState>, mut exit_rx: std::sync::mpsc::Receiver<ExitSignal>) {
    let mut consecutive_restarts = 0u64;
    while let Ok(sig) = exit_rx.recv() {
        let was_ready = shared.metrics.ready.swap(false, Ordering::AcqRel);
        let ready_at_ms = shared.metrics.ready_at_ms.swap(0, Ordering::AcqRel);
        shared.metrics.alive.store(false, Ordering::Release);
        if let Ok(mut slot) = shared.child_slot.lock() {
            slot.stdin_tx = None;
        }
        if shared.shutting_down.load(Ordering::Relaxed) {
            break;
        }
        shared.fail_all_inflight(&sig.reason);

        let healthy_after_ready = was_ready
            && ready_at_ms > 0
            && Duration::from_millis(now_epoch_ms().saturating_sub(ready_at_ms))
                >= shared.cfg.healthy_reset_window;
        if healthy_after_ready && sig.started_at.elapsed() >= shared.cfg.healthy_reset_window {
            consecutive_restarts = 0;
        }
        if let Some(max_r) = shared.cfg.max_restarts
            && consecutive_restarts >= max_r
        {
            if let Ok(mut g) = shared.last_spawn_err.lock() {
                *g = Some(format!(
                    "{}; exceeded max_restarts ({max_r})",
                    sig.reason
                ));
            }
            shared
                .metrics
                .supervisor_exhausted
                .store(true, Ordering::Release);
            shared.slot_freed_notify.notify_waiters();
            break;
        }

        let shift = consecutive_restarts.min(10) as u32;
        let delay = shared
            .cfg
            .restart_backoff_base
            .saturating_mul(1u32 << shift)
            .min(shared.cfg.restart_backoff_max);
        consecutive_restarts += 1;

        let sleep_until = Instant::now() + delay;
        while Instant::now() < sleep_until {
            if shared.shutting_down.load(Ordering::Relaxed) {
                return;
            }
            thread::sleep(Duration::from_millis(10).min(delay));
        }
        if shared.shutting_down.load(Ordering::Relaxed) {
            return;
        }

        match spawn_child_once(&shared, true) {
            Ok(next_rx) => {
                exit_rx = next_rx;
            }
            Err(e) => {
                if let Ok(mut g) = shared.last_spawn_err.lock() {
                    *g = Some(e);
                }
                // Create synthetic exit to retry under backoff up to max_restarts.
                let (tx, rx) = std::sync::mpsc::channel();
                let _ = tx.send(ExitSignal {
                    started_at: Instant::now(),
                    reason: "runner respawn failed".to_owned(),
                });
                exit_rx = rx;
            }
        }
    }
}

async fn watchdog_loop(shared: Arc<SharedState>) {
    let mut ticker = tokio::time::interval(shared.cfg.heartbeat_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Consume immediate first tick.
    ticker.tick().await;

    while !shared.shutting_down.load(Ordering::Relaxed) {
        ticker.tick().await;
        if shared.shutting_down.load(Ordering::Relaxed) {
            break;
        }
        if !shared.metrics.alive.load(Ordering::Relaxed) {
            continue;
        }
        let now_ms = now_epoch_ms();
        let last_ms = shared.metrics.last_activity_ms.load(Ordering::Relaxed);
        let silent = Duration::from_millis(now_ms.saturating_sub(last_ms));
        let is_ready = shared.metrics.ready.load(Ordering::Acquire);
        if !is_ready {
            // Cold weight-load phase: honor startup_timeout and do not queue ping floods before ready.
            if !shared.cfg.startup_timeout.is_zero() && silent >= shared.cfg.startup_timeout {
                shared
                    .metrics
                    .watchdog_kills
                    .fetch_add(1, Ordering::Relaxed);
                shared.fail_all_inflight(&format!(
                    "runner startup timeout after {} ms waiting for ready; restarting",
                    silent.as_millis()
                ));
                let ks = Arc::clone(&shared);
                let _ = tokio::task::spawn_blocking(move || ks.force_kill_current_child()).await;
            }
            continue;
        }

        // P1-1: Check per-request compute progress deadlines strictly from request token/progress/done
        // events (NEVER refreshed by pong from a separate reader thread!).
        let inter_token_timeout = shared.cfg.watchdog_timeout;
        let ttft_timeout = shared
            .cfg
            .prefill_watchdog_timeout
            .map_or(shared.cfg.watchdog_timeout, |pt| {
                pt.max(shared.cfg.watchdog_timeout)
            });
        let last_compute_ms = shared
            .metrics
            .last_compute_progress_ms
            .load(Ordering::Acquire);
        let compute_idle = Duration::from_millis(now_ms.saturating_sub(last_compute_ms));

        let mut kill_reason: Option<String> = None;
        let mut individually_stalled: Vec<(u64, InflightEntry, u64, &'static str)> = Vec::new();
        let is_v2_cb = shared.metrics.continuous_batching.load(Ordering::Acquire);
        let has_queued_progress = shared.metrics.queued_progress.load(Ordering::Acquire);
        if let Ok(mut table) = shared.inflight_map.write() {
            // P2-1 / P2-N3: If a cancelled v2 slot stays unconfirmed (zombie) past `ttft_timeout`
            // anchored at `max(cancelled_at_ms, last_compute_ms)`, force a full kill & restart.
            // Using `ttft_timeout` + `last_compute_ms` ensures a cancel during a legitimate long
            // monolithic prefill never kills healthy slots prematurely!
            if is_v2_cb && !ttft_timeout.is_zero() && !table.zombies.is_empty() {
                let oldest_zombie = table
                    .zombies
                    .iter()
                    .map(|(&id, &ts)| (id, now_ms.saturating_sub(ts.max(last_compute_ms))))
                    .max_by_key(|&(_, age)| age);
                if let Some((zid, age_ms)) = oldest_zombie
                    && Duration::from_millis(age_ms) >= ttft_timeout
                {
                    kill_reason = Some(format!(
                        "runner watchdog timeout (unconfirmed cancelled zombie slot req_id={zid} held {age_ms} ms); restarting"
                    ));
                }
            }
            if kill_reason.is_none() && !table.entries.is_empty() {
                if is_v2_cb {
                    // P6-01 / P2-2: Evaluate EVERY active v2 slot against its progress deadline:
                    // - Decoding slots strictly use their own `last_progress_ms` (immune to pong & siblings!).
                    // - Awaiting-first-token slots use their own `last_progress_ms` when the runner
                    //   advertises `queued_progress: true`, otherwise anchor at `max(last_progress_ms, last_compute_ms)`
                    //   so queued 128K prompts behind another slot's prefill are not prematurely cancelled.
                    let mut stale_ids: Vec<(u64, u64, &'static str, Duration)> = Vec::new();
                    for (&id, e) in table.entries.iter() {
                        let last_prog = e.last_progress_ms.load(Ordering::Relaxed);
                        let (deadline, phase, anchor) =
                            if e.awaiting_first_token.load(Ordering::Acquire) {
                                let a = if has_queued_progress {
                                    last_prog
                                } else {
                                    last_prog.max(last_compute_ms)
                                };
                                (ttft_timeout, "prefill", a)
                            } else {
                                (inter_token_timeout, "decode", last_prog)
                            };
                        if !deadline.is_zero() {
                            let gap = now_ms.saturating_sub(anchor);
                            if Duration::from_millis(gap) >= deadline {
                                stale_ids.push((id, gap, phase, deadline));
                            }
                        }
                    }
                    if !stale_ids.is_empty() {
                        let min_deadline = stale_ids
                            .iter()
                            .map(|(_, _, _, d)| *d)
                            .min()
                            .unwrap_or(inter_token_timeout);
                        let all_stalled = stale_ids.len() == table.entries.len();
                        if all_stalled && compute_idle >= min_deadline {
                            let (max_gap, phase) = stale_ids
                                .iter()
                                .max_by_key(|(_, g, _, _)| *g)
                                .map_or(
                                    (compute_idle.as_millis() as u64, "decode"),
                                    |(_, g, p, _)| (*g, *p),
                                );
                            kill_reason = Some(format!(
                                "runner watchdog timeout (all {} v2 slots stalled up to {} ms, phase={}); restarting",
                                table.entries.len(),
                                max_gap,
                                phase
                            ));
                        } else {
                            for (id, gap, phase, _) in stale_ids {
                                if let Some(entry) = table.entries.remove(&id) {
                                    // P2-1: Hold cancelled v2 slot as zombie until runner confirms!
                                    table.zombies.insert(id, now_ms);
                                    individually_stalled.push((id, entry, gap, phase));
                                }
                            }
                            if !individually_stalled.is_empty() {
                                sync_inflight_metrics_locked(&shared.metrics, &table);
                            }
                        }
                    }
                } else {
                    // Legacy v1 FIFO path: preserve exact Pass-5 semantics.
                    let any_decoding = table
                        .entries
                        .values()
                        .any(|e| !e.awaiting_first_token.load(Ordering::Acquire));
                    if any_decoding {
                        if !inter_token_timeout.is_zero() && compute_idle >= inter_token_timeout {
                            kill_reason = Some(format!(
                                "runner watchdog timeout (compute progress stalled {} ms with no token output, phase=decode); restarting",
                                compute_idle.as_millis()
                            ));
                        } else if !inter_token_timeout.is_zero() {
                            let stale_ids: Vec<(u64, u64)> = table
                                .entries
                                .iter()
                                .filter_map(|(&id, e)| {
                                    if !e.awaiting_first_token.load(Ordering::Acquire) {
                                        let gap = now_ms.saturating_sub(
                                            e.last_progress_ms.load(Ordering::Relaxed),
                                        );
                                        (Duration::from_millis(gap) >= inter_token_timeout)
                                            .then_some((id, gap))
                                    } else {
                                        None
                                    }
                                })
                                .collect();
                            for (id, gap) in stale_ids {
                                if let Some(entry) = table.entries.remove(&id) {
                                    individually_stalled.push((id, entry, gap, "decode"));
                                }
                            }
                            if !individually_stalled.is_empty() {
                                sync_inflight_metrics_locked(&shared.metrics, &table);
                            }
                        }
                    } else if !ttft_timeout.is_zero() {
                        let max_wait_ms = table
                            .entries
                            .values()
                            .map(|e| {
                                let anchor = e
                                    .last_progress_ms
                                    .load(Ordering::Relaxed)
                                    .max(last_compute_ms);
                                now_ms.saturating_sub(anchor)
                            })
                            .max()
                            .unwrap_or(0);
                        if Duration::from_millis(max_wait_ms) >= ttft_timeout {
                            kill_reason = Some(format!(
                                "runner watchdog timeout (compute progress stalled {} ms awaiting first token, phase=prefill); restarting",
                                max_wait_ms
                            ));
                        }
                    }
                }
            }
        }
        if !individually_stalled.is_empty() && !is_v2_cb {
            shared.slot_freed_notify.notify_waiters();
        }
        for (id, entry, gap_ms, phase) in individually_stalled {
            shared
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            shared
                .metrics
                .slot_timeouts
                .fetch_add(1, Ordering::Relaxed);
            let (_, used_slot) = deliver_terminal_event(
                entry.tx,
                entry.terminal_tx,
                RunnerTokenEvent {
                    id,
                    req_id: Some(id),
                    done: true,
                    error: Some(format!(
                        "runner request progress timeout after {gap_ms} ms with no token output (phase={phase})"
                    )),
                    ..RunnerTokenEvent::default()
                },
            );
            if used_slot {
                shared
                    .metrics
                    .terminal_slot_deliveries
                    .fetch_add(1, Ordering::Relaxed);
            }
            let _ = shared.send_line(shared.format_cancel_line(id));
        }

        if kill_reason.is_none() {
            let awaiting_prefill =
                shared.metrics.awaiting_first_token.load(Ordering::Acquire) > 0;
            let transport_timeout = if awaiting_prefill {
                ttft_timeout
            } else {
                inter_token_timeout
            };
            if !transport_timeout.is_zero() && silent >= transport_timeout {
                kill_reason = Some(format!(
                    "runner watchdog timeout after {} ms of silence (phase={}); restarting",
                    silent.as_millis(),
                    if awaiting_prefill { "prefill" } else { "steady" }
                ));
            }
        }

        if let Some(reason) = kill_reason {
            shared
                .metrics
                .watchdog_kills
                .fetch_add(1, Ordering::Relaxed);
            shared.fail_all_inflight(&reason);
            let ks = Arc::clone(&shared);
            let _ = tokio::task::spawn_blocking(move || ks.force_kill_current_child()).await;
            continue;
        }
        let seq = shared.next_ping_seq.fetch_add(1, Ordering::Relaxed);
        if shared
            .send_line(format!("{{\"cmd\":\"ping\",\"seq\":{seq}}}") )
            .is_ok()
        {
            shared.metrics.pings_sent.fetch_add(1, Ordering::Relaxed);
        }
    }
}

// ============================================================================
// Streaming NaN / OOV / Repetition-Loop Token Guard
// ============================================================================

/// Reason a streaming decode request was aborted by [`TokenStreamGuard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenGuardAbort {
    NonFiniteScore(String),
    OutOfVocab { token_id: i64, vocab_size: u32 },
    RepetitionLoop { window: usize, period: usize },
}

impl std::fmt::Display for TokenGuardAbort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFiniteScore(detail) => write!(f, "non-finite token score detected: {detail}"),
            Self::OutOfVocab {
                token_id,
                vocab_size,
            } => write!(
                f,
                "invalid out-of-vocab token id {token_id} (vocab_size={vocab_size})"
            ),
            Self::RepetitionLoop { window, period } => write!(
                f,
                "infinite repetition loop detected (period={period} sustained over {window} tokens)"
            ),
        }
    }
}

/// Per-request streaming sanity guard rejecting NaN/Inf scores, bad token IDs, and
/// exact `N`-token infinite repetition loops (identical token or exact 4-gram repeat).
#[derive(Debug, Clone)]
pub struct TokenStreamGuard {
    vocab_size: u32,
    max_repeat_window: usize,
    recent: VecDeque<u32>,
}

impl TokenStreamGuard {
    pub fn new(vocab_size: u32, max_repeat_window: usize) -> Self {
        Self {
            vocab_size,
            max_repeat_window,
            recent: VecDeque::with_capacity(max_repeat_window.min(256)),
        }
    }

    pub fn check_token(
        &mut self,
        tok: Option<i64>,
        prob: Option<f64>,
        logprob: Option<f64>,
        score_nan: Option<bool>,
    ) -> Result<(), TokenGuardAbort> {
        if score_nan == Some(true) {
            return Err(TokenGuardAbort::NonFiniteScore("runner flagged score_nan=true".to_owned()));
        }
        if let Some(p) = prob
            && (!p.is_finite() || p < 0.0 || p > 1.0001)
        {
            return Err(TokenGuardAbort::NonFiniteScore(format!("prob={p}")));
        }
        if let Some(lp) = logprob
            && (!lp.is_finite() && !lp.is_sign_negative())
        {
            return Err(TokenGuardAbort::NonFiniteScore(format!("logprob={lp}")));
        }
        if let Some(raw) = tok {
            if raw < 0 || (self.vocab_size > 0 && raw >= i64::from(self.vocab_size)) {
                return Err(TokenGuardAbort::OutOfVocab {
                    token_id: raw,
                    vocab_size: self.vocab_size,
                });
            }
            if self.max_repeat_window >= 2 {
                let w = self.max_repeat_window;
                if self.recent.len() == w {
                    self.recent.pop_front();
                }
                self.recent.push_back(raw as u32);
                if self.recent.len() == w {
                    let first = self.recent[0];
                    if self.recent.iter().all(|&t| t == first) {
                        return Err(TokenGuardAbort::RepetitionLoop {
                            window: w,
                            period: 1,
                        });
                    }
                    if w >= 8 {
                        let rep4 = (4..w).all(|i| self.recent[i] == self.recent[i - 4]);
                        if rep4 {
                            return Err(TokenGuardAbort::RepetitionLoop {
                                window: w,
                                period: 4,
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Streaming <think>...</think> & <tool_call>...</tool_call> Tag Parser
// (Supports GLM-5.3 XML, Qwen4 XML, JSON, multi/parallel tool calls, and
// incremental input_json_delta argument streaming with schema-aware typing.)
// ============================================================================

/// Optional model tool-call syntax preference for [`StreamingTagParser`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolCallFormat {
    /// Auto-detects GLM-5.3 XML, Qwen4 XML, and JSON `<tool_call>` payloads.
    #[default]
    Auto,
    /// GLM-5.3 XML (`<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`)
    /// with JSON fallback.
    GlmXml,
    /// Qwen4 XML (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`)
    /// with JSON fallback.
    QwenXml,
    /// JSON (`<tool_call>{"name":...,"arguments":...}</tool_call>`).
    Json,
    /// Suppresses all `<tool_call>` parsing (used when `tool_choice` is `"none"`, P2-3).
    Disabled,
}

/// Semantic delta emitted by [`StreamingTagParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedStreamDelta {
    Reasoning(String),
    Text(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgumentsDelta {
        index: usize,
        delta: String,
    },
    /// Legacy single-shot complete tool call variant.
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone)]
struct ActiveToolCall {
    index: usize,
    name: String,
    arg_count: usize,
    seen_keys: Vec<String>,
    current_key: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagMode {
    Text,
    Thinking,
    ToolDetect,
    ToolGlmKey,
    ToolGlmAfterKey,
    ToolGlmValueStreamString,
    ToolGlmValueBuffered { skip: bool },
    ToolGlmBetweenArgs,
    ToolQwenInFunction,
    ToolQwenParamStreamString { strip_leading_nl: bool },
    ToolQwenParamBuffered { skip: bool },
    ToolQwenAfterFunction,
    ToolJson,
    ToolInvalidUntilClose,
}

fn is_valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && !name
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '<' | '>' | '{' | '}' | '"' | '\''))
}

fn is_valid_zero_arg_tool_name(name: &str, tools: &[Value]) -> bool {
    if !is_valid_tool_name(name) {
        return false;
    }
    if tools.iter().any(|t| {
        t.get("function")
            .unwrap_or(t)
            .get("name")
            .and_then(Value::as_str)
            == Some(name)
    }) {
        return true;
    }
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':' | '/'))
}

fn strip_one_leading_nl(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("\r\n") {
        rest
    } else if let Some(rest) = s.strip_prefix('\n') {
        rest
    } else {
        s
    }
}

fn strip_one_trailing_nl(s: &str) -> &str {
    if let Some(rest) = s.strip_suffix("\r\n") {
        rest
    } else if let Some(rest) = s.strip_suffix('\n') {
        rest
    } else {
        s
    }
}

fn json_escape_inner(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    out.push_str(&json_escape_inner(s));
    out.push('"');
    out
}

fn find_earliest<'a>(haystack: &str, needles: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &needle in needles {
        if let Some(pos) = haystack.find(needle) {
            let replace = match best {
                None => true,
                Some((bp, bn)) => pos < bp || (pos == bp && needle.len() > bn.len()),
            };
            if replace {
                best = Some((pos, needle));
            }
        }
    }
    best
}

/// Finds `</tool_call>` in `s` outside any JSON string literal so tool arguments containing
/// literal `"</tool_call>"` do not prematurely terminate JSON tool calls.
fn find_json_tool_call_close(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let tag = b"</tool_call>";
    let mut in_str = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
        } else if b == b'"' {
            in_str = true;
            i += 1;
        } else if b == b'<' && bytes[i..].starts_with(tag) {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

/// Handles `<think>...</think>` and `<tool_call>...</tool_call>` (GLM-5.3 XML, Qwen4 XML, and JSON)
/// split across arbitrary token boundaries, emitting incremental `ToolCallStart` and
/// `ToolCallArgumentsDelta` (`input_json_delta`) events with unique monotonic tool-call IDs.
#[derive(Debug, Default)]
pub struct StreamingTagParser {
    mode: Option<TagMode>,
    format: ToolCallFormat,
    tools: Vec<Value>,
    buf: String,
    tool_buf: String,
    value_buf: String,
    thinking_strip_buf: String,
    pending_ws_after_tool: String,
    after_tool: bool,
    active_tool: Option<ActiveToolCall>,
    next_tool_index: usize,
    /// DeepSeek V4.1 DSML call blocks rewritten to JSON `<tool_call>` text (`enable_dsml`).
    dsml: Option<crate::dsv41_dsml::DsmlTranslator>,
}

impl StreamingTagParser {
    pub fn new() -> Self {
        Self::with_tools(Vec::new(), ToolCallFormat::Auto)
    }

    /// Creates a schema-aware parser configured with declared request tools and model format hint.
    pub fn with_tools(tools: Vec<Value>, format: ToolCallFormat) -> Self {
        Self {
            mode: Some(TagMode::Text),
            format,
            tools,
            buf: String::new(),
            tool_buf: String::new(),
            value_buf: String::new(),
            thinking_strip_buf: String::new(),
            pending_ws_after_tool: String::new(),
            after_tool: false,
            active_tool: None,
            next_tool_index: 0,
            dsml: None,
        }
    }

    fn longest_suffix_prefix(haystack: &str, needles: &[&str]) -> usize {
        let mut best = 0usize;
        for &n in needles {
            let max_k = haystack.len().min(n.len().saturating_sub(1));
            for k in (1..=max_k).rev() {
                if haystack.is_char_boundary(haystack.len() - k)
                    && n.is_char_boundary(k)
                    && haystack.ends_with(&n[..k])
                {
                    best = best.max(k);
                    break;
                }
            }
        }
        best
    }

    fn param_schema(&self, tool_name: &str, key: &str) -> Option<&Value> {
        self.tools
            .iter()
            .map(|t| t.get("function").unwrap_or(t))
            .find(|t| t.get("name").and_then(Value::as_str) == Some(tool_name))
            .and_then(|t| t.get("parameters").or_else(|| t.get("input_schema")))
            .and_then(|p| p.get("properties"))
            .and_then(|props| props.get(key))
    }

    fn declared_single_type<'a>(&'a self, tool_name: &str, key: &str) -> Option<&'a str> {
        let ty = self.param_schema(tool_name, key)?.get("type")?;
        if let Some(s) = ty.as_str() {
            return Some(s);
        }
        let arr = ty.as_array()?;
        if arr.len() == 1 {
            arr[0].as_str()
        } else {
            None
        }
    }

    fn is_declared_string(&self, tool_name: &str, key: &str) -> bool {
        self.declared_single_type(tool_name, key) == Some("string")
    }

    fn coerce_arg_value(&self, tool_name: &str, key: &str, raw: &str, qwen_mode: bool) -> Value {
        let single_ty = self.declared_single_type(tool_name, key);
        if single_ty == Some("string") {
            return Value::String(raw.to_owned());
        }
        let parse_slice = if qwen_mode { raw.trim() } else { raw };
        if qwen_mode && single_ty == Some("boolean") {
            if parse_slice == "True" {
                return Value::Bool(true);
            }
            if parse_slice == "False" {
                return Value::Bool(false);
            }
        }
        if qwen_mode && single_ty == Some("null") && parse_slice == "None" {
            return Value::Null;
        }
        serde_json::from_str::<Value>(parse_slice).unwrap_or_else(|_| Value::String(raw.to_owned()))
    }

    fn emit_text_chunk(&mut self, chunk: &str, out: &mut Vec<ParsedStreamDelta>) {
        if chunk.is_empty() {
            return;
        }
        if self.after_tool {
            if chunk.chars().all(char::is_whitespace) {
                self.pending_ws_after_tool.push_str(chunk);
                return;
            }
            let mut combined = std::mem::take(&mut self.pending_ws_after_tool);
            combined.push_str(chunk);
            self.after_tool = false;
            out.push(ParsedStreamDelta::Text(combined));
        } else {
            out.push(ParsedStreamDelta::Text(chunk.to_owned()));
        }
    }

    fn start_active_tool(
        &mut self,
        name: &str,
        explicit_id: Option<String>,
        out: &mut Vec<ParsedStreamDelta>,
    ) -> usize {
        self.pending_ws_after_tool.clear();
        self.after_tool = false;
        let idx = self.next_tool_index;
        self.next_tool_index += 1;
        let id = explicit_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(next_unique_tool_call_id);
        out.push(ParsedStreamDelta::ToolCallStart {
            index: idx,
            id,
            name: name.to_owned(),
        });
        out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
            index: idx,
            delta: "{".to_owned(),
        });
        self.active_tool = Some(ActiveToolCall {
            index: idx,
            name: name.to_owned(),
            arg_count: 0,
            seen_keys: Vec::new(),
            current_key: String::new(),
        });
        idx
    }

    fn close_active_tool(&mut self, out: &mut Vec<ParsedStreamDelta>) {
        if let Some(active) = self.active_tool.take() {
            out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                index: active.index,
                delta: "}".to_owned(),
            });
        }
    }

    /// Processes a chunk emitted while the runner explicitly reports `is_thinking = true`.
    /// Strips literal `<think>` and `</think>` delimiters (even split across arbitrary token
    /// boundaries) so they never leak into `reasoning_content` / Anthropic `thinking`.
    /// If non-empty text follows `</think>` inside the same chunk, it is parsed via [`Self::push`].
    pub fn push_thinking(&mut self, piece: &str) -> Vec<ParsedStreamDelta> {
        let mut out = Vec::new();
        if piece.is_empty() {
            return out;
        }
        self.thinking_strip_buf.push_str(piece);
        let mut trailing_after_close = String::new();
        loop {
            if let Some((pos, tag)) =
                find_earliest(&self.thinking_strip_buf, &["<think>", "</think>"])
            {
                if pos > 0 {
                    out.push(ParsedStreamDelta::Reasoning(
                        self.thinking_strip_buf[..pos].to_owned(),
                    ));
                }
                self.thinking_strip_buf.drain(..pos + tag.len());
                if tag == "</think>" && !self.thinking_strip_buf.is_empty() {
                    trailing_after_close = std::mem::take(&mut self.thinking_strip_buf);
                    break;
                }
            } else {
                let hold = Self::longest_suffix_prefix(
                    &self.thinking_strip_buf,
                    &["<think>", "</think>"],
                );
                let emit_len = self.thinking_strip_buf.len() - hold;
                if emit_len > 0 {
                    out.push(ParsedStreamDelta::Reasoning(
                        self.thinking_strip_buf[..emit_len].to_owned(),
                    ));
                    self.thinking_strip_buf.drain(..emit_len);
                }
                break;
            }
        }
        if !trailing_after_close.is_empty() {
            out.extend(self.push(&trailing_after_close));
        }
        out
    }

    /// Flushes any benign partial prefix held back by [`Self::push_thinking`] (e.g. `"<t"`).
    pub fn flush_pending_thinking(&mut self) -> Vec<ParsedStreamDelta> {
        if self.thinking_strip_buf.is_empty() {
            return Vec::new();
        }
        let tail = std::mem::take(&mut self.thinking_strip_buf);
        if tail == "<think>" || tail == "</think>" {
            Vec::new()
        } else {
            vec![ParsedStreamDelta::Reasoning(tail)]
        }
    }

    /// Reads DeepSeek V4.1 DSML tool call blocks (see `dsv41_dsml`).
    pub fn enable_dsml(&mut self) {
        self.dsml = Some(crate::dsv41_dsml::DsmlTranslator::default());
    }

    pub fn push(&mut self, piece: &str) -> Vec<ParsedStreamDelta> {
        if let Some(mut dsml) = self.dsml.take() {
            let translated = dsml.push(piece);
            let out = self.push(&translated);
            self.dsml = Some(dsml);
            return out;
        }
        let mut out = self.flush_pending_thinking();
        if piece.is_empty() {
            return out;
        }
        self.buf.push_str(piece);
        loop {
            let mode = self.mode.unwrap_or(TagMode::Text);
            match mode {
                TagMode::Text => {
                    let text_needles: &[&str] = if self.format == ToolCallFormat::Disabled {
                        &["<think>", "</think>"]
                    } else {
                        &["<think>", "</think>", "<tool_call>"]
                    };
                    if let Some((pos, tag)) = find_earliest(&self.buf, text_needles) {
                        if pos > 0 {
                            let prefix = self.buf[..pos].to_owned();
                            self.emit_text_chunk(&prefix, &mut out);
                        }
                        self.buf.drain(..pos + tag.len());
                        match tag {
                            "<think>" => {
                                self.pending_ws_after_tool.clear();
                                self.after_tool = false;
                                self.mode = Some(TagMode::Thinking);
                            }
                            "</think>" => {
                                // Strip unmatched stray closing delimiter silently.
                            }
                            "<tool_call>" => {
                                self.pending_ws_after_tool.clear();
                                self.tool_buf.clear();
                                self.value_buf.clear();
                                self.mode = Some(TagMode::ToolDetect);
                            }
                            _ => {}
                        }
                    } else {
                        let hold = Self::longest_suffix_prefix(&self.buf, text_needles);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            let prefix = self.buf[..emit_len].to_owned();
                            self.buf.drain(..emit_len);
                            self.emit_text_chunk(&prefix, &mut out);
                        }
                        break;
                    }
                }
                TagMode::Thinking => {
                    if let Some((pos, tag)) = find_earliest(&self.buf, &["</think>", "<think>"]) {
                        if pos > 0 {
                            out.push(ParsedStreamDelta::Reasoning(self.buf[..pos].to_owned()));
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == "</think>" {
                            self.mode = Some(TagMode::Text);
                        }
                    } else {
                        let hold =
                            Self::longest_suffix_prefix(&self.buf, &["</think>", "<think>"]);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            out.push(ParsedStreamDelta::Reasoning(
                                self.buf[..emit_len].to_owned(),
                            ));
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                TagMode::ToolDetect => {
                    let ws_len = self.buf.len() - self.buf.trim_start().len();
                    let trimmed_start = &self.buf[ws_len..];
                    if trimmed_start.is_empty() {
                        break;
                    }
                    if trimmed_start.starts_with('{') {
                        self.tool_buf.clear();
                        self.mode = Some(TagMode::ToolJson);
                        continue;
                    }
                    if trimmed_start.starts_with("</tool_call>") {
                        self.buf.drain(..ws_len + "</tool_call>".len());
                        self.mode = Some(TagMode::Text);
                        continue;
                    }
                    if self.format != ToolCallFormat::Json && trimmed_start.starts_with("<function=")
                    {
                        let name_start = ws_len + "<function=".len();
                        let close_tag = self.buf[name_start..].find("</tool_call>");
                        let gt_rel = self.buf[name_start..].find('>');
                        match (gt_rel, close_tag) {
                            (Some(gt), None) => {
                                let name = self.buf[name_start..name_start + gt].trim().to_owned();
                                if is_valid_tool_name(&name) {
                                    self.buf.drain(..name_start + gt + 1);
                                    self.start_active_tool(&name, None, &mut out);
                                    self.mode = Some(TagMode::ToolQwenInFunction);
                                } else {
                                    self.tool_buf.clear();
                                    self.mode = Some(TagMode::ToolInvalidUntilClose);
                                }
                                continue;
                            }
                            (Some(gt), Some(cp)) if gt < cp => {
                                let name = self.buf[name_start..name_start + gt].trim().to_owned();
                                if is_valid_tool_name(&name) {
                                    self.buf.drain(..name_start + gt + 1);
                                    self.start_active_tool(&name, None, &mut out);
                                    self.mode = Some(TagMode::ToolQwenInFunction);
                                } else {
                                    self.tool_buf.clear();
                                    self.mode = Some(TagMode::ToolInvalidUntilClose);
                                }
                                continue;
                            }
                            (_, Some(_)) => {
                                self.tool_buf.clear();
                                self.mode = Some(TagMode::ToolInvalidUntilClose);
                                continue;
                            }
                            (None, None) => break,
                        }
                    }
                    if trimmed_start.starts_with('<')
                        && ("<function=".starts_with(trimmed_start)
                            || "</tool_call>".starts_with(trimmed_start))
                    {
                        break;
                    }
                    if self.format == ToolCallFormat::Json {
                        self.tool_buf.clear();
                        self.mode = Some(TagMode::ToolInvalidUntilClose);
                        continue;
                    }
                    if let Some((pos, tag)) =
                        find_earliest(&self.buf, &["<arg_key>", "</tool_call>"])
                    {
                        if tag == "<arg_key>" {
                            let name = self.buf[..pos].trim().to_owned();
                            if is_valid_tool_name(&name) {
                                self.buf.drain(..pos + "<arg_key>".len());
                                self.start_active_tool(&name, None, &mut out);
                                self.mode = Some(TagMode::ToolGlmKey);
                            } else {
                                self.tool_buf.clear();
                                self.mode = Some(TagMode::ToolInvalidUntilClose);
                            }
                            continue;
                        }
                        // Found `</tool_call>` without `<arg_key>` or `<function=>`: zero-arg GLM call or prose.
                        let raw = self.buf[..pos].to_owned();
                        self.buf.drain(..pos + "</tool_call>".len());
                        let name = raw.trim();
                        if is_valid_zero_arg_tool_name(name, &self.tools) {
                            let idx = self.next_tool_index;
                            self.next_tool_index += 1;
                            out.push(ParsedStreamDelta::ToolCallStart {
                                index: idx,
                                id: next_unique_tool_call_id(),
                                name: name.to_owned(),
                            });
                            out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                                index: idx,
                                delta: "{}".to_owned(),
                            });
                            self.after_tool = true;
                        } else {
                            self.after_tool = false;
                            out.push(ParsedStreamDelta::Text(format!(
                                "<tool_call>{raw}</tool_call>"
                            )));
                        }
                        self.mode = Some(TagMode::Text);
                    } else {
                        break;
                    }
                }
                TagMode::ToolGlmKey => {
                    if let Some((pos, tag)) =
                        find_earliest(&self.buf, &["</arg_key>", "</tool_call>"])
                    {
                        if tag == "</arg_key>" {
                            let key = self.buf[..pos].trim().to_owned();
                            self.buf.drain(..pos + "</arg_key>".len());
                            if let Some(ref mut active) = self.active_tool {
                                active.current_key = key;
                            }
                            self.mode = Some(TagMode::ToolGlmAfterKey);
                        } else {
                            self.buf.drain(..pos + "</tool_call>".len());
                            self.close_active_tool(&mut out);
                            self.after_tool = true;
                            self.mode = Some(TagMode::Text);
                        }
                    } else {
                        break;
                    }
                }
                TagMode::ToolGlmAfterKey => {
                    if let Some((pos, tag)) =
                        find_earliest(&self.buf, &["<arg_value>", "</tool_call>"])
                    {
                        self.buf.drain(..pos + tag.len());
                        if tag == "<arg_value>" {
                            let (skip, is_str, delta_opt) =
                                if let Some(active) = self.active_tool.as_ref() {
                                    let k = active.current_key.as_str();
                                    let skip = k.is_empty() || active.seen_keys.iter().any(|s| s == k);
                                    let is_str = !skip && self.is_declared_string(&active.name, k);
                                    let delta_opt = if is_str {
                                        let comma = if active.arg_count > 0 { "," } else { "" };
                                        Some((
                                            active.index,
                                            format!("{comma}{}:\"", json_quote(k)),
                                        ))
                                    } else {
                                        None
                                    };
                                    (skip, is_str, delta_opt)
                                } else {
                                    (true, false, None)
                                };
                            if !skip && let Some(ref mut active) = self.active_tool {
                                let k = active.current_key.clone();
                                active.seen_keys.push(k);
                                if is_str {
                                    active.arg_count += 1;
                                }
                            }
                            if let Some((index, delta)) = delta_opt {
                                out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                                    index,
                                    delta,
                                });
                                self.mode = Some(TagMode::ToolGlmValueStreamString);
                            } else {
                                self.value_buf.clear();
                                self.mode = Some(TagMode::ToolGlmValueBuffered { skip });
                            }
                        } else {
                            self.close_active_tool(&mut out);
                            self.after_tool = true;
                            self.mode = Some(TagMode::Text);
                        }
                    } else {
                        break;
                    }
                }
                TagMode::ToolGlmValueStreamString => {
                    if let Some(pos) = self.buf.find("</arg_value>") {
                        let mut delta = json_escape_inner(&self.buf[..pos]);
                        delta.push('"');
                        self.buf.drain(..pos + "</arg_value>".len());
                        if let Some(ref active) = self.active_tool {
                            out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                                index: active.index,
                                delta,
                            });
                        }
                        self.mode = Some(TagMode::ToolGlmBetweenArgs);
                    } else {
                        let hold = Self::longest_suffix_prefix(&self.buf, &["</arg_value>"]);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            let delta = json_escape_inner(&self.buf[..emit_len]);
                            self.buf.drain(..emit_len);
                            if let Some(ref active) = self.active_tool {
                                out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                                    index: active.index,
                                    delta,
                                });
                            }
                        }
                        break;
                    }
                }
                TagMode::ToolGlmValueBuffered { skip } => {
                    if let Some(pos) = self.buf.find("</arg_value>") {
                        self.value_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + "</arg_value>".len());
                        let raw_val = std::mem::take(&mut self.value_buf);
                        if !skip
                            && let Some((index, name, key, arg_count)) =
                                self.active_tool.as_ref().map(|a| {
                                    (a.index, a.name.clone(), a.current_key.clone(), a.arg_count)
                                })
                        {
                            let coerced = self.coerce_arg_value(&name, &key, &raw_val, false);
                            let comma = if arg_count > 0 { "," } else { "" };
                            if let Some(ref mut a) = self.active_tool {
                                a.arg_count += 1;
                            }
                            out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                                index,
                                delta: format!("{comma}{}:{}", json_quote(&key), coerced),
                            });
                        }
                        self.mode = Some(TagMode::ToolGlmBetweenArgs);
                    } else {
                        let hold = Self::longest_suffix_prefix(&self.buf, &["</arg_value>"]);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            self.value_buf.push_str(&self.buf[..emit_len]);
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                TagMode::ToolGlmBetweenArgs => {
                    if let Some((pos, tag)) =
                        find_earliest(&self.buf, &["<arg_key>", "</tool_call>"])
                    {
                        self.buf.drain(..pos + tag.len());
                        if tag == "<arg_key>" {
                            self.mode = Some(TagMode::ToolGlmKey);
                        } else {
                            self.close_active_tool(&mut out);
                            self.after_tool = true;
                            self.mode = Some(TagMode::Text);
                        }
                    } else {
                        let hold = Self::longest_suffix_prefix(
                            &self.buf,
                            &["<arg_key>", "</tool_call>"],
                        );
                        let drop_len = self.buf.len() - hold;
                        if drop_len > 0 {
                            self.buf.drain(..drop_len);
                        }
                        break;
                    }
                }
                TagMode::ToolQwenInFunction => {
                    if let Some((pos, tag)) =
                        find_earliest(&self.buf, &["<parameter=", "</function>", "</tool_call>"])
                    {
                        match tag {
                            "<parameter=" => {
                                let key_start = pos + "<parameter=".len();
                                let Some(gt_rel) = self.buf[key_start..].find('>') else {
                                    break;
                                };
                                let key = self.buf[key_start..key_start + gt_rel].trim().to_owned();
                                self.buf.drain(..key_start + gt_rel + 1);
                                let (skip, is_str, delta_opt) =
                                    if let Some(active) = self.active_tool.as_ref() {
                                        let skip = key.is_empty()
                                            || active.seen_keys.iter().any(|s| s == &key);
                                        let is_str =
                                            !skip && self.is_declared_string(&active.name, &key);
                                        let delta_opt = if is_str {
                                            let comma = if active.arg_count > 0 { "," } else { "" };
                                            Some((
                                                active.index,
                                                format!("{comma}{}:\"", json_quote(&key)),
                                            ))
                                        } else {
                                            None
                                        };
                                        (skip, is_str, delta_opt)
                                    } else {
                                        (true, false, None)
                                    };
                                if let Some(ref mut active) = self.active_tool {
                                    active.current_key = key.clone();
                                    if !skip {
                                        active.seen_keys.push(key);
                                        if is_str {
                                            active.arg_count += 1;
                                        }
                                    }
                                }
                                if let Some((index, delta)) = delta_opt {
                                    out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                                        index,
                                        delta,
                                    });
                                    self.mode = Some(TagMode::ToolQwenParamStreamString {
                                        strip_leading_nl: true,
                                    });
                                } else {
                                    self.value_buf.clear();
                                    self.mode = Some(TagMode::ToolQwenParamBuffered { skip });
                                }
                            }
                            "</function>" => {
                                self.buf.drain(..pos + "</function>".len());
                                self.close_active_tool(&mut out);
                                self.mode = Some(TagMode::ToolQwenAfterFunction);
                            }
                            "</tool_call>" => {
                                self.buf.drain(..pos + "</tool_call>".len());
                                self.close_active_tool(&mut out);
                                self.after_tool = true;
                                self.mode = Some(TagMode::Text);
                            }
                            _ => break,
                        }
                    } else {
                        let hold = Self::longest_suffix_prefix(
                            &self.buf,
                            &["<parameter=", "</function>", "</tool_call>"],
                        );
                        let drop_len = self.buf.len() - hold;
                        if drop_len > 0 {
                            self.buf.drain(..drop_len);
                        }
                        break;
                    }
                }
                TagMode::ToolQwenParamStreamString {
                    mut strip_leading_nl,
                } => {
                    if strip_leading_nl {
                        if self.buf.is_empty() || self.buf == "\r" {
                            break;
                        }
                        if self.buf.starts_with("\r\n") {
                            self.buf.drain(..2);
                        } else if self.buf.starts_with('\n') {
                            self.buf.drain(..1);
                        }
                        strip_leading_nl = false;
                        self.mode = Some(TagMode::ToolQwenParamStreamString { strip_leading_nl });
                    }
                    if let Some(pos) = self.buf.find("</parameter>") {
                        let body = strip_one_trailing_nl(&self.buf[..pos]);
                        let mut delta = json_escape_inner(body);
                        delta.push('"');
                        self.buf.drain(..pos + "</parameter>".len());
                        if let Some(ref active) = self.active_tool {
                            out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                                index: active.index,
                                delta,
                            });
                        }
                        self.mode = Some(TagMode::ToolQwenInFunction);
                    } else {
                        let hold = Self::longest_suffix_prefix(
                            &self.buf,
                            &["\r\n</parameter>", "\n</parameter>", "</parameter>"],
                        );
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            let delta = json_escape_inner(&self.buf[..emit_len]);
                            self.buf.drain(..emit_len);
                            if let Some(ref active) = self.active_tool {
                                out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                                    index: active.index,
                                    delta,
                                });
                            }
                        }
                        break;
                    }
                }
                TagMode::ToolQwenParamBuffered { skip } => {
                    if let Some(pos) = self.buf.find("</parameter>") {
                        self.value_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + "</parameter>".len());
                        let raw_val = std::mem::take(&mut self.value_buf);
                        if !skip
                            && let Some((index, name, key, arg_count)) =
                                self.active_tool.as_ref().map(|a| {
                                    (a.index, a.name.clone(), a.current_key.clone(), a.arg_count)
                                })
                        {
                            let stripped = strip_one_trailing_nl(strip_one_leading_nl(&raw_val));
                            let coerced = self.coerce_arg_value(&name, &key, stripped, true);
                            let comma = if arg_count > 0 { "," } else { "" };
                            if let Some(ref mut a) = self.active_tool {
                                a.arg_count += 1;
                            }
                            out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                                index,
                                delta: format!("{comma}{}:{}", json_quote(&key), coerced),
                            });
                        }
                        self.mode = Some(TagMode::ToolQwenInFunction);
                    } else {
                        let hold = Self::longest_suffix_prefix(&self.buf, &["</parameter>"]);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            self.value_buf.push_str(&self.buf[..emit_len]);
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                TagMode::ToolQwenAfterFunction => {
                    if let Some((pos, tag)) =
                        find_earliest(&self.buf, &["<function=", "</tool_call>"])
                    {
                        if tag == "<function=" {
                            let name_start = pos + "<function=".len();
                            let Some(gt_rel) = self.buf[name_start..].find('>') else {
                                break;
                            };
                            let name = self.buf[name_start..name_start + gt_rel].trim().to_owned();
                            self.buf.drain(..name_start + gt_rel + 1);
                            if is_valid_tool_name(&name) {
                                self.start_active_tool(&name, None, &mut out);
                                self.mode = Some(TagMode::ToolQwenInFunction);
                            }
                        } else {
                            self.buf.drain(..pos + "</tool_call>".len());
                            self.after_tool = true;
                            self.mode = Some(TagMode::Text);
                        }
                    } else {
                        let hold = Self::longest_suffix_prefix(
                            &self.buf,
                            &["<function=", "</tool_call>"],
                        );
                        let drop_len = self.buf.len() - hold;
                        if drop_len > 0 {
                            self.buf.drain(..drop_len);
                        }
                        break;
                    }
                }
                TagMode::ToolJson => {
                    self.tool_buf.push_str(&self.buf);
                    self.buf.clear();
                    if let Some(pos) = find_json_tool_call_close(&self.tool_buf) {
                        let raw = self.tool_buf[..pos].trim().to_owned();
                        let rest = self.tool_buf[pos + "</tool_call>".len()..].to_owned();
                        self.tool_buf.clear();
                        self.buf.push_str(&rest);
                        self.flush_json_tool_call(&raw, &mut out);
                        self.mode = Some(TagMode::Text);
                    } else {
                        break;
                    }
                }
                TagMode::ToolInvalidUntilClose => {
                    if let Some(pos) = self.buf.find("</tool_call>") {
                        self.tool_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + "</tool_call>".len());
                        let raw = std::mem::take(&mut self.tool_buf);
                        self.after_tool = false;
                        out.push(ParsedStreamDelta::Text(format!(
                            "<tool_call>{raw}</tool_call>"
                        )));
                        self.mode = Some(TagMode::Text);
                    } else {
                        let hold = Self::longest_suffix_prefix(&self.buf, &["</tool_call>"]);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            self.tool_buf.push_str(&self.buf[..emit_len]);
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
            }
        }
        out
    }

    fn flush_json_tool_call(&mut self, raw: &str, out: &mut Vec<ParsedStreamDelta>) {
        if raw.is_empty() {
            return;
        }
        if let Ok(val) = serde_json::from_str::<Value>(raw)
            && let Some(name) = val
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        {
            let arguments = match val.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_owned(),
            };
            let idx = self.next_tool_index;
            self.next_tool_index += 1;
            let id = val
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| is_valid_tool_call_id(s))
                .map_or_else(next_unique_tool_call_id, str::to_owned);
            out.push(ParsedStreamDelta::ToolCallStart {
                index: idx,
                id,
                name: name.to_owned(),
            });
            out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                index: idx,
                delta: arguments,
            });
            self.after_tool = true;
        } else {
            self.after_tool = false;
            out.push(ParsedStreamDelta::Text(format!(
                "<tool_call>{raw}</tool_call>"
            )));
        }
    }

    /// Returns `true` if a `<tool_call>` block is currently open and incomplete (P1-3).
    pub fn has_incomplete_tool_call(&self) -> bool {
        self.active_tool.is_some()
            || matches!(
                self.mode,
                Some(
                    TagMode::ToolDetect
                        | TagMode::ToolJson
                        | TagMode::ToolGlmKey
                        | TagMode::ToolGlmAfterKey
                        | TagMode::ToolGlmValueStreamString
                        | TagMode::ToolGlmValueBuffered { .. }
                        | TagMode::ToolGlmBetweenArgs
                        | TagMode::ToolQwenInFunction
                        | TagMode::ToolQwenParamStreamString { .. }
                        | TagMode::ToolQwenParamBuffered { .. }
                )
            )
    }

    pub fn finish(&mut self) -> Vec<ParsedStreamDelta> {
        if let Some(mut dsml) = self.dsml.take() {
            let rest = dsml.finish();
            let mut out = self.push(&rest);
            out.extend(self.finish());
            return out;
        }
        let mut out = self.flush_pending_thinking();
        let tail = std::mem::take(&mut self.buf);
        match self.mode.unwrap_or(TagMode::Text) {
            TagMode::Text => {
                if !tail.is_empty() {
                    self.emit_text_chunk(&tail, &mut out);
                }
                self.pending_ws_after_tool.clear();
            }
            TagMode::Thinking => {
                if !tail.is_empty() && tail != "<think>" && tail != "</think>" {
                    out.push(ParsedStreamDelta::Reasoning(tail));
                }
            }
            TagMode::ToolDetect | TagMode::ToolJson | TagMode::ToolInvalidUntilClose => {
                self.tool_buf.push_str(&tail);
                if !self.tool_buf.is_empty() {
                    let raw = std::mem::take(&mut self.tool_buf);
                    out.push(ParsedStreamDelta::Text(format!("<tool_call>{raw}")));
                }
            }
            TagMode::ToolGlmValueStreamString | TagMode::ToolQwenParamStreamString { .. } => {
                if !tail.is_empty()
                    && let Some(ref active) = self.active_tool
                {
                    out.push(ParsedStreamDelta::ToolCallArgumentsDelta {
                        index: active.index,
                        delta: json_escape_inner(&tail),
                    });
                }
                self.active_tool = None;
            }
            TagMode::ToolGlmKey
            | TagMode::ToolGlmAfterKey
            | TagMode::ToolGlmValueBuffered { .. }
            | TagMode::ToolGlmBetweenArgs
            | TagMode::ToolQwenInFunction
            | TagMode::ToolQwenParamBuffered { .. }
            | TagMode::ToolQwenAfterFunction => {
                self.value_buf.clear();
                self.active_tool = None;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn solo_admit_bypasses_only_an_idle_window() {
        assert!(solo_bypass_enabled(None));
        assert!(solo_bypass_enabled(Some("1")));
        assert!(!solo_bypass_enabled(Some("0")));
        assert!(!solo_bypass_enabled(Some(" OFF ")));
        assert!(solo_admit(1, 1, 0));
        assert!(!solo_admit(2, 1, 0));
        assert!(!solo_admit(1, 2, 0));
        assert!(!solo_admit(1, 1, 1));
        assert!(!solo_admit(1, 0, 0));
    }

    fn collect_tools(deltas: &[ParsedStreamDelta]) -> Vec<(usize, String, String, String)> {
        let mut out: Vec<(usize, String, String, String)> = Vec::new();
        for d in deltas {
            match d {
                ParsedStreamDelta::ToolCallStart { index, id, name } => {
                    out.push((*index, id.clone(), name.clone(), String::new()));
                }
                ParsedStreamDelta::ToolCallArgumentsDelta { index, delta } => {
                    if let Some(entry) = out.iter_mut().find(|e| e.0 == *index) {
                        entry.3.push_str(delta);
                    }
                }
                ParsedStreamDelta::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                } => {
                    out.push((*index, id.clone(), name.clone(), arguments.clone()));
                }
                _ => {}
            }
        }
        out
    }

    #[test]
    fn streaming_tag_parser_handles_split_think_and_tool_call() {
        let mut p = StreamingTagParser::new();
        let mut all = Vec::new();
        for piece in [
            "<thi",
            "nk>step ",
            "1</thi",
            "nk>hi ",
            "<tool_",
            "call>{\"name\":\"add\",\"arguments\":{\"a\":1}}</tool",
            "_call>done",
        ] {
            all.extend(p.push(piece));
        }
        all.extend(p.finish());

        let reasoning: String = all
            .iter()
            .filter_map(|d| match d {
                ParsedStreamDelta::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let text: String = all
            .iter()
            .filter_map(|d| match d {
                ParsedStreamDelta::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let tools: Vec<_> = collect_tools(&all)
            .into_iter()
            .map(|(_, _, name, args)| (name, args))
            .collect();
        assert_eq!(reasoning, "step 1");
        assert_eq!(text, "hi done");
        assert_eq!(tools, vec![("add".to_owned(), "{\"a\":1}".to_owned())]);
    }

    #[test]
    fn streaming_tag_parser_handles_glm53_xml_incremental_and_parallel_calls() {
        let tools = vec![json!({
            "name": "Write",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "line": {"type": "integer"},
                    "tags": {"type": "array"}
                }
            }
        })];
        let payload = concat!(
            "plan ",
            "<tool_call>Write",
            "<arg_key>path</arg_key><arg_value>  true </arg_value>",
            "<arg_key>content</arg_key><arg_value>a=\"1\"\n</tool_call>\n🦀</arg_value>",
            "<arg_key>line</arg_key><arg_value>42</arg_value>",
            "<arg_key>tags</arg_key><arg_value>[\"x\", \"y\"]</arg_value>",
            "</tool_call>\n",
            "<tool_call>get_time</tool_call>\n",
        );

        // Verify incremental emission BEFORE </tool_call> arrives and chunk-width invariance.
        for width in [1usize, 2, 3, 7, 19, payload.len()] {
            let mut p = StreamingTagParser::with_tools(tools.clone(), ToolCallFormat::GlmXml);
            let mut all = Vec::new();
            let mut arg_deltas_before_close = 0usize;
            let mut saw_close = false;
            let chars: Vec<char> = payload.chars().collect();
            for chunk in chars.chunks(width) {
                let s: String = chunk.iter().collect();
                if s.contains("</arg_value></tool_call>") || s == ">" && all.iter().any(|d| matches!(d, ParsedStreamDelta::ToolCallStart { index: 1, .. })) {
                    saw_close = true;
                }
                let ds = p.push(&s);
                if !saw_close {
                    arg_deltas_before_close += ds
                        .iter()
                        .filter(|d| matches!(d, ParsedStreamDelta::ToolCallArgumentsDelta { index: 0, .. }))
                        .count();
                }
                all.extend(ds);
            }
            all.extend(p.finish());
            if width <= 3 {
                assert!(
                    arg_deltas_before_close > 5,
                    "expected incremental input_json_delta streaming for width={width}, got {arg_deltas_before_close}"
                );
            }
            let text: String = all
                .iter()
                .filter_map(|d| match d {
                    ParsedStreamDelta::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(text, "plan ", "inter-tool whitespace must be suppressed (width={width})");
            let parsed = collect_tools(&all);
            assert_eq!(parsed.len(), 2, "width={width}");
            assert_ne!(parsed[0].1, parsed[1].1, "tool IDs must be unique");
            assert_eq!(parsed[0].2, "Write");
            let args0: Value = serde_json::from_str(&parsed[0].3).expect("valid GLM JSON args");
            assert_eq!(args0["path"], "  true ");
            assert_eq!(args0["content"], "a=\"1\"\n</tool_call>\n🦀");
            assert_eq!(args0["line"], 42);
            assert_eq!(args0["tags"], json!(["x", "y"]));
            assert_eq!(parsed[1].2, "get_time");
            assert_eq!(parsed[1].3, "{}");
        }
    }

    #[test]
    fn streaming_tag_parser_handles_qwen4_xml_multiline_indented_and_parallel_calls() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "Edit",
                "parameters": {
                    "properties": {
                        "file": {"type": "string"},
                        "code": {"type": "string"},
                        "replace_all": {"type": "boolean"},
                        "count": {"type": "integer"}
                    }
                }
            }
        })];
        let payload = concat!(
            "<tool_call>\n",
            "<function=Edit>\n",
            "<parameter=file>\ntrue\n</parameter>\n",
            "<parameter=code>\n  def f():\n      return \"</tool_call>\"\n\n</parameter>\n",
            "<parameter=replace_all>\nTrue\n</parameter>\n",
            "<parameter=count>\n3\n</parameter>\n",
            "</function>\n",
            "</tool_call>\n\n",
            "<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>",
        );
        for width in [1usize, 2, 5, 13, payload.len()] {
            let mut p = StreamingTagParser::with_tools(tools.clone(), ToolCallFormat::QwenXml);
            let mut all = Vec::new();
            let chars: Vec<char> = payload.chars().collect();
            for chunk in chars.chunks(width) {
                let s: String = chunk.iter().collect();
                all.extend(p.push(&s));
            }
            all.extend(p.finish());
            let parsed = collect_tools(&all);
            assert_eq!(parsed.len(), 2, "width={width}");
            assert_ne!(parsed[0].1, parsed[1].1);
            assert_eq!(parsed[0].2, "Edit");
            let a0: Value = serde_json::from_str(&parsed[0].3).expect("valid Qwen JSON args");
            assert_eq!(a0["file"], "true");
            assert_eq!(a0["code"], "  def f():\n      return \"</tool_call>\"\n");
            assert_eq!(a0["replace_all"], true);
            assert_eq!(a0["count"], 3);
            assert_eq!(parsed[1].2, "Bash");
            let a1: Value = serde_json::from_str(&parsed[1].3).expect("valid Qwen Bash args");
            assert_eq!(a1["command"], "ls -la");
        }

        // JSON tool call containing literal `</tool_call>` inside string argument + malformed fallback.
        let mut jp = StreamingTagParser::new();
        let mut jall = jp.push(r#"<tool_call>{"name":"Write","arguments":{"body":"x </tool_call> y"}}</tool_call>"#);
        jall.extend(jp.push("<tool_call>not a valid tool call prose</tool_call>"));
        jall.extend(jp.finish());
        let jt = collect_tools(&jall);
        assert_eq!(jt.len(), 1);
        let ja: Value = serde_json::from_str(&jt[0].3).unwrap();
        assert_eq!(ja["body"], "x </tool_call> y");
        let jtxt: String = jall
            .iter()
            .filter_map(|d| match d {
                ParsedStreamDelta::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(jtxt, "<tool_call>not a valid tool call prose</tool_call>");
    }

    #[test]
    fn push_thinking_strips_split_think_delimiters_without_leaking() {
        let mut p = StreamingTagParser::new();
        let mut out = Vec::new();
        for piece in ["<thi", "nk>step ", "1 < 2", "</thi", "nk>"] {
            out.extend(p.push_thinking(piece));
        }
        out.extend(p.push("visible</think> ok"));
        out.extend(p.finish());
        let reasoning: String = out
            .iter()
            .filter_map(|d| match d {
                ParsedStreamDelta::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let text: String = out
            .iter()
            .filter_map(|d| match d {
                ParsedStreamDelta::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "step 1 < 2");
        assert_eq!(text, "visible ok");
        assert!(!reasoning.contains("<think>") && !reasoning.contains("</think>"));
        assert!(!text.contains("</think>"));
    }

    #[test]
    fn runner_generate_request_omits_empty_or_null_levers_on_wire() {
        let mut req = RunnerGenerateRequest {
            cmd: "generate".into(),
            id: 1,
            prompt_ids: vec![1, 2],
            max_tokens: 4,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            stop: Vec::new(),
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            reasoning_effort: "high".into(),
            cached_prefix_tokens: 0,
            prefix_block_hashes: Vec::new(),
            vocab_bitmask: None,
            levers: Value::Null,
            ..RunnerGenerateRequest::default()
        };
        let s_null = serde_json::to_string(&req).unwrap();
        assert!(!s_null.contains("\"levers\""), "s_null={s_null}");
        req.levers = json!({});
        let s_empty = serde_json::to_string(&req).unwrap();
        assert!(!s_empty.contains("\"levers\""), "s_empty={s_empty}");
        req.levers = json!({"warm_tpc_icache": false});
        let s_set = serde_json::to_string(&req).unwrap();
        assert!(s_set.contains("\"levers\":{\"warm_tpc_icache\":false}"), "s_set={s_set}");
    }

    #[tokio::test]
    async fn watchdog_allows_slow_cold_startup_and_kills_stalled_post_ready_runner() {
        // Simulates a runner whose silent cold weight load (320ms) exceeds steady-state
        // watchdog_timeout (120ms) while staying under startup_timeout (1500ms). After ready,
        // prompt_ids=[777] triggers a silent hang (no stdout, no pong, no stderr) which MUST be
        // caught and killed by the steady-state watchdog.
        let script = r#"
import json, sys, time
sys.stderr.write("loading rank shard 0...\n")
sys.stderr.flush()
time.sleep(0.32)
print(json.dumps({"event": "ready", "model": "mock-slow-boot"}), flush=True)
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        print(json.dumps({"event": "pong", "seq": msg.get("seq", 0)}), flush=True)
    elif cmd == "shutdown":
        sys.exit(0)
    elif cmd == "generate":
        rid = msg["id"]
        if msg.get("prompt_ids") == [777]:
            time.sleep(5.0)
            continue
        print(json.dumps({"id": rid, "tok": 5, "text": "booted-ok", "done": True}), flush=True)
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::from_millis(40);
        cfg.startup_timeout = Duration::from_millis(1_500);
        cfg.watchdog_timeout = Duration::from_millis(140);
        cfg.prefill_watchdog_timeout = None;
        cfg.restart_backoff_base = Duration::from_millis(20);
        cfg.max_restarts = Some(2);

        let bridge = RunnerBridge::spawn(cfg).expect("spawn slow-startup mock runner");
        assert!(!bridge.is_ready(), "must start not-ready before ready event");

        for _ in 0..80 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(bridge.is_ready(), "runner failed to reach ready state");
        assert_eq!(
            bridge.snapshot().watchdog_kills,
            0,
            "cold startup (> watchdog_timeout, < startup_timeout) must NOT be killed!"
        );
        assert_eq!(bridge.snapshot().restarts, 0);

        let make_req = |ids: Vec<u32>| RunnerGenerateRequest {
            cmd: "generate".into(),
            id: 0,
            prompt_ids: ids,
            max_tokens: 8,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            stop: Vec::new(),
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            reasoning_effort: "high".into(),
            cached_prefix_tokens: 0,
            prefix_block_hashes: Vec::new(),
            vocab_bitmask: None,
            levers: Value::Null,
            ..RunnerGenerateRequest::default()
        };

        let mut ok_stream = bridge.submit(make_req(vec![1])).await.unwrap();
        let ev = ok_stream.recv().await.unwrap();
        assert_eq!(ev.text.as_deref(), Some("booted-ok"));
        assert!(ev.done);

        // Now trigger a genuine post-ready silent stall -> watchdog MUST kill it promptly.
        let mut hung = bridge.submit(make_req(vec![777])).await.unwrap();
        let err_ev = tokio::time::timeout(Duration::from_secs(2), hung.recv())
            .await
            .expect("watchdog must kill hung post-ready runner promptly")
            .expect("error event emitted on watchdog kill");
        assert!(
            err_ev
                .error
                .as_deref()
                .is_some_and(|e| e.contains("watchdog timeout")),
            "unexpected error: {:?}",
            err_ev.error
        );
        assert!(bridge.snapshot().watchdog_kills >= 1);
        bridge.shutdown();
    }

    /// Mock runner for the poison tests: prompt 666 poisons the process for good (like a card
    /// whose compute stream timed out); 555 fails one request without poisoning; anything else
    /// answers `ok` unless the process is poisoned. A respawned process starts clean.
    const POISON_MOCK_RUNNER: &str = r#"
import json, sys
print(json.dumps({"event": "ready", "model": "mock-poison"}), flush=True)
poisoned = False
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        print(json.dumps({"event": "pong", "seq": msg.get("seq", 0)}), flush=True)
    elif cmd == "shutdown":
        sys.exit(0)
    elif cmd == "generate":
        rid = msg["id"]
        ids = msg.get("prompt_ids")
        if ids == [666]:
            poisoned = True
        if poisoned:
            err = "device compute stream poisoned after CG timeout (restart runner)"
            print(json.dumps({"id": rid, "error": err, "done": True}), flush=True)
        elif ids == [555]:
            print(json.dumps({"id": rid, "error": "prompt exceeds max_seq", "done": True}), flush=True)
        else:
            print(json.dumps({"id": rid, "tok": 5, "text": "ok", "done": True}), flush=True)
"#;

    fn poison_mock_bridge() -> RunnerBridge {
        let mut cfg = RunnerBridgeConfig::new(
            "python3",
            vec!["-u".into(), "-c".into(), POISON_MOCK_RUNNER.into()],
        );
        cfg.heartbeat_interval = Duration::from_millis(50);
        cfg.startup_timeout = Duration::from_millis(5_000);
        cfg.watchdog_timeout = Duration::from_millis(5_000);
        cfg.prefill_watchdog_timeout = None;
        cfg.restart_backoff_base = Duration::from_millis(20);
        cfg.max_restarts = Some(3);
        RunnerBridge::spawn(cfg).expect("spawn poison mock runner")
    }

    fn poison_mock_request(ids: Vec<u32>) -> RunnerGenerateRequest {
        RunnerGenerateRequest {
            cmd: "generate".into(),
            prompt_ids: ids,
            max_tokens: 8,
            top_p: 1.0,
            reasoning_effort: "high".into(),
            levers: Value::Null,
            ..RunnerGenerateRequest::default()
        }
    }

    async fn wait_ready(bridge: &RunnerBridge) {
        for _ in 0..150 {
            if bridge.is_ready() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("mock runner never reached ready");
    }

    async fn first_event(bridge: &RunnerBridge, ids: Vec<u32>) -> RunnerTokenEvent {
        let mut stream = bridge.submit(poison_mock_request(ids)).await.expect("submit");
        tokio::time::timeout(Duration::from_secs(3), stream.recv())
            .await
            .expect("runner must answer within 3 s")
            .expect("runner must send an event")
    }

    #[tokio::test]
    async fn poisoned_runner_is_restarted_and_serves_again() {
        // R194: a card poisoned after a CG timeout fails every request until the runner process
        // restarts. The bridge must restart it on the first poison error, not wait for a human.
        let bridge = poison_mock_bridge();
        wait_ready(&bridge).await;
        let poisoned = first_event(&bridge, vec![666]).await;
        assert!(
            poisoned.error.as_deref().is_some_and(|e| e.contains("poisoned")),
            "unexpected first event: {:?}",
            poisoned.error
        );

        let mut restarted = false;
        for _ in 0..150 {
            if bridge.snapshot().restarts >= 1 && bridge.is_ready() {
                restarted = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(restarted, "poisoned runner was not restarted within 3 s");
        let healed = first_event(&bridge, vec![1]).await;
        assert_eq!(healed.text.as_deref(), Some("ok"), "error after restart: {:?}", healed.error);
        assert_eq!(bridge.snapshot().restarts, 1, "one poison must cost exactly one restart");
        assert_eq!(bridge.snapshot().poison_restarts, 1);
        bridge.shutdown();
    }

    #[tokio::test]
    async fn ordinary_runner_error_does_not_restart_runner() {
        let bridge = poison_mock_bridge();
        wait_ready(&bridge).await;
        let failed = first_event(&bridge, vec![555]).await;
        assert_eq!(failed.error.as_deref(), Some("prompt exceeds max_seq"));
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(bridge.snapshot().restarts, 0, "a plain request error must not restart");
        assert_eq!(bridge.snapshot().poison_restarts, 0);
        let fine = first_event(&bridge, vec![1]).await;
        assert_eq!(fine.text.as_deref(), Some("ok"));
        bridge.shutdown();
    }

    #[test]
    fn poison_error_matcher_is_narrow() {
        for hit in [
            "device compute stream poisoned after CG timeout (restart runner)",
            "compute1 submit_and_wait timed out (card poisoned)",
            "forward_tokens refused: card is poisoned",
            "card closed or poisoned",
        ] {
            assert!(is_runner_poison_error(hit), "should match: {hit}");
        }
        for miss in [
            "prompt exceeds max_seq",
            "runner mutex poisoned",
            "engine mutex poisoned",
            "SharedM64 fallback poisoned sm64 cache key",
        ] {
            assert!(!is_runner_poison_error(miss), "should not match: {miss}");
        }
    }

    #[tokio::test]
    async fn watchdog_stderr_heartbeats_preserve_runner_past_startup_timeout() {
        // Total boot time (320ms) exceeds startup_timeout (150ms), while stderr loading lines
        // arrive every 50ms. Because stderr touches activity during startup, zero kills occur!
        let script = r#"
import json, sys, time
for i in range(6):
    sys.stderr.write(f"loading layer {i}\n")
    sys.stderr.flush()
    time.sleep(0.055)
print(json.dumps({"event": "ready", "model": "mock-stderr-hb"}), flush=True)
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    if msg.get("cmd") == "ping":
        print(json.dumps({"event": "pong", "seq": msg.get("seq", 0)}), flush=True)
    elif msg.get("cmd") == "shutdown":
        sys.exit(0)
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::from_millis(35);
        cfg.startup_timeout = Duration::from_millis(150);
        cfg.watchdog_timeout = Duration::from_millis(150);
        cfg.max_restarts = Some(1);

        let bridge = RunnerBridge::spawn(cfg).expect("spawn stderr-hb mock runner");
        for _ in 0..80 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(bridge.is_ready(), "stderr heartbeats must keep runner alive to ready");
        assert_eq!(bridge.snapshot().watchdog_kills, 0);
        assert_eq!(bridge.snapshot().restarts, 0);
        bridge.shutdown();
    }

    #[test]
    fn token_stream_guard_catches_nan_oov_and_repeat_loops() {
        let mut g = TokenStreamGuard::new(100, 12);
        assert!(matches!(
            g.check_token(Some(1), Some(f64::NAN), None, None),
            Err(TokenGuardAbort::NonFiniteScore(_))
        ));
        assert!(matches!(
            g.check_token(Some(1), None, None, Some(true)),
            Err(TokenGuardAbort::NonFiniteScore(_))
        ));
        assert!(matches!(
            g.check_token(Some(100), Some(0.5), None, None),
            Err(TokenGuardAbort::OutOfVocab {
                token_id: 100,
                vocab_size: 100
            })
        ));

        // Period-1 infinite repeat of token 7 over window=12.
        let mut g1 = TokenStreamGuard::new(100, 12);
        for _ in 0..11 {
            assert!(g1.check_token(Some(7), Some(0.9), None, None).is_ok());
        }
        assert_eq!(
            g1.check_token(Some(7), Some(0.9), None, None),
            Err(TokenGuardAbort::RepetitionLoop {
                window: 12,
                period: 1
            })
        );

        // Period-4 repeated 4-gram [10, 20, 30, 40] x 3 = 12 tokens.
        let mut g4 = TokenStreamGuard::new(100, 12);
        let pat = [10i64, 20, 30, 40];
        for i in 0..11 {
            assert!(g4.check_token(Some(pat[i % 4]), Some(0.5), None, None).is_ok());
        }
        assert_eq!(
            g4.check_token(Some(pat[11 % 4]), Some(0.5), None, None),
            Err(TokenGuardAbort::RepetitionLoop {
                window: 12,
                period: 4
            })
        );

        // Window 0 disables repetition loop abort.
        let mut g_off = TokenStreamGuard::new(100, 0);
        for _ in 0..128 {
            assert!(g_off.check_token(Some(7), Some(0.9), None, None).is_ok());
        }
    }

    #[tokio::test]
    async fn runner_bridge_streams_cancels_pings_and_auto_restarts() {
        // Inline POSIX python3 mock runner speaking the exact --serve-stdio JSONL contract.
        let script = r#"
import json, sys, time
print(json.dumps({"event": "ready", "model": "mock"}), flush=True)
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        print(json.dumps({"event": "pong", "seq": msg.get("seq", 0)}), flush=True)
    elif cmd == "shutdown":
        sys.exit(0)
    elif cmd == "cancel":
        continue
    elif cmd == "generate":
        rid = msg["id"]
        pids = msg.get("prompt_ids", [])
        if pids == [999]:
            sys.stderr.write("simulated crash\n")
            sys.stderr.flush()
            sys.exit(42)
        if pids == [888]:
            print(json.dumps({"id": rid, "tok": 1, "text": "slow", "is_thinking": False, "done": False}), flush=True)
            time.sleep(0.5)
            continue
        print(json.dumps({"id": rid, "tok": 10, "text": "plan", "is_thinking": True, "done": False}), flush=True)
        print(json.dumps({"id": rid, "tok": 11, "text": "ok", "is_thinking": False, "done": True, "stats": {"output_tokens": 2, "free_hbm_gib": 64.0}}), flush=True)
"#;
        let mut cfg = RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::from_millis(0);
        cfg.restart_backoff_base = Duration::from_millis(25);
        cfg.restart_backoff_max = Duration::from_millis(100);
        cfg.max_restarts = Some(3);
        cfg.max_inflight = 2;

        let bridge = RunnerBridge::spawn(cfg).expect("spawn mock runner");
        bridge.send_ping().expect("send ping");

        let make_req = |ids: Vec<u32>| RunnerGenerateRequest {
            cmd: "generate".into(),
            id: 0,
            prompt_ids: ids,
            max_tokens: 16,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(7),
            stop: Vec::new(),
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            reasoning_effort: "high".into(),
            cached_prefix_tokens: 0,
            prefix_block_hashes: Vec::new(),
            vocab_bitmask: None,
            levers: json!({}),
            ..RunnerGenerateRequest::default()
        };

        // 1) Normal streaming token + stats + free HBM report.
        let mut stream = bridge.submit(make_req(vec![1, 2, 3])).await.unwrap();
        let e1 = stream.recv().await.unwrap();
        assert_eq!(e1.text.as_deref(), Some("plan"));
        assert_eq!(e1.is_thinking, Some(true));
        let e2 = stream.recv().await.unwrap();
        assert_eq!(e2.text.as_deref(), Some("ok"));
        assert!(e2.done);
        assert!(bridge.last_free_hbm_bytes().unwrap() > 60 * 1024 * 1024 * 1024);

        // 2) Explicit cancellation + backpressure limit release on slow requests.
        let mut slow = bridge.submit(make_req(vec![888])).await.unwrap();
        let mut slow2 = bridge.submit(make_req(vec![888])).await.unwrap();
        assert!(
            bridge.submit(make_req(vec![1])).await.is_err(),
            "3rd active request must hit max_inflight=2 backpressure"
        );
        let first = slow.recv().await.unwrap();
        assert_eq!(first.text.as_deref(), Some("slow"));
        slow.cancel();
        slow2.cancel();
        assert_eq!(bridge.snapshot().requests_cancelled, 2);

        // 3) Crash auto-restart with backoff + stderr capture.
        let mut crash_stream = bridge.submit(make_req(vec![999])).await.unwrap();
        let crash_ev = crash_stream.recv().await.unwrap();
        assert!(
            crash_ev
                .error
                .as_deref()
                .is_some_and(|e| e.contains("simulated crash") || e.contains("42")),
            "unexpected crash error: {:?}",
            crash_ev.error
        );
        for _ in 0..40 {
            if bridge.snapshot().restarts >= 1 && bridge.is_alive() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(bridge.snapshot().restarts >= 1);
        let mut recovered = bridge.submit(make_req(vec![5, 6])).await.unwrap();
        let r1 = recovered.recv().await.unwrap();
        assert_eq!(r1.text.as_deref(), Some("plan"));
        let _ = recovered.recv().await;

        bridge.shutdown();
        assert!(!bridge.is_alive());
    }

    #[tokio::test]
    async fn watchdog_catches_hung_compute_even_when_ping_pong_thread_stays_alive() {
        // Adversarial test: dedicated reader thread keeps answering pings with pong
        // while the compute thread hangs in prefill (seed=1) or mid-decode (seed=2), PLUS tests
        // that runner id==0 error lines immediately fail in-flight requests cleanly!
        let script = r#"
import json, sys, threading, time
out_mu = threading.Lock()
def emit(obj):
    with out_mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def compute(msg):
    rid = msg["id"]
    seed = msg.get("seed")
    if seed == 1:
        # Hang in prefill forever while reader thread keeps replying pong!
        time.sleep(5.0)
    elif seed == 2:
        # Emit token 1 then hang mid-decode while reader thread keeps replying pong!
        emit({"id": rid, "tok": 9, "text": "first", "done": False})
        time.sleep(5.0)
    elif seed == 3:
        # Emit bridge-level id==0 parse error instead of per-request response.
        emit({"id": 0, "error": "malformed generate JSON payload"})

emit({"event": "ready", "model": "mock-mt-pong"})
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
    elif cmd == "shutdown":
        sys.exit(0)
    elif cmd == "generate":
        threading.Thread(target=compute, args=(msg,), daemon=True).start()
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::from_millis(30);
        cfg.startup_timeout = Duration::from_secs(5);
        cfg.watchdog_timeout = Duration::from_millis(160);
        cfg.prefill_watchdog_timeout = Some(Duration::from_millis(200));
        cfg.restart_backoff_base = Duration::from_millis(20);
        cfg.max_restarts = Some(4);

        let bridge = RunnerBridge::spawn(cfg).expect("spawn multi-threaded mock runner");
        for _ in 0..80 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(bridge.is_ready());

        let make_req = |seed: u64| RunnerGenerateRequest {
            cmd: "generate".into(),
            id: 0,
            prompt_ids: vec![1, 2],
            max_tokens: 16,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(seed),
            stop: Vec::new(),
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            reasoning_effort: "high".into(),
            cached_prefix_tokens: 0,
            prefix_block_hashes: Vec::new(),
            vocab_bitmask: None,
            levers: Value::Null,
            ..RunnerGenerateRequest::default()
        };

        // 1) id==0 bridge error fails in-flight request immediately (never hangs!).
        let mut bad_id0 = bridge.submit(make_req(3)).await.unwrap();
        let ev0 = tokio::time::timeout(Duration::from_secs(2), bad_id0.recv())
            .await
            .expect("id==0 error must not hang")
            .unwrap();
        assert!(
            ev0.error
                .as_deref()
                .is_some_and(|e| e.contains("id=0") && e.contains("malformed generate")),
            "ev0={ev0:?}"
        );
        assert_eq!(bridge.snapshot().inflight, 0);

        // 2) Prefill hang with active pong replies -> caught by progress deadline!
        let pongs_before = bridge.snapshot().pongs_received;
        let mut hung_pf = bridge.submit(make_req(1)).await.unwrap();
        let pf_ev = tokio::time::timeout(Duration::from_secs(2), hung_pf.recv())
            .await
            .expect("prefill compute progress timeout must fire despite pongs")
            .unwrap();
        assert!(
            pf_ev
                .error
                .as_deref()
                .is_some_and(|e| e.contains("compute progress stalled") && e.contains("prefill")),
            "pf_ev={pf_ev:?}"
        );
        assert!(
            bridge.snapshot().pongs_received >= pongs_before + 2,
            "ping/pong thread was expected to keep replying during hang (before={pongs_before}, after={})",
            bridge.snapshot().pongs_received
        );
        assert!(bridge.snapshot().watchdog_kills >= 1);

        // Wait for auto-restart to reach ready again.
        for _ in 0..80 {
            if bridge.snapshot().restarts >= 1 && bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(bridge.is_ready());

        // 3) Mid-decode hang after token 1 with active pong replies -> caught by inter-token deadline!
        let kills_before = bridge.snapshot().watchdog_kills;
        let mut hung_dec = bridge.submit(make_req(2)).await.unwrap();
        let first = hung_dec.recv().await.unwrap();
        assert_eq!(first.text.as_deref(), Some("first"));
        let dec_ev = tokio::time::timeout(Duration::from_secs(2), hung_dec.recv())
            .await
            .expect("decode compute progress timeout must fire despite pongs")
            .unwrap();
        assert!(
            dec_ev
                .error
                .as_deref()
                .is_some_and(|e| e.contains("compute progress stalled") && e.contains("decode")),
            "dec_ev={dec_ev:?}"
        );
        assert!(bridge.snapshot().watchdog_kills > kills_before);
        assert_eq!(bridge.snapshot().inflight, 0);
        bridge.shutdown();
    }

    #[tokio::test]
    async fn stalled_consumer_is_dropped_without_blocking_sibling_or_killing_runner() {
        // Adversarial test: Request A stops reading its channel while the runner
        // blasts 64 events into it. The shared stdout reader must drop/cancel ONLY Request A
        // via non-blocking try_send while sibling Request B completes cleanly with zero kills!
        let script = r#"
import json, sys, threading, time
out_mu = threading.Lock()
cancels = []
def emit(obj):
    with out_mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def blast(rid):
    for i in range(64):
        if rid in cancels:
            return
        emit({"id": rid, "tok": 10 + (i % 5), "text": f"chunk{i} ", "done": False})
    emit({"id": rid, "done": True})

emit({"event": "ready", "model": "mock-overflow"})
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
    elif cmd == "cancel":
        cancels.append(msg.get("id"))
    elif cmd == "shutdown":
        sys.exit(0)
    elif cmd == "generate":
        rid = msg["id"]
        if msg.get("seed") == 1:
            threading.Thread(target=blast, args=(rid,), daemon=True).start()
        else:
            time.sleep(0.05)
            emit({"id": rid, "tok": 7, "text": f"sibling-ok:cancels={len(cancels)}", "done": True})
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.event_channel_capacity = 4;
        cfg.heartbeat_interval = Duration::from_millis(50);
        cfg.watchdog_timeout = Duration::from_millis(500);
        cfg.max_restarts = Some(2);

        let bridge = RunnerBridge::spawn(cfg).expect("spawn overflow mock runner");
        for _ in 0..80 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        let make_req = |seed: u64| RunnerGenerateRequest {
            cmd: "generate".into(),
            id: 0,
            prompt_ids: vec![1],
            max_tokens: 128,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(seed),
            stop: Vec::new(),
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            reasoning_effort: "high".into(),
            cached_prefix_tokens: 0,
            prefix_block_hashes: Vec::new(),
            vocab_bitmask: None,
            levers: Value::Null,
            ..RunnerGenerateRequest::default()
        };

        // Hold stalled handle A open without calling recv()!
        let mut stalled_a = bridge.submit(make_req(1)).await.unwrap();
        let mut healthy_b = bridge.submit(make_req(2)).await.unwrap();

        let b_ev = tokio::time::timeout(Duration::from_secs(2), healthy_b.recv())
            .await
            .expect("sibling request must not be blocked by stalled consumer")
            .unwrap();
        assert!(
            b_ev.text.as_deref().is_some_and(|t| t.starts_with("sibling-ok:")),
            "b_ev={b_ev:?}"
        );
        assert!(b_ev.done);

        // Stalled request A sees explicit overflow error when eventually polled.
        let mut saw_overflow_err = false;
        for _ in 0..16 {
            match tokio::time::timeout(Duration::from_millis(500), stalled_a.recv()).await {
                Ok(Some(ev)) if ev.error.as_deref().is_some_and(|e| e.contains("overflow")) => {
                    saw_overflow_err = true;
                    break;
                }
                Ok(None) => break,
                _ => {}
            }
        }
        assert!(saw_overflow_err, "expected overflow error for stalled consumer A");

        let snap = bridge.snapshot();
        assert!(snap.stalled_client_drops >= 1, "snap={snap:?}");
        assert_eq!(snap.watchdog_kills, 0, "runner must NOT be killed for one stalled client!");
        assert_eq!(snap.restarts, 0, "runner must NOT restart for one stalled client!");
        assert_eq!(snap.inflight, 0, "inflight counters must stay exact (no drift/wrap)!");
        bridge.shutdown();
    }

    #[test]
    fn bounded_line_reader_caps_oversized_lines_and_validates_tool_ids() {
        let mut input: &[u8] = b"short\n0123456789ABCDEF\nafter\r\n";
        let mut buf = Vec::new();
        assert_eq!(read_bounded_line(&mut input, &mut buf, 8).unwrap(), BoundedLineStatus::Line);
        assert_eq!(buf, b"short");
        assert_eq!(
            read_bounded_line(&mut input, &mut buf, 8).unwrap(),
            BoundedLineStatus::Overflow
        );
        assert_eq!(buf.len(), 8);
        assert_eq!(read_bounded_line(&mut input, &mut buf, 8).unwrap(), BoundedLineStatus::Line);
        assert_eq!(buf, b"after");
        assert_eq!(read_bounded_line(&mut input, &mut buf, 8).unwrap(), BoundedLineStatus::Eof);

        // P2-2: tool call IDs carry per-process 8-hex tag and validate model-supplied JSON IDs.
        let id1 = next_unique_tool_call_id();
        let id2 = next_unique_tool_call_id();
        assert_ne!(id1, id2);
        assert!(is_valid_tool_call_id(&id1));
        assert!(id1.starts_with("call_banz_") && id1.len() <= 40);
        assert!(!is_valid_tool_call_id(""));
        assert!(!is_valid_tool_call_id("bad id/with spaces"));
        assert!(!is_valid_tool_call_id(&"a".repeat(65)));
        let mut p = StreamingTagParser::new();
        let ds = p.push(r#"<tool_call>{"id":"bad id!","name":"ping","arguments":{}}</tool_call>"#);
        let tools = collect_tools(&ds);
        assert_eq!(tools.len(), 1);
        assert!(is_valid_tool_call_id(&tools[0].1));
        assert!(tools[0].1.starts_with("call_banz_"));

        // P2-3: ToolCallFormat::Disabled keeps <tool_call> as plain text.
        let mut dp = StreamingTagParser::with_tools(vec![], ToolCallFormat::Disabled);
        let mut d_all = dp.push(r#"hi <tool_call>Bash<arg_key>c</arg_key><arg_value>ls</arg_value></tool_call>"#);
        d_all.extend(dp.finish());
        assert!(collect_tools(&d_all).is_empty());
        let txt: String = d_all.iter().filter_map(|d| match d { ParsedStreamDelta::Text(s) => Some(s.as_str()), _ => None }).collect();
        assert!(txt.contains("<tool_call>Bash"));
    }

    #[tokio::test]
    async fn supervisor_exhausted_flips_true_after_max_restarts() {
        let mut cfg = RunnerBridgeConfig::new("python3", vec!["-c".into(), "import sys; sys.exit(1)".into()]);
        cfg.heartbeat_interval = Duration::ZERO;
        cfg.restart_backoff_base = Duration::from_millis(10);
        cfg.restart_backoff_max = Duration::from_millis(20);
        cfg.max_restarts = Some(1);
        let bridge = RunnerBridge::spawn(cfg).expect("spawn failing mock");
        for _ in 0..80 {
            if bridge.is_exhausted() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(bridge.is_exhausted(), "expected supervisor_exhausted=true");
        assert!(!bridge.is_ready());
        bridge.shutdown();
    }

    #[tokio::test]
    async fn watchdog_kills_after_healthy_window_do_not_exhaust_restart_budget() {
        // N-P1: N > max_restarts watchdog kills, each after post-ready uptime > healthy_reset_window,
        // must reset consecutive_restarts=0 and NEVER set supervisor_exhausted=true.
        // Also verifies N-P2-B default event_channel_capacity == 2048.
        let default_cfg = RunnerBridgeConfig::new("python3", vec![]);
        assert_eq!(default_cfg.event_channel_capacity, 2048);

        let script = r#"
import json, sys, time
sys.stdout.write(json.dumps({"event": "ready"}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    cmd = req.get("cmd")
    if cmd == "ping":
        sys.stdout.write(json.dumps({"event": "pong", "seq": req.get("seq", 0)}) + "\n")
        sys.stdout.flush()
    elif cmd == "shutdown":
        break
    elif cmd == "generate":
        rid = req.get("id", 0)
        if req.get("prompt_ids") == [99]:
            sys.stdout.write(json.dumps({"id": rid, "tok": 7, "text": "ok", "done": True}) + "\n")
            sys.stdout.flush()
        else:
            time.sleep(30.0)
"#;
        let mut cfg = RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.max_restarts = Some(2);
        cfg.healthy_reset_window = Duration::from_millis(120);
        cfg.heartbeat_interval = Duration::from_millis(20);
        cfg.watchdog_timeout = Duration::from_millis(70);
        cfg.prefill_watchdog_timeout = Some(Duration::from_millis(70));
        cfg.startup_timeout = Duration::from_secs(5);
        cfg.restart_backoff_base = Duration::from_millis(10);
        cfg.restart_backoff_max = Duration::from_millis(20);

        let make_req = |prompt_ids: Vec<u32>| RunnerGenerateRequest {
            cmd: "generate".into(),
            id: 0,
            prompt_ids,
            max_tokens: 4,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(1),
            stop: Vec::new(),
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            reasoning_effort: "high".into(),
            cached_prefix_tokens: 0,
            prefix_block_hashes: Vec::new(),
            vocab_bitmask: None,
            levers: Value::Null,
            ..RunnerGenerateRequest::default()
        };
        let bridge = RunnerBridge::spawn(cfg).expect("spawn watchdog budget mock");
        for cycle in 0..4u64 {
            for _ in 0..200 {
                if bridge.is_ready() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            assert!(bridge.is_ready(), "cycle {cycle}: runner did not become ready");
            tokio::time::sleep(Duration::from_millis(160)).await;

            let mut stream = bridge.submit(make_req(vec![1])).await.expect("submit hanging req");
            let mut got_err = false;
            while let Some(ev) = stream.recv().await {
                if let Some(err) = ev.error {
                    assert!(err.contains("watchdog timeout"), "unexpected err: {err}");
                    got_err = true;
                    break;
                }
            }
            assert!(got_err, "cycle {cycle}: expected watchdog error");

            for _ in 0..200 {
                if bridge.snapshot().restarts > cycle {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            assert!(
                !bridge.is_exhausted(),
                "cycle {cycle}: watchdog kill after healthy window exhausted restart budget!"
            );
        }

        let snap = bridge.snapshot();
        assert!(!bridge.is_exhausted());
        assert!(snap.watchdog_kills >= 4, "expected >=4 watchdog kills, got {}", snap.watchdog_kills);
        assert!(snap.restarts >= 4, "expected >=4 restarts, got {}", snap.restarts);

        // Verify the 5th generation succeeds cleanly after 4 > max_restarts(2) watchdog kills.
        for _ in 0..200 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(bridge.is_ready(), "post-kill child did not become ready");
        let mut ok_stream = bridge.submit(make_req(vec![99])).await.expect("submit healthy req");
        let ev = ok_stream.recv().await.expect("expected ok token");
        assert_eq!(ev.text.as_deref(), Some("ok"));
        assert!(ev.done);
        bridge.shutdown();
    }

    #[tokio::test]
    async fn terminal_done_overflow_does_not_double_count_completed_and_dropped() {
        // P6-26: when a terminal `done=true` frame arrives on a full bounded queue, the reserved
        // `oneshot` terminal slot delivers ALL buffered tokens in exact order PLUS the final `done`
        // frame without turning a finished request into an error or double-counting drops!
        // Conversely, a genuine mid-stream non-terminal overflow cancels and drops cleanly.
        let script = r#"
import json, sys
sys.stdout.write(json.dumps({"event": "ready"}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "generate":
        rid = req.get("id", 0)
        seed = req.get("seed", 1)
        if seed == 1:
            for i in range(4):
                sys.stdout.write(json.dumps({"id": rid, "tok": i + 1, "text": f"t{i+1}", "done": False}) + "\n")
            sys.stdout.write(json.dumps({"id": rid, "tok": 5, "text": "end", "done": True}) + "\n")
            sys.stdout.flush()
        elif seed == 2:
            for i in range(6):
                sys.stdout.write(json.dumps({"id": rid, "tok": i + 1, "text": "x", "done": False}) + "\n")
            sys.stdout.flush()
    elif req.get("cmd") == "shutdown":
        break
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.event_channel_capacity = 4;
        cfg.heartbeat_interval = Duration::ZERO;
        let bridge = RunnerBridge::spawn(cfg).expect("spawn terminal slot mock");
        for _ in 0..100 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let req1 = RunnerGenerateRequest {
            prompt_ids: vec![1],
            max_tokens: 8,
            seed: Some(1),
            ..RunnerGenerateRequest::default()
        };
        let mut stream1 = bridge.submit(req1).await.expect("submit req1");
        for _ in 0..100 {
            if bridge.snapshot().terminal_slot_deliveries == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let snap1 = bridge.snapshot();
        assert_eq!(snap1.terminal_slot_deliveries, 1);
        assert_eq!(snap1.requests_completed, 1);
        assert_eq!(snap1.requests_failed, 0);
        assert_eq!(snap1.stalled_client_drops, 0);
        assert_eq!(snap1.inflight, 0);

        let mut got = Vec::new();
        while let Some(ev) = stream1.recv().await {
            assert!(ev.error.is_none(), "finished request must not error: {:?}", ev.error);
            got.push((ev.tok.unwrap(), ev.text.clone().unwrap_or_default(), ev.done));
        }
        assert_eq!(
            got,
            vec![
                (1, "t1".into(), false),
                (2, "t2".into(), false),
                (3, "t3".into(), false),
                (4, "t4".into(), false),
                (5, "end".into(), true),
            ]
        );

        let req2 = RunnerGenerateRequest {
            prompt_ids: vec![1],
            max_tokens: 16,
            seed: Some(2),
            ..RunnerGenerateRequest::default()
        };
        let mut stream2 = bridge.submit(req2).await.expect("submit req2");
        for _ in 0..100 {
            if bridge.snapshot().stalled_client_drops >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let snap2 = bridge.snapshot();
        assert_eq!(snap2.stalled_client_drops, 1);
        assert_eq!(snap2.requests_completed, 1, "mid-stream overflow must not count completed");
        assert_eq!(snap2.inflight, 0);
        let err_ev = stream2.recv().await.expect("expected overflow error event");
        assert!(err_ev.error.is_some());
        bridge.shutdown();
    }

    #[tokio::test]
    async fn p6_26_reserved_terminal_done_slot_handles_full_2048_default_queue() {
        let script = r#"
import json, sys
sys.stdout.write(json.dumps({"event": "ready"}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "generate":
        rid = req.get("id", 0)
        chunks = [json.dumps({"id": rid, "tok": i + 1, "text": "a", "done": False}) for i in range(2048)]
        chunks.append(json.dumps({"id": rid, "tok": 2049, "text": "Z", "done": True, "finish_reason": "stop"}))
        sys.stdout.write("\n".join(chunks) + "\n")
        sys.stdout.flush()
    elif req.get("cmd") == "shutdown":
        break
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        assert_eq!(cfg.event_channel_capacity, 2048);
        cfg.heartbeat_interval = Duration::ZERO;
        let bridge = RunnerBridge::spawn(cfg).expect("spawn 2048-slot mock");
        for _ in 0..100 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let mut stream = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1, 2],
                max_tokens: 2049,
                ..RunnerGenerateRequest::default()
            })
            .await
            .expect("submit 2049-tok req");
        for _ in 0..300 {
            if bridge.snapshot().terminal_slot_deliveries == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let snap = bridge.snapshot();
        assert_eq!(snap.terminal_slot_deliveries, 1);
        assert_eq!(snap.requests_completed, 1);
        assert_eq!(snap.requests_failed, 0);
        assert_eq!(snap.stalled_client_drops, 0);
        assert_eq!(snap.inflight, 0);

        let mut count = 0i64;
        let mut last_done = false;
        let mut last_text = String::new();
        while let Some(ev) = stream.recv().await {
            assert!(ev.error.is_none());
            count += 1;
            assert_eq!(ev.tok, Some(count));
            last_done = ev.done;
            last_text = ev.text.unwrap_or_default();
        }
        assert_eq!(count, 2049);
        assert!(last_done);
        assert_eq!(last_text, "Z");
        bridge.shutdown();
    }

    #[tokio::test]
    async fn protocol_v2_multiplexing_slot_cap_single_cancel_evict_and_legacy_v1_fallback() {
        assert!(!RunnerProtocolCaps::from_ready_json(&json!({"event": "ready"})).continuous_batching);
        assert!(!RunnerProtocolCaps::from_ready_json(&json!({"event": "ready", "protocol_version": 1, "max_slots": 8, "continuous_batching": true})).continuous_batching);
        assert!(!RunnerProtocolCaps::from_ready_json(&json!({"event": "ready", "protocol_version": 2, "max_slots": 1, "continuous_batching": true})).continuous_batching);
        assert!(!RunnerProtocolCaps::from_ready_json(&json!({"event": "ready", "protocol_version": 2, "max_slots": 8, "continuous_batching": false})).continuous_batching);
        let parsed_v2_bare = RunnerProtocolCaps::from_ready_json(
            &json!({"event": "ready", "protocol_version": 2, "max_slots": 8, "continuous_batching": true}),
        );
        assert!(parsed_v2_bare.continuous_batching);
        assert_eq!(parsed_v2_bare.protocol_version, 2);
        assert_eq!(parsed_v2_bare.max_slots, 8);
        // P2-7 / P2-2: missing optional capabilities MUST default to false (fail closed).
        assert!(!parsed_v2_bare.chunked_prefill);
        assert!(!parsed_v2_bare.prefix_checkpoints);
        assert!(!parsed_v2_bare.queued_progress);
        let parsed_v2 = RunnerProtocolCaps::from_ready_json(
            &json!({"event": "ready", "protocol_version": 2, "max_slots": 8, "continuous_batching": true, "chunked_prefill": true, "prefix_checkpoints": true, "queued_progress": true}),
        );
        assert!(parsed_v2.chunked_prefill);
        assert!(parsed_v2.prefix_checkpoints);
        assert!(parsed_v2.queued_progress);

        let v2_script = r#"
import json, sys, threading, time
mu = threading.Lock()
active = 0
peak_active = 0
cancelled = set()
evicted = []
idle_offloaded = []
def emit(obj):
    with mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def run_slot(msg):
    global active, peak_active
    rid = msg["req_id"]
    assert msg["cmd"] == "enqueue", f"expected enqueue, got {msg['cmd']}"
    with mu:
        active += 1
        if active > peak_active:
            peak_active = active
    try:
        seed = msg.get("seed", 0)
        if seed == 999:
            emit({"event": "token", "req_id": rid, "token_id": 10, "text": "hold"})
            for _ in range(200):
                with mu:
                    if rid in cancelled:
                        return
                time.sleep(0.01)
            return
        if seed == 777:
            emit({"event": "error", "req_id": rid, "error": "single-slot-oom"})
            return
        emit({"event": "progress", "req_id": rid, "prefilled": 1})
        time.sleep(0.06)
        with mu:
            cur_peak = peak_active
        ck = msg.get("checkpoint_id")
        pb = msg.get("prefill_budget_tokens")
        emit({"event": "token", "req_id": rid, "tok": int(seed), "text": f"s={seed}:peak={cur_peak}:ck={ck}:pb={pb}"})
        emit({
            "event": "done",
            "req_id": rid,
            "finish_reason": "stop",
            "checkpoint_id": 500 + int(seed),
            "slot_id": int(seed) % 3,
            "cached_tokens": 2 if ck else 0,
            "prefix_prefill_skipped": bool(ck),
        })
    finally:
        with mu:
            active -= 1

emit({"event": "ready", "protocol_version": 2, "max_slots": 3, "continuous_batching": True, "chunked_prefill": True, "prefix_checkpoints": True})
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "enqueue":
        threading.Thread(target=run_slot, args=(msg,), daemon=True).start()
    elif cmd == "cancel":
        cid = msg.get("req_id") or msg.get("id")
        with mu:
            cancelled.add(cid)
        emit({"event": "cancelled", "req_id": cid})
    elif cmd == "evict_slot":
        evicted.append(msg["checkpoint_id"])
        emit({"event": "slot_evicted", "checkpoint_id": msg["checkpoint_id"]})
    elif cmd == "evict_idle_slot":
        idle_offloaded.append((msg["checkpoint_id"], msg.get("slot_affinity"), msg.get("offload_to_ddr")))
        emit({"event": "slot_offloaded", "checkpoint_id": msg["checkpoint_id"]})
    elif cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
    elif cmd == "shutdown":
        break
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), v2_script.into()]);
        cfg.max_inflight = 12;
        cfg.heartbeat_interval = Duration::ZERO;
        let bridge = RunnerBridge::spawn(cfg).expect("spawn v2 runner");
        for _ in 0..100 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let caps = bridge.protocol_caps();
        assert!(caps.continuous_batching);
        assert_eq!(caps.protocol_version, 2);
        assert_eq!(caps.max_slots, 3);

        let mut tasks = Vec::new();
        for s in 1..=6u64 {
            let b = bridge.clone();
            tasks.push(tokio::spawn(async move {
                let mut st = b
                    .submit(RunnerGenerateRequest {
                        prompt_ids: vec![1, 2, 3, 4],
                        max_tokens: 8,
                        seed: Some(s),
                        checkpoint_id: (s == 2).then_some(42),
                        slot_affinity: (s == 2).then_some(1),
                        prefill_budget_tokens: (s == 3).then_some(1024),
                        ..RunnerGenerateRequest::default()
                    })
                    .await
                    .expect("submit v2");
                let mut text = String::new();
                let mut done_ck = None;
                let mut skipped = None;
                while let Some(ev) = st.recv().await {
                    assert!(ev.error.is_none());
                    if let Some(t) = ev.text {
                        text.push_str(&t);
                    }
                    if ev.done {
                        done_ck = ev.stats.as_ref().and_then(|x| x.checkpoint_id);
                        skipped = ev.stats.as_ref().and_then(|x| x.prefix_prefill_skipped);
                    }
                }
                (s, text, done_ck, skipped)
            }));
        }
        let mut observed_max_peak = 0usize;
        for t in tasks {
            let (s, text, done_ck, skipped) = t.await.unwrap();
            assert_eq!(done_ck, Some(500 + s));
            assert_eq!(skipped, Some(s == 2));
            if s == 2 {
                assert!(text.contains("ck=42"), "text={text}");
            }
            if s == 3 {
                assert!(text.contains("pb=1024"), "text={text}");
            }
            let peak_part = text.split("peak=").nth(1).unwrap().split(':').next().unwrap();
            let p: usize = peak_part.parse().unwrap();
            assert!(p <= 3, "runner active slots exceeded max_slots=3: {p}");
            observed_max_peak = observed_max_peak.max(p);
        }
        assert!(observed_max_peak >= 2, "expected true concurrency >=2, got {observed_max_peak}");

        let mut hold = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                seed: Some(999),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let h_tok = hold.recv().await.unwrap();
        assert_eq!(h_tok.text.as_deref(), Some("hold"));
        let mut bad_slot = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                seed: Some(777),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let mut good_slot = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                seed: Some(11),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        hold.cancel();
        let bad_ev = bad_slot.recv().await.unwrap();
        assert_eq!(bad_ev.error.as_deref(), Some("single-slot-oom"));
        let mut good_done = false;
        while let Some(ev) = good_slot.recv().await {
            assert!(ev.error.is_none());
            if ev.done {
                good_done = true;
            }
        }
        assert!(good_done, "healthy sibling must complete after single-slot cancel & error");

        assert!(bridge.evict_slot(42).unwrap());
        assert!(bridge.evict_idle_slot(77, Some(2), true).unwrap());
        let snap = bridge.snapshot();
        assert_eq!(snap.inflight, 0);
        assert_eq!(snap.restarts, 0);
        assert_eq!(snap.watchdog_kills, 0);
        assert_eq!(snap.slot_evictions_sent, 1);
        assert_eq!(snap.idle_offloads_sent, 1);
        assert_eq!(snap.protocol_version, 2);
        assert_eq!(snap.runner_max_slots, 3);
        assert!(snap.continuous_batching);
        bridge.shutdown();

        let v1_script = r#"
import json, sys
print(json.dumps({"event": "ready"}), flush=True)
for raw in sys.stdin:
    msg = json.loads(raw)
    if msg.get("cmd") == "shutdown":
        break
    assert msg["cmd"] == "generate", msg
    assert "req_id" not in msg and "checkpoint_id" not in msg and "prefill_budget_tokens" not in msg, msg
    print(json.dumps({"id": msg["id"], "tok": 1, "text": "v1-ok", "done": True}), flush=True)
"#;
        let mut v1_cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), v1_script.into()]);
        v1_cfg.heartbeat_interval = Duration::ZERO;
        let v1_bridge = RunnerBridge::spawn(v1_cfg).unwrap();
        for _ in 0..100 {
            if v1_bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!v1_bridge.protocol_caps().continuous_batching);
        assert_eq!(v1_bridge.protocol_caps().max_slots, 1);
        assert!(!v1_bridge.evict_slot(42).unwrap());
        assert!(!v1_bridge.evict_idle_slot(42, None, true).unwrap());
        let mut v1_st = v1_bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                checkpoint_id: Some(99),
                prefill_budget_tokens: Some(512),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let ev = v1_st.recv().await.unwrap();
        assert_eq!(ev.text.as_deref(), Some("v1-ok"));
        v1_bridge.shutdown();
    }

    #[tokio::test]
    async fn protocol_v2_independent_per_request_timeouts_preserve_healthy_siblings() {
        let script = r#"
import json, sys, threading, time
mu = threading.Lock()
cancels = []
def emit(obj):
    with mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def worker(msg):
    rid = msg["req_id"]
    seed = msg["seed"]
    if seed == 1:
        time.sleep(5.0)
    elif seed == 2:
        emit({"event": "token", "req_id": rid, "tok": 1, "text": "b0"})
        time.sleep(5.0)
    elif seed == 3:
        for i in range(14):
            time.sleep(0.03)
            emit({"event": "token", "req_id": rid, "tok": 100 + i, "text": "c"})
        with mu:
            nc = len(cancels)
        emit({"event": "done", "req_id": rid, "text": f":cancels={nc}", "finish_reason": "stop"})

emit({"event": "ready", "protocol_version": 2, "max_slots": 4, "continuous_batching": True, "queued_progress": True})
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
    elif cmd == "cancel":
        cid = msg.get("req_id") or msg.get("id")
        with mu:
            cancels.append(cid)
        emit({"event": "cancelled", "req_id": cid})
    elif cmd == "enqueue":
        threading.Thread(target=worker, args=(msg,), daemon=True).start()
    elif cmd == "shutdown":
        break
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::from_millis(25);
        cfg.watchdog_timeout = Duration::from_millis(120);
        cfg.prefill_watchdog_timeout = Some(Duration::from_millis(150));
        cfg.max_restarts = Some(2);
        let bridge = RunnerBridge::spawn(cfg).unwrap();
        for _ in 0..100 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(bridge.protocol_caps().continuous_batching);

        let mut slot_a = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                seed: Some(1),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let mut slot_b = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                seed: Some(2),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let mut slot_c = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                seed: Some(3),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();

        let (a_res, b_res, c_res) = tokio::join!(
            async {
                let mut err = None;
                while let Some(ev) = slot_a.recv().await {
                    if ev.error.is_some() {
                        err = ev.error;
                        break;
                    }
                }
                err
            },
            async {
                let mut err = None;
                while let Some(ev) = slot_b.recv().await {
                    if ev.error.is_some() {
                        err = ev.error;
                        break;
                    }
                }
                err
            },
            async {
                let mut out = String::new();
                let mut done = false;
                while let Some(ev) = slot_c.recv().await {
                    assert!(ev.error.is_none(), "healthy sibling C errored: {:?}", ev.error);
                    if let Some(t) = ev.text {
                        out.push_str(&t);
                    }
                    if ev.done {
                        done = true;
                    }
                }
                (out, done)
            }
        );

        assert!(
            a_res.as_deref().is_some_and(|e| e.contains("phase=prefill")),
            "expected slot A prefill timeout, got {a_res:?}"
        );
        assert!(
            b_res.as_deref().is_some_and(|e| e.contains("phase=decode")),
            "expected slot B decode timeout, got {b_res:?}"
        );
        assert!(c_res.1, "slot C must finish done=true");
        assert!(c_res.0.starts_with("cccccccccccccc"), "slot C text={}", c_res.0);
        let snap = bridge.snapshot();
        assert_eq!(snap.watchdog_kills, 0, "runner must NOT be killed on partial slot stalls!");
        assert_eq!(snap.restarts, 0, "runner must NOT restart on partial slot stalls!");
        assert_eq!(snap.slot_timeouts, 2);
        assert_eq!(snap.requests_completed, 1);
        assert_eq!(snap.inflight, 0);
        assert!(snap.pongs_received >= 1);
        bridge.shutdown();
    }

    #[test]
    fn compute_prefill_budget_tokens_scales_with_active_decode_slots() {
        // Wave-7 auto mode (None / Some(0)): solo resolves to 2048 (no wire cap), concurrent resolves to 1024.
        assert_eq!(resolve_prefill_budget_tokens(0, None), 2048);
        assert_eq!(resolve_prefill_budget_tokens(0, Some(0)), 2048);
        assert_eq!(resolve_prefill_budget_tokens(1, None), 1024);
        assert_eq!(resolve_prefill_budget_tokens(2, Some(0)), 1024);
        assert_eq!(resolve_prefill_budget_tokens(12, Some(0)), 1024);
        // Explicit CLI override honored directly across all concurrency levels.
        assert_eq!(resolve_prefill_budget_tokens(0, Some(512)), 512);
        assert_eq!(resolve_prefill_budget_tokens(2, Some(512)), 512);
        assert_eq!(resolve_prefill_budget_tokens(2, Some(2048)), 2048);
        assert_eq!(resolve_prefill_budget_tokens(8, Some(1536)), 1536);

        // Wire enqueue hint: omitted when solo (active_decode == 0) or prompt fits in budget.
        assert_eq!(compute_prefill_budget_tokens(0, 2, None), None);
        assert_eq!(compute_prefill_budget_tokens(8192, 0, None), None);
        assert_eq!(compute_prefill_budget_tokens(8192, 0, Some(0)), None);
        assert_eq!(compute_prefill_budget_tokens(8192, 0, Some(2048)), None);
        assert_eq!(compute_prefill_budget_tokens(1024, 2, Some(0)), None);
        assert_eq!(compute_prefill_budget_tokens(1024, 2, Some(2048)), None);
        // Auto mode with active_decode >= 1 caps long prompts at 1024 (NOT 2048!).
        assert_eq!(compute_prefill_budget_tokens(23_148, 1, None), Some(1024));
        assert_eq!(compute_prefill_budget_tokens(23_148, 2, Some(0)), Some(1024));
        assert_eq!(compute_prefill_budget_tokens(8192, 4, None), Some(1024));
        assert_eq!(compute_prefill_budget_tokens(4096, 8, Some(0)), Some(1024));
        // Explicit CLI override emitted verbatim when active_decode >= 1 and prompt > override.
        assert_eq!(compute_prefill_budget_tokens(4096, 2, Some(2048)), Some(2048));
        assert_eq!(compute_prefill_budget_tokens(4096, 2, Some(512)), Some(512));
        assert_eq!(compute_prefill_budget_tokens(4096, 12, Some(300)), Some(300));
        assert_eq!(compute_prefill_budget_tokens(4096, 12, Some(128)), Some(128));
    }

    #[tokio::test]
    async fn p1_4_v2_nonfatal_idless_error_preserves_siblings_and_fatal_fails_all() {
        let script = r#"
import json, sys, threading, time
mu = threading.Lock()
def emit(obj):
    with mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def run_req(msg):
    rid = msg["req_id"]
    seed = msg.get("seed", 0)
    if seed == 1:
        emit({"event": "token", "req_id": rid, "tok": 1, "text": "a"})
        time.sleep(0.08)
        emit({"event": "done", "req_id": rid, "text": "b", "finish_reason": "stop"})
    elif seed == 2:
        # Hold open until fatal id-less error arrives.
        emit({"event": "token", "req_id": rid, "tok": 2, "text": "w"})
        time.sleep(2.0)

emit({"event": "ready", "protocol_version": 2, "max_slots": 4, "continuous_batching": True, "prefix_checkpoints": True})
for raw in sys.stdin:
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "enqueue":
        threading.Thread(target=run_req, args=(msg,), daemon=True).start()
    elif cmd == "evict_slot":
        ck = msg["checkpoint_id"]
        if ck == 17:
            emit({"event": "error", "error": "unknown checkpoint_id 17"})
        elif ck == 999:
            emit({"event": "error", "error": "fatal hbm uncorrectable fault", "fatal": True})
    elif cmd == "cancel":
        emit({"event": "cancelled", "req_id": msg.get("req_id") or msg.get("id")})
    elif cmd == "shutdown":
        break
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::ZERO;
        let bridge = RunnerBridge::spawn(cfg).unwrap();

        // Non-fatal id-less error (e.g. evict_slot unknown checkpoint) MUST NOT fail active slot!
        let mut s1 = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                seed: Some(1),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let first = s1.recv().await.unwrap();
        assert_eq!(first.text.as_deref(), Some("a"));
        assert!(bridge.evict_slot(17).unwrap());
        let second = s1.recv().await.unwrap();
        assert!(second.error.is_none(), "non-fatal id=0 error killed sibling: {:?}", second.error);
        assert!(second.done);
        assert_eq!(second.text.as_deref(), Some("b"));
        assert_eq!(bridge.snapshot().runner_command_errors, 1);
        assert_eq!(bridge.snapshot().requests_failed, 0);

        // Fatal id-less error (`fatal: true`) MUST fail all active v2 slots cleanly!
        let mut s2 = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                seed: Some(2),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let _ = s2.recv().await.unwrap();
        assert!(bridge.evict_slot(999).unwrap());
        let err_ev = s2.recv().await.unwrap();
        assert!(
            err_ev.error.as_deref().is_some_and(|e| e.contains("fatal hbm")),
            "expected fatal bridge fault, got {err_ev:?}"
        );
        bridge.shutdown();
    }

    #[tokio::test]
    async fn p1_2_p2_1_p2_4_generation_fence_zombie_slots_duplicate_id_and_ready_gate() {
        // Delays `ready` by 60ms so submit() exercises P2-4 ready wait (must send `enqueue`, never `generate`!).
        // Also tests NIT 1 duplicate req_id reject, P1-2 fence_generation stripping after respawn,
        // and P2-1 zombie slot reservation + watchdog full kill on unconfirmed zombie cancel.
        let script = r#"
import json, sys, threading, time
mu = threading.Lock()
def emit(obj):
    with mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

time.sleep(0.06)
emit({"event": "ready", "protocol_version": 2, "max_slots": 2, "continuous_batching": True, "prefix_checkpoints": True})
for raw in sys.stdin:
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
    elif cmd == "shutdown":
        break
    elif cmd == "cancel":
        cid = msg.get("req_id") or msg.get("id")
        if cid == 501:
            # Delay cancel confirmation by 80ms so host observes zombie_slots == 1.
            def delayed(x):
                time.sleep(0.08)
                emit({"event": "cancelled", "req_id": x})
            threading.Thread(target=delayed, args=(cid,), daemon=True).start()
        # cid == 502 intentionally NEVER confirms cancellation (tests zombie watchdog kill!).
    elif cmd == "enqueue":
        rid = msg["req_id"]
        seed = msg.get("seed", 0)
        if seed == 1:
            emit({"event": "done", "req_id": rid, "text": f"cmd={cmd}:ck={msg.get('checkpoint_id')}:cp={msg.get('cached_prefix_tokens',0)}", "finish_reason": "stop"})
        elif seed == 2:
            emit({"event": "token", "req_id": rid, "tok": 1, "text": "hold"})
        elif seed == 3:
            sys.exit(7)
    else:
        emit({"event": "error", "error": f"unexpected legacy cmd {cmd}", "fatal": True})
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::from_millis(25);
        cfg.watchdog_timeout = Duration::from_millis(160);
        cfg.restart_backoff_base = Duration::from_millis(15);
        cfg.max_restarts = Some(4);
        let bridge = RunnerBridge::spawn(cfg).unwrap();
        assert!(!bridge.is_ready(), "should not be ready yet during 60ms boot delay");

        // P2-4: submit() while !ready waits for ready and emits `enqueue` (NOT legacy `generate`)!
        let mut s_boot = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1, 2],
                seed: Some(1),
                fence_generation: Some(0),
                checkpoint_id: Some(77),
                checkpoint_tokens: Some(1),
                cached_prefix_tokens: 1,
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let ev_boot = s_boot.recv().await.unwrap();
        assert_eq!(ev_boot.text.as_deref(), Some("cmd=enqueue:ck=77:cp=1"));

        // NIT 1: duplicate nonzero req_id rejected while active!
        let mut s_hold = bridge
            .submit(RunnerGenerateRequest {
                id: 501,
                prompt_ids: vec![1],
                seed: Some(2),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let _ = s_hold.recv().await.unwrap();
        let dup = bridge
            .submit(RunnerGenerateRequest {
                id: 501,
                prompt_ids: vec![1],
                seed: Some(1),
                ..RunnerGenerateRequest::default()
            })
            .await;
        assert!(dup.is_err() && dup.err().unwrap().contains("duplicate"));

        // P2-1: cancel id=501 -> held as zombie until runner sends `cancelled` 80ms later!
        s_hold.cancel();
        assert_eq!(bridge.snapshot().zombie_slots, 1);
        for _ in 0..40 {
            if bridge.snapshot().zombie_slots == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(bridge.snapshot().zombie_slots, 0);

        // P1-2: crash & respawn increments generation (0 -> 1); stale fence_generation=0 is stripped!
        let old_gen = bridge.generation();
        assert_eq!(old_gen, 0);
        let mut s_crash = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1],
                seed: Some(3),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let _ = s_crash.recv().await;
        for _ in 0..100 {
            if bridge.generation() > old_gen && bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert_eq!(bridge.generation(), 1);
        assert!(!bridge.evict_slot_for_gen(77, old_gen).unwrap());
        let mut s_fenced = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1, 2],
                seed: Some(1),
                fence_generation: Some(old_gen),
                checkpoint_id: Some(77),
                checkpoint_tokens: Some(1),
                slot_affinity: Some(0),
                cached_prefix_tokens: 1,
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let ev_fenced = s_fenced.recv().await.unwrap();
        assert_eq!(
            ev_fenced.text.as_deref(),
            Some("cmd=enqueue:ck=None:cp=0"),
            "stale checkpoint_id leaked across runner restart!"
        );

        // P2-1: unconfirmed zombie cancel (id=502) triggers watchdog full kill & restart!
        let kills_before = bridge.snapshot().watchdog_kills;
        let mut s_z = bridge
            .submit(RunnerGenerateRequest {
                id: 502,
                prompt_ids: vec![1],
                seed: Some(2),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let _ = s_z.recv().await.unwrap();
        s_z.cancel();
        assert_eq!(bridge.snapshot().zombie_slots, 1);
        for _ in 0..80 {
            if bridge.snapshot().watchdog_kills > kills_before {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(
            bridge.snapshot().watchdog_kills > kills_before,
            "unconfirmed zombie slot should trigger full watchdog kill"
        );
        bridge.shutdown();
    }

    #[tokio::test]
    async fn p1_n1_late_done_and_cancelled_checkpoint_ids_auto_evict_nonblocking() {
        // Simulates normal EOS / stop-sequence / max_out / client cancel where host calls
        // `stream.cancel()` BEFORE the runner emits `done` (or `cancelled`) carrying `checkpoint_id`.
        // Bridge MUST auto-emit `evict_slot` without blocking stdout reader and count `late_checkpoint_evictions`.
        let script = r#"
import json, sys, threading, time
mu = threading.Lock()
evicted = []
def emit(obj):
    with mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

emit({"event": "ready", "protocol_version": 2, "max_slots": 4, "continuous_batching": True, "prefix_checkpoints": True})
for raw in sys.stdin:
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "shutdown":
        break
    elif cmd == "enqueue":
        rid = msg["req_id"]
        seed = msg.get("seed", 0)
        if seed == 1:
            emit({"event": "token", "req_id": rid, "tok": 2, "text": "eos"})
        elif seed == 2:
            emit({"event": "token", "req_id": rid, "tok": 3, "text": "stop"})
        elif seed == 3:
            with mu:
                ev_copy = sorted(evicted)
            emit({"event": "done", "req_id": rid, "text": json.dumps(ev_copy), "finish_reason": "stop"})
    elif cmd == "cancel":
        cid = msg.get("req_id") or msg.get("id")
        if cid == 1:
            # Late `done` carrying checkpoint_id=701 arrives after cancel!
            emit({"event": "done", "req_id": cid, "finish_reason": "stop", "checkpoint_id": 701})
        elif cid == 2:
            # `cancelled` frame carrying checkpoint_id=702 arrives after cancel!
            emit({"event": "cancelled", "req_id": cid, "checkpoint_id": 702})
    elif cmd == "evict_slot":
        with mu:
            evicted.append(msg["checkpoint_id"])
        emit({"event": "slot_evicted", "checkpoint_id": msg["checkpoint_id"]})
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::ZERO;
        let bridge = RunnerBridge::spawn(cfg).unwrap();

        let mut s1 = bridge
            .submit(RunnerGenerateRequest {
                id: 1,
                prompt_ids: vec![10, 20],
                seed: Some(1),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        assert_eq!(s1.admitted_generation(), 0);
        let _ = s1.recv().await.unwrap();
        s1.cancel(); // EOS / stop / max_out style cancel before `done`!

        let mut s2 = bridge
            .submit(RunnerGenerateRequest {
                id: 2,
                prompt_ids: vec![30, 40],
                seed: Some(2),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let _ = s2.recv().await.unwrap();
        s2.cancel();

        for _ in 0..100 {
            let snap = bridge.snapshot();
            if snap.late_checkpoint_evictions >= 2 && snap.zombie_slots == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let snap = bridge.snapshot();
        assert_eq!(snap.late_checkpoint_evictions, 2);
        assert_eq!(snap.slot_evictions_sent, 2);
        assert_eq!(snap.zombie_slots, 0);

        let mut s3 = bridge
            .submit(RunnerGenerateRequest {
                id: 3,
                prompt_ids: vec![1],
                seed: Some(3),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let ev3 = s3.recv().await.unwrap();
        assert_eq!(ev3.text.as_deref(), Some("[701, 702]"));
        bridge.shutdown();
    }

    #[tokio::test]
    async fn p2_38c_1_cancel_after_buffered_done_in_terminal_rx_and_rx_auto_evicts_checkpoint() {
        // Verifies Bug #8 static-runner bitmask downgrade:
        // 1) `req 1` fills `rx` (cap=4) so terminal `done` (checkpoint_id=801) lands in `terminal_rx`.
        //    Calling `s1.cancel()` before reading `done` MUST drain `terminal_rx` and evict `801`.
        // 2) `req 2` buffers `done` (checkpoint_id=802) directly inside `rx`.
        //    Calling `s2.cancel()` before reading `done` MUST drain `rx` and evict `802`.
        // 3) `req 3` submits a pruned single-step `vocab_bitmask` (`enforced_via_vocab_scan=true`)
        //    to a runner without `per_step_vocab_bitmask: true` and verifies `submit()` downgrades
        //    it to `all_allowed` (`enforced_via_vocab_scan=false`, all vocab bits set).
        let script = r#"
import json, sys, threading
mu = threading.Lock()
evicted = []
seen_bm = []
def emit(obj):
    with mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

emit({"event": "ready", "protocol_version": 2, "max_slots": 4, "continuous_batching": True, "prefix_checkpoints": True})
for raw in sys.stdin:
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "shutdown":
        break
    elif cmd == "enqueue":
        rid = msg["req_id"]
        seed = msg.get("seed", 0)
        if seed == 1:
            for ti in range(4):
                emit({"event": "token", "req_id": rid, "tok": ti + 1, "text": f"t{ti}"})
            emit({"event": "done", "req_id": rid, "finish_reason": "stop", "checkpoint_id": 801})
        elif seed == 2:
            emit({"event": "done", "req_id": rid, "finish_reason": "stop", "checkpoint_id": 802})
        elif seed == 3:
            bm = msg.get("vocab_bitmask")
            with mu:
                ev_copy = sorted(evicted)
                seen_bm.append(bm)
            emit({"event": "done", "req_id": rid, "text": json.dumps({"evicted": ev_copy, "enforced": bm["enforced_via_vocab_scan"], "allowed": bm["allowed_token_count"], "defer": bm["defer_until_think_close"]}), "finish_reason": "stop"})
    elif cmd == "evict_slot":
        with mu:
            evicted.append(msg["checkpoint_id"])
        emit({"event": "slot_evicted", "checkpoint_id": msg["checkpoint_id"]})
"#;
        let mut cfg =
            RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::ZERO;
        cfg.event_channel_capacity = 4;
        let bridge = RunnerBridge::spawn(cfg).unwrap();

        let mut s1 = bridge
            .submit(RunnerGenerateRequest {
                id: 1,
                prompt_ids: vec![1, 2],
                seed: Some(1),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let mut s2 = bridge
            .submit(RunnerGenerateRequest {
                id: 2,
                prompt_ids: vec![3, 4],
                seed: Some(2),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();

        // Wait until stdout reader removes BOTH entries from `inflight_map` and delivers `done`
        // (req 1 into reserved `terminal_rx`, req 2 directly into `rx`).
        for _ in 0..100 {
            let snap = bridge.snapshot();
            if snap.requests_completed >= 2 && snap.terminal_slot_deliveries >= 1 && snap.inflight == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let pre = bridge.snapshot();
        assert_eq!(pre.requests_completed, 2);
        assert_eq!(pre.terminal_slot_deliveries, 1);
        assert_eq!(pre.late_checkpoint_evictions, 0);

        // Client disconnects right BEFORE calling `recv()` -> `cancel()` finds no map entry!
        s1.cancel();
        s2.cancel();

        for _ in 0..100 {
            let snap = bridge.snapshot();
            if snap.late_checkpoint_evictions >= 2 && snap.slot_evictions_sent >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let post = bridge.snapshot();
        assert_eq!(post.late_checkpoint_evictions, 2);
        assert_eq!(post.slot_evictions_sent, 2);
        assert_eq!(post.zombie_slots, 0);

        // Bug #8 defense-in-depth: pruned single-step mask is downgraded on static runners.
        let mut pruned = VocabBitmaskMetadata::all_allowed(
            8,
            crate::vocab_bitmask::StructuredOutputConstraint::StrictToolCall {
                tool_names: vec!["get_weather".into()],
                required: true,
                forced_name: Some("get_weather".into()),
                strict_schemas: vec![],
            },
        )
        .with_defer_until_think_close(true);
        pruned.words = vec![0b0000_0001];
        pruned.allowed_token_count = 1;
        pruned.enforced_via_vocab_scan = true;

        let mut s3 = bridge
            .submit(RunnerGenerateRequest {
                id: 3,
                prompt_ids: vec![5],
                seed: Some(3),
                vocab_bitmask: Some(pruned),
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let ev3 = s3.recv().await.unwrap();
        let parsed: Value = serde_json::from_str(ev3.text.as_deref().unwrap()).unwrap();
        assert_eq!(parsed["evicted"], json!([801, 802]));
        assert_eq!(parsed["enforced"], json!(false));
        assert_eq!(parsed["allowed"], json!(8));
        assert_eq!(parsed["defer"], json!(true));
        bridge.shutdown();
    }

    #[test]
    fn w23_wire_prefill_budget_override_unblocks_default_batched_prefill() {
        // Normal default auto budgets omit wire `prefill_budget_tokens` so `budget_override > 0`
        // does not disqualify bursts from `plan_batched_prefill_group`.
        assert_eq!(compute_wire_prefill_budget_override(4096, 2, None), None);
        assert_eq!(compute_wire_prefill_budget_override(4096, 2, Some(0)), None);
        assert_eq!(
            compute_wire_prefill_budget_override(
                4096,
                2,
                Some(DEFAULT_PREFILL_BUDGET_CONCURRENT_TOKENS),
            ),
            None
        );

        // Explicit non-default overrides remain enforced when active decoders exist.
        assert_eq!(
            compute_wire_prefill_budget_override(4096, 2, Some(512)),
            Some(512)
        );
        assert_eq!(
            compute_wire_prefill_budget_override(4096, 2, Some(4)),
            Some(4)
        );
        assert_eq!(
            compute_wire_prefill_budget_override(4096, 0, Some(512)),
            None
        );
        assert_eq!(
            compute_wire_prefill_budget_override(256, 2, Some(512)),
            None
        );
    }

    #[tokio::test]
    async fn w23_burst_coalesced_admission_batches_concurrent_enqueues() {
        let script = r#"
import json, os, sys
sys.stdout.write(json.dumps({
    "event": "ready",
    "protocol_version": 2,
    "max_slots": 16,
    "continuous_batching": True,
    "chunked_prefill": True,
}) + "\n")
sys.stdout.flush()

fd = sys.stdin.fileno()
buf = b""
max_chunk_enqueues = 0
while True:
    chunk = os.read(fd, 65536)
    if not chunk:
        break
    buf += chunk
    lines = buf.split(b"\n")
    buf = lines.pop()
    enq = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw.decode("utf-8"))
        cmd = msg.get("cmd")
        if cmd == "enqueue":
            enq.append(msg)
        elif cmd == "shutdown":
            sys.exit(0)
    if len(enq) > max_chunk_enqueues:
        max_chunk_enqueues = len(enq)
    for m in enq:
        rid = m["req_id"]
        pb = m.get("prefill_budget_tokens")
        sys.stdout.write(json.dumps({
            "event": "token",
            "req_id": rid,
            "tok": int(rid),
            "text": json.dumps({"chunk": len(enq), "max_chunk": max_chunk_enqueues, "pb": pb}),
        }) + "\n")
        sys.stdout.write(json.dumps({"event": "done", "req_id": rid, "finish_reason": "stop"}) + "\n")
    sys.stdout.flush()
"#;
        let mut cfg = RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.max_inflight = 16;
        cfg.heartbeat_interval = Duration::ZERO;
        cfg.admit_coalesce_us = 25_000; // 25 ms window for deterministic burst coalescing in CI
        let bridge = RunnerBridge::spawn(cfg).expect("spawn burst coalesce runner");
        for _ in 0..100 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(bridge.is_ready());

        // Submit 8 simultaneous requests with normal default prefill_budget_config = Some(0).
        let mut tasks = Vec::new();
        for i in 0..8usize {
            let b = bridge.clone();
            tasks.push(tokio::spawn(async move {
                let mut stream = b
                    .submit(RunnerGenerateRequest {
                        prompt_ids: vec![10 + i as u32; 16],
                        max_tokens: 4,
                        prefill_budget_config: Some(0),
                        ..RunnerGenerateRequest::default()
                    })
                    .await
                    .expect("submit burst req");
                let mut payload = String::new();
                while let Some(ev) = stream.recv().await {
                    if let Some(t) = ev.text {
                        payload.push_str(&t);
                    }
                    if ev.done {
                        break;
                    }
                }
                payload
            }));
        }

        let mut observed_max_chunk = 0usize;
        for t in tasks {
            let txt = t.await.unwrap();
            let v: Value = serde_json::from_str(&txt).expect("valid json payload");
            observed_max_chunk = observed_max_chunk.max(v["max_chunk"].as_u64().unwrap() as usize);
            assert_eq!(
                v["pb"],
                Value::Null,
                "normal default budget must omit wire prefill_budget_tokens to unblock batched prefill"
            );
        }
        let (batches, coalesced_enq) = bridge.stdin_coalesced_stats();
        assert!(
            batches >= 1 && coalesced_enq >= 2 && observed_max_chunk >= 2,
            "expected burst coalescing across 8 concurrent requests (batches={batches}, enq={coalesced_enq}, max_chunk={observed_max_chunk})"
        );
        bridge.shutdown();

        // Make the configured delay much larger than the timeout to prove the idle
        // writer actually flushes a single enqueue before its window expires.
        if solo_bypass_enabled(std::env::var("BANZ_ADMIT_SOLO_BYPASS").ok().as_deref()) {
            let mut solo_cfg =
                RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
            solo_cfg.heartbeat_interval = Duration::ZERO;
            solo_cfg.admit_coalesce_us = 5_000_000;
            solo_cfg.short_tail_policy.enabled = false;
            let solo = RunnerBridge::spawn(solo_cfg).unwrap();
            let mut stream = solo
                .submit(RunnerGenerateRequest {
                    prompt_ids: vec![1, 2, 3],
                    max_tokens: 2,
                    ..RunnerGenerateRequest::default()
                })
                .await
                .unwrap();
            let event = tokio::time::timeout(Duration::from_secs(1), stream.recv())
                .await
                .expect("idle enqueue waited for coalescing")
                .unwrap();
            assert!(event.text.is_some());
            solo.shutdown();
        }

        // Verify `admit_coalesce_us = 0` cleanly disables coalescing wait without breaking requests.
        let mut cfg0 = RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg0.heartbeat_interval = Duration::ZERO;
        cfg0.admit_coalesce_us = 0;
        let b0 = RunnerBridge::spawn(cfg0).expect("spawn no-coalesce runner");
        for _ in 0..100 {
            if b0.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let mut s = b0
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1, 2, 3],
                max_tokens: 2,
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let ev = s.recv().await.unwrap();
        assert!(ev.text.is_some());
        b0.shutdown();
    }

    #[tokio::test]
    async fn w23_batched_token_step_frames_and_single_line_compat() {
        let script = r#"
import json, sys
sys.stdout.write(json.dumps({
    "event": "ready",
    "protocol_version": 2,
    "max_slots": 8,
    "continuous_batching": True,
}) + "\n")
sys.stdout.flush()

pending = []
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        # Legacy untagged pong frame compatibility
        sys.stdout.write(json.dumps({"pong": msg.get("seq", 0)}) + "\n")
        sys.stdout.flush()
    elif cmd == "enqueue":
        pending.append(msg["req_id"])
        if len(pending) == 2:
            r1, r2 = pending
            # 1) Single-event tagged line (backwards compatibility)
            sys.stdout.write(json.dumps({"event": "token", "req_id": r1, "tok": 101, "text": "A1-"}) + "\n")
            # 2) Legacy untagged single-event line (backwards compatibility)
            sys.stdout.write(json.dumps({"id": r2, "tok": 201, "text": "B1-"}) + "\n")
            # 3) Tagged batched step frame (`"event":"tok_batch","events":[...]`)
            sys.stdout.write(json.dumps({
                "event": "tok_batch",
                "events": [
                    {"event": "token", "req_id": r1, "tok": 102, "text": "A2-"},
                    {"event": "token", "req_id": r2, "tok": 202, "text": "B2-"},
                ]
            }) + "\n")
            # 4) Untagged batched step frame (`{"events":[...]}`) mixing token + done!
            sys.stdout.write(json.dumps({
                "events": [
                    {"event": "token", "req_id": r1, "tok": 103, "text": "A3"},
                    {"event": "done",  "req_id": r1, "finish_reason": "stop"},
                    {"event": "token", "req_id": r2, "tok": 203, "text": "B3"},
                    {"event": "done",  "req_id": r2, "finish_reason": "stop"},
                ]
            }) + "\n")
            sys.stdout.flush()
            pending.clear()
    elif cmd == "shutdown":
        break
"#;
        let mut cfg = RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.heartbeat_interval = Duration::ZERO;
        cfg.admit_coalesce_us = 0;
        let bridge = RunnerBridge::spawn(cfg).expect("spawn batch-events runner");
        for _ in 0..100 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        let seq = bridge.send_ping().unwrap();
        assert!(seq >= 1);

        let mut s1 = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![1, 2],
                max_tokens: 4,
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();
        let mut s2 = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![3, 4],
                max_tokens: 4,
                ..RunnerGenerateRequest::default()
            })
            .await
            .unwrap();

        let (mut out1, mut out2) = (String::new(), String::new());
        while let Some(ev) = s1.recv().await {
            if let Some(t) = ev.text {
                out1.push_str(&t);
            }
            if ev.done {
                assert_eq!(ev.finish_reason.as_deref(), Some("stop"));
                break;
            }
        }
        while let Some(ev) = s2.recv().await {
            if let Some(t) = ev.text {
                out2.push_str(&t);
            }
            if ev.done {
                assert_eq!(ev.finish_reason.as_deref(), Some("stop"));
                break;
            }
        }
        assert_eq!(out1, "A1-A2-A3");
        assert_eq!(out2, "B1-B2-B3");
        let snap = bridge.snapshot();
        assert_eq!(snap.tokens_streamed, 6);
        assert_eq!(snap.requests_completed, 2);
        assert!(snap.pongs_received >= 1);
        bridge.shutdown();
    }

    #[test]
    fn fast_generate_request_serializer_matches_serde_json_exact() {
        // Minimal request (all optional fields omitted).
        let req_min = RunnerGenerateRequest {
            cmd: "generate".to_owned(),
            id: 7,
            prompt_ids: vec![0, 1, 9, 10, 99, 100, 128_821, 154_822],
            max_tokens: 16,
            ..RunnerGenerateRequest::default()
        };
        let fast_min = serialize_generate_request_fast(&req_min).expect("fast min");
        let ref_min = serde_json::to_string(&req_min).expect("serde min");
        assert_eq!(
            serde_json::from_str::<Value>(&fast_min).unwrap(),
            serde_json::from_str::<Value>(&ref_min).unwrap()
        );
        assert_eq!(fast_min, ref_min);

        // Maximal 8,238-token warm request with every optional field populated.
        let prompt_8k: Vec<u32> = (0..8238u32).map(|i| (i * 31 + 7) % 129_280).collect();
        let req_full = RunnerGenerateRequest {
            cmd: "enqueue".to_owned(),
            id: 42,
            req_id: Some(42),
            prompt_ids: prompt_8k,
            max_tokens: 128,
            temperature: 0.65,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            seed: Some(9876543210),
            stop: vec!["\n\"end\"".to_owned(), "<|eos|>".to_owned()],
            repetition_penalty: Some(1.05),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            reasoning_effort: "high".to_owned(),
            cached_prefix_tokens: 8228,
            prefix_block_hashes: vec!["0123456789abcdef0123456789abcdef".to_owned(); 64],
            checkpoint_id: Some(99),
            checkpoint_tokens: Some(8228),
            slot_affinity: Some(3),
            prefill_budget_tokens: Some(2048),
            sys_ckpt_ends: vec![512, 2048],
            fence_generation: Some(2),
            prefill_budget_config: Some(0),
            vocab_bitmask: None,
            levers: json!({"warm_tpc_icache": true, "mode": "fast"}),
            steer: Some(false),
            patch: Some("alpha\"beta".to_owned()),
            vision_stage: Some("/mnt/data/stage_0.bin".to_owned()),
            token_types: vec![-1, 0, 1, 2, 3, -128, 127],
        };
        let fast_full = serialize_generate_request_fast(&req_full).expect("fast full");
        let ref_full = serde_json::to_string(&req_full).expect("serde full");
        assert_eq!(
            serde_json::from_str::<Value>(&fast_full).unwrap(),
            serde_json::from_str::<Value>(&ref_full).unwrap()
        );
        assert_eq!(fast_full, ref_full);
    }

    #[tokio::test]
    async fn short_tail_warm_prefix_coalescing_and_solo_fast_bypass() {
        let script = r#"
import json, os, sys
sys.stdout.write(json.dumps({
    "event": "ready",
    "protocol_version": 2,
    "max_slots": 16,
    "continuous_batching": True,
    "prefix_checkpoints": True,
    "per_step_vocab_bitmask": True,
}) + "\n")
sys.stdout.flush()

fd = sys.stdin.fileno()
buf = b""
while True:
    chunk = os.read(fd, 65536)
    if not chunk:
        break
    buf += chunk
    lines = buf.split(b"\n")
    buf = lines.pop()
    enq = []
    shutdown = False
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        m = json.loads(raw.decode("utf-8"))
        cmd = m.get("cmd")
        if cmd == "shutdown":
            shutdown = True
        elif cmd == "enqueue":
            enq.append(m)
    if shutdown:
        break
    for m in enq:
        rid = m["req_id"]
        sys.stdout.write(json.dumps({
            "event": "token",
            "req_id": rid,
            "tok": int(rid),
            "text": json.dumps({"chunk": len(enq), "cached": m.get("cached_prefix_tokens", 0)}),
        }) + "\n")
        sys.stdout.write(json.dumps({"event": "done", "req_id": rid, "finish_reason": "stop"}) + "\n")
    sys.stdout.flush()
"#;
        let mut cfg = RunnerBridgeConfig::new("python3", vec!["-u".into(), "-c".into(), script.into()]);
        cfg.max_inflight = 16;
        cfg.heartbeat_interval = Duration::ZERO;
        cfg.admit_coalesce_us = 0; // prove short-tail coalescing works even when generic admit_coalesce_us=0
        cfg.short_tail_policy = ShortTailBatchPolicy::from_raw(true, 256, 5000, 2048, 16);
        let bridge = RunnerBridge::spawn(cfg).expect("spawn short-tail runner");
        for _ in 0..100 {
            if bridge.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(bridge.is_ready());

        // 1) Solo B=1 warm-prefix short-tail: zero-delay SoloFastBypass!
        let mut solo = bridge
            .submit(RunnerGenerateRequest {
                prompt_ids: vec![7u32; 300],
                cached_prefix_tokens: 256,
                max_tokens: 2,
                ..RunnerGenerateRequest::default()
            })
            .await
            .expect("submit solo warm req");
        while let Some(ev) = solo.recv().await {
            if ev.done {
                break;
            }
        }
        assert_eq!(
            bridge.stdin_short_tail_stats(),
            (0, 0),
            "solo B=1 warm-prefix request must fast-bypass with 0 coalescing"
        );

        // 2) Concurrent warm-prefix + guided-decoding short-tail burst (B=6): coalesced!
        let mut tasks = Vec::new();
        for i in 0..6usize {
            let b = bridge.clone();
            tasks.push(tokio::spawn(async move {
                let bm = if i % 2 == 1 {
                    Some(VocabBitmaskMetadata::all_allowed(
                        64,
                        crate::vocab_bitmask::StructuredOutputConstraint::JsonObject,
                    ))
                } else {
                    None
                };
                let mut stream = b
                    .submit(RunnerGenerateRequest {
                        prompt_ids: vec![11 + i as u32; 320],
                        cached_prefix_tokens: 256,
                        checkpoint_tokens: Some(256),
                        vocab_bitmask: bm,
                        max_tokens: 2,
                        ..RunnerGenerateRequest::default()
                    })
                    .await
                    .expect("submit concurrent warm short-tail");
                let mut text = String::new();
                while let Some(ev) = stream.recv().await {
                    if let Some(t) = ev.text {
                        text.push_str(&t);
                    }
                    if ev.done {
                        break;
                    }
                }
                text
            }));
        }
        for t in tasks {
            let txt = t.await.unwrap();
            let v: Value = serde_json::from_str(&txt).expect("valid json payload");
            assert_eq!(v["cached"].as_u64(), Some(256));
        }
        let (st_batches, st_enq) = bridge.stdin_short_tail_stats();
        assert!(
            st_batches >= 1 && st_enq >= 2,
            "expected concurrent warm short-tail burst to coalesce (batches={st_batches}, enq={st_enq})"
        );
        bridge.shutdown();
    }
}
