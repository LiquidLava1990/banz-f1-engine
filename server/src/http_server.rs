// SPDX-License-Identifier: Apache-2.0
//! Zero-Python Axum HTTP Control Plane for Banz F1 Engine.
//!
//! Wires `resin-http` (Apache-2.0) endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (OpenAI Chat Completions, streaming & non-streaming)
//! - `POST /v1/messages`         (Anthropic Messages API, streaming & non-streaming)
//! - `GET  /metrics`             (Prometheus text & protobuf exposition)
//! - `GET  /v1/engine/status`    (Banz F1 live Direct-SCAL / Engram / Diffusion / DP telemetry)
//! - `GET  /v1/engine/levers`    (Canonical 76-lever Speed Lever catalog, values & provenance)
//!
//! Backed directly by:
//! - `BanzEngineHandle` (`ffi.rs` -> C++20 `libbanz_f1.so`)
//! - `ModelRegistry` & declarative `ModelSpec` validation (`model_registry.rs`)
//! - `GaudiScheduler` & `JointPrefixCache` (`lib.rs`)
//! - `CurveKEstimator` (`curve_k.rs`)
//! - `BlockDiffusionState` (`diffusion_loop.rs`)
//! - `EngramTableLayout` & `EngramPrefetchPlan` (`engram_prefetch.rs`)
//! - `StopHoldbackFilter` (`stop_holdback.rs`: GAP-3 UTF-8 holdback + EOS guard)
//! - `DpPrefixRouter` (`supervisor.rs`: GAP-8 multi-replica DP prefix affinity)
//! - `resin-recipe` HF `Tokenizer` / `TokenizerEncoder` / `TokenizerDecoder` (GAP-2)

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering},
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::{
    Json, Router,
    body::{Body, to_bytes},
    extract::State,
    http::{
        Method, Request, StatusCode,
        header::{CONTENT_LENGTH, CONTENT_TYPE, HeaderName},
    },
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
};
use prometheus_client::encoding::prometheus_protobuf::prometheus_data_model::{
    Counter, Gauge, LabelPair, Metric, MetricFamily, MetricType as ProtoMetricType,
};
use resin_http::{
    ConversationRequest, FIRST_USER_PREFIX_BYTES_KEY, FinishReason, GenerationEvent, GenerationJob,
    MetricsEndpoint, RouteConfig, TokenCounter, encode_metrics, first_user_array_prefix_bytes,
    router as resin_router, serve_router_with_shutdown,
};
use resin_recipe::{
    Encoder, Prompt, PromptSpan, Recipe, Tokenizer, TokenizerDecoder, TokenizerEncoder,
    glm::Glm53FlashRecipe,
    qwen::{Qwen35Recipe, QwenRecipeParams},
};
use serde::Serialize;
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use crate::concurrency_turbo::{
    AutoProfileLookup, DEFAULT_AUTO_PROFILE_LOOKUP_PATH, SpecModelKind,
    resolve_auto_profile_or_fallback, select_adaptive_spec_for_levers,
};
use crate::curve_k::{CurveKEstimator, MtpCutoffSummary, MtpCutoffTable};
use crate::diffusion_loop::BlockDiffusionState;
use crate::engram_prefetch::{EngramTableLayout, PlePrimeLayout};
use crate::ffi::{BanzEngineHandle, GeStepBatch, GeStepResult, GeTokenIo, engine_version};
use crate::host_kv_offload::{
    BYTES_PER_GIB, HostKvOffloadCache, HostKvOffloadSnapshot, NvmePrefixL2Snapshot,
    NvmePrefixL2Store, PagedKvBlockAllocator, parse_host_kv_cache_gib_bytes,
};
use crate::model_registry::{
    BUILTIN_DEEPSEEK_V4_ENGRAM_JSON, BUILTIN_DIFFUSION_GEMMA_JSON, BUILTIN_ERNIE55_FLASH_JSON,
    BUILTIN_GLM53_FLASH_JSON, BUILTIN_MIMO_V26_FLASH_JSON, BUILTIN_MINIMAX_M3_JSON,
    BUILTIN_QWEN_ENGRAM_JSON, BUILTIN_QWEN4_35B_A3B_JSON, DecodeLoopMode, DrafterKind,
    EngramConfig, ModelRegistry, ModelSpec, canonical_model_id,
};
use crate::nanoflow_scheduler::{
    ContinuousBatchConfig, ContinuousBatchScheduler, DecodeInterleaveBudget, PREFILL_RIDGE_BUCKETS,
};
use crate::prompt_lookup::{DraftMatch, PromptLookupConfig, PromptLookupDrafter};
use crate::radix_prefix::{
    DEFAULT_RADIX_MAX_BYTES, DEFAULT_RADIX_MAX_ENTRIES, PrefixTokCacheStats, PrefixTokLookup,
    PrefixTokenizationCache, RadixInsertRequest, RadixInsertResult, RadixPrefixStats,
    RadixPrefixTree, prefix_tok_cache_env_enabled,
};
use crate::runner_bridge::{
    DEFAULT_MAX_REPEAT_WINDOW,
    DEFAULT_RUNNER_PREFILL_TIMEOUT_SECS, DEFAULT_RUNNER_STARTUP_TIMEOUT_SECS,
    DEFAULT_RUNNER_WATCHDOG_TIMEOUT_SECS, ParsedStreamDelta, RunnerBridge, RunnerBridgeConfig,
    RunnerBridgeSnapshot, RunnerGenerateRequest, StreamingTagParser, TokenGuardAbort,
    TokenStreamGuard, ToolCallFormat, is_valid_tool_call_id, next_unique_tool_call_id,
};
use crate::speed_levers::{
    ApplyOptions, DrafterMode, LeverId, LeverSource, SPEED_LEVER_COUNT, SpeedLevers,
};
use crate::stop_holdback::{StopHoldbackFilter, StopReason};
use crate::supervisor::DpPrefixRouter;
use crate::vocab_bitmask::{
    JsonGrammarState, StructuredOutputConstraint, ToolCallConstraintFsm, VocabBitmaskMetadata,
    forced_tool_choice_system_directive, prompt_opens_unclosed_thinking, tool_choice_is_none,
};
use crate::{
    ContextRegime, GaudiScheduler, JointPrefixCache, KV_GRAIN_TOKENS, PREFIX_BLOCK_GRAIN_TOKENS,
    PendingRequest, STATE_CHECKPOINT_GRAIN_TOKENS, compute_rolling_block_hashes,
    hash_session_prefix,
};

/// Default `max_output_tokens` when a client omits `max_tokens` (capped at remaining `max_context`).
pub const DEFAULT_MAX_OUTPUT_TOKENS: usize = 4_096;

/// Default per-request client SSE channel send deadline in seconds (`30s`, P0-1).
pub const DEFAULT_CLIENT_SEND_TIMEOUT_SECS: u64 = 30;

/// Canonical Qwen4-35B-A3B EOS token IDs: `<|im_end|>` (`248046`) and `<|endoftext|>` (`248044`).
pub const QWEN4_CANONICAL_EOS_TOKEN_IDS: [u32; 2] = [248_046, 248_044];

/// Stale Qwen2/3 EOS token IDs that must never stand in for Qwen4 (`[248046, 248044]`).
const STALE_QWEN23_EOS_TOKEN_IDS: [u32; 2] = [151_645, 151_643];

/// Canonical reasoning effort levels for thinking-always serving policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffortLevel {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffortLevel {
    /// Parses a reasoning effort string (`xhigh | high | low | off`; `max` maps to `XHigh` for GLM).
    pub fn parse(raw: &str, allow_glm_max_alias: bool) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "xhigh" => Ok(Self::XHigh),
            "high" => Ok(Self::High),
            "low" => Ok(Self::Low),
            "off" => Ok(Self::Off),
            "max" if allow_glm_max_alias => Ok(Self::XHigh),
            other => Err(if allow_glm_max_alias {
                format!(
                    "invalid reasoning_effort {other:?}; expected one of: xhigh, max, high, low, off"
                )
            } else {
                format!("invalid reasoning_effort {other:?}; expected one of: xhigh, high, low, off")
            }),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    /// Maps to `Glm53FlashRecipe`'s wire effort token (`"high"` or `"max"`; `"low"` and `"off"` are rejected).
    pub const fn glm_wire_str(self) -> Option<&'static str> {
        match self {
            Self::XHigh => Some("max"),
            Self::High => Some("high"),
            Self::Low | Self::Off => None,
        }
    }

    /// System instruction header injected for Qwen4 thinking modes.
    pub const fn qwen4_system_header(self) -> Option<&'static str> {
        match self {
            Self::XHigh => Some("Reasoning effort is set to xhigh."),
            Self::High => Some("Reasoning effort is set to high."),
            Self::Low => Some("Reasoning effort is set to low."),
            Self::Off => None,
        }
    }
}

/// Behavior when `--force-thinking` is active and a caller/config requests `off` or `enable_thinking=false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ForceThinkingAction {
    /// Fail closed with an explicit conflict error.
    #[default]
    Reject,
    /// Silently upgrade `off` / `enable_thinking=false` to the policy's default thinking effort.
    UpgradeToDefault,
}

/// Locked per-model thinking-always & reasoning-effort policy:
/// - **Qwen4:** supports `xhigh | high | low | off` (default `high`, overrideable via
///   `--reasoning-effort xhigh`), optional `--force-thinking` (rejects or upgrades `off`),
///   `preserve_thinking = true`, system header `Reasoning effort is set to <effort>.`.
/// - **GLM-5.3-Flash:** defaults explicitly to `high` (NEVER silent template `'max'`!),
///   `clear_thinking = false`, system header `Reasoning Effort: High`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReasoningPolicy {
    pub default_effort: ReasoningEffortLevel,
    pub force_thinking: bool,
    pub force_action: ForceThinkingAction,
    pub preserve_thinking: bool,
    pub clear_thinking: bool,
}

impl Default for ReasoningPolicy {
    fn default() -> Self {
        Self {
            default_effort: ReasoningEffortLevel::High,
            force_thinking: false,
            force_action: ForceThinkingAction::Reject,
            preserve_thinking: true,
            clear_thinking: false,
        }
    }
}

fn is_qwen4_spec(spec: &ModelSpec) -> bool {
    spec.model_id.to_ascii_lowercase().starts_with("qwen4")
        || spec
            .hf_model_type
            .as_deref()
            .is_some_and(|t| t.trim().to_ascii_lowercase().starts_with("qwen4"))
}

fn is_glm_spec(spec: &ModelSpec) -> bool {
    spec.hf_model_type
        .as_deref()
        .is_some_and(|t| t.trim().to_ascii_lowercase().starts_with("glm"))
        || spec.model_id.to_ascii_lowercase().starts_with("glm")
}

impl ReasoningPolicy {
    /// Returns the canonical owner-locked default [`ReasoningPolicy`] for `spec`.
    pub fn for_spec(spec: &ModelSpec) -> Self {
        Self {
            default_effort: ReasoningEffortLevel::High,
            force_thinking: false,
            force_action: ForceThinkingAction::Reject,
            preserve_thinking: is_qwen4_spec(spec) || is_glm_spec(spec),
            clear_thinking: false,
        }
    }

    /// Resolves and validates a [`ReasoningPolicy`] from [`ServerConfig`] and `spec`.
    /// Enforces `--force-thinking` conflict checking against `--reasoning-effort off`.
    pub fn from_server_config(cfg: &ServerConfig, spec: &ModelSpec) -> Result<Self, String> {
        let mut policy = Self::for_spec(spec);
        let is_glm = is_glm_spec(spec);
        policy.force_thinking = cfg.force_thinking;
        policy.force_action = cfg.force_thinking_action;
        if let Some(preserve) = cfg.preserve_thinking {
            policy.preserve_thinking = preserve;
        }
        if let Some(clear) = cfg.clear_thinking {
            policy.clear_thinking = clear;
        }
        if let Some(ref raw_effort) = cfg.reasoning_effort {
            let parsed = ReasoningEffortLevel::parse(raw_effort, is_glm)?;
            if parsed == ReasoningEffortLevel::Off {
                if policy.force_thinking {
                    match policy.force_action {
                        ForceThinkingAction::Reject => {
                            return Err(
                                "conflicting reasoning configuration: --force-thinking cannot be combined with --reasoning-effort off"
                                    .to_string(),
                            );
                        }
                        ForceThinkingAction::UpgradeToDefault => {
                            policy.default_effort = ReasoningEffortLevel::High;
                        }
                    }
                } else if is_glm {
                    return Err(
                        "GLM-5.3-Flash always opens a reasoning segment; --reasoning-effort off is not supported"
                            .to_string(),
                    );
                } else {
                    policy.default_effort = ReasoningEffortLevel::Off;
                }
            } else {
                policy.default_effort = parsed;
            }
        }
        Ok(policy)
    }

    /// Resolves a [`ReasoningPolicy`] by syncing [`ServerConfig`] with resolved [`SpeedLevers`].
    ///
    /// - An explicit `--lever reasoning_effort=...` (`LeverSource::Cli`) syncs `default_effort`
    ///   (rejecting invalid model values such as `max` on Qwen4).
    /// - When `cfg.reasoning_effort` is `None`, any non-default lever layer (`model_spec`, `env`,
    ///   `runtime_api`) supplies the server default reasoning effort.
    /// - Explicit `env`/`cli`/`runtime_api` overrides for `thinking_always_on` and
    ///   `preserve_thinking` sync cleanly without disturbing explicit top-level CLI flags.
    pub fn from_server_config_and_levers(
        cfg: &ServerConfig,
        spec: &ModelSpec,
        levers: &SpeedLevers,
    ) -> Result<Self, String> {
        let mut effective = cfg.clone();
        let eff_src = levers.sources[LeverId::ReasoningEffort.index()];
        if eff_src == LeverSource::Cli
            || (effective.reasoning_effort.is_none() && eff_src != LeverSource::Default)
        {
            effective.reasoning_effort = Some(levers.reasoning_effort.as_str().to_string());
        }
        let think_src = levers.sources[LeverId::ThinkingAlwaysOn.index()];
        if !effective.force_thinking
            && matches!(
                think_src,
                LeverSource::Env | LeverSource::Cli | LeverSource::RuntimeApi
            )
            && levers.thinking_always_on
        {
            effective.force_thinking = true;
        }
        let pres_src = levers.sources[LeverId::PreserveThinking.index()];
        if matches!(
            pres_src,
            LeverSource::Env | LeverSource::Cli | LeverSource::RuntimeApi
        ) {
            if effective.preserve_thinking.is_none() {
                effective.preserve_thinking = Some(levers.preserve_thinking);
            }
            if is_glm_spec(spec) && effective.clear_thinking.is_none() {
                effective.clear_thinking = Some(!levers.preserve_thinking);
            }
        }
        Self::from_server_config(&effective, spec)
    }

    /// Resolves the effective [`ReasoningEffortLevel`] for an individual request, applying
    /// model defaults (`high` for both Qwen4 and GLM-5.3-Flash) and `--force-thinking` guards.
    ///
    /// Honors nested `chat_template_kwargs.enable_thinking`, bare top-level `enable_thinking`
    /// (`extra["enable_thinking"]`), OpenAI Responses `reasoning.effort`, and Anthropic
    /// `thinking: {"type": "disabled" | "enabled" | "adaptive"}`.
    pub fn resolve_for_request(
        &self,
        spec: &ModelSpec,
        req: &ConversationRequest,
    ) -> Result<ReasoningEffortLevel, String> {
        let kw_effort = req
            .chat_template_kwargs
            .as_ref()
            .and_then(|m| m.get("reasoning_effort"))
            .and_then(Value::as_str);
        let extra_effort = req.extra.get("reasoning_effort").and_then(Value::as_str);
        let extra_reasoning_effort = req
            .extra
            .get("reasoning")
            .and_then(|v| v.get("effort"))
            .and_then(Value::as_str);
        let kw_enable_thinking = match req
            .chat_template_kwargs
            .as_ref()
            .and_then(|m| m.get("enable_thinking"))
        {
            Some(v) => parse_enable_thinking_field(v, "chat_template_kwargs.enable_thinking")?,
            None => None,
        };
        let top_enable_thinking = match req.extra.get("enable_thinking") {
            Some(v) => parse_enable_thinking_field(v, "enable_thinking")?,
            None => None,
        };
        let anthropic_enable_thinking = req
            .extra
            .get("thinking")
            .and_then(parse_anthropic_thinking_field);

        let raw_effort = req
            .reasoning_effort
            .as_deref()
            .or(kw_effort)
            .or(extra_effort)
            .or(extra_reasoning_effort);
        self.resolve_reasoning_fields(
            spec,
            raw_effort,
            top_enable_thinking,
            kw_enable_thinking,
            anthropic_enable_thinking,
        )
    }

    /// Pre-validates a raw JSON HTTP POST object (`/v1/chat/completions`, `/v1/responses`,
    /// `/v1/messages`, `/v1/messages/count_tokens`) before enqueueing so policy violations
    /// fail fast with HTTP `400 Bad Request` instead of worker `500 Internal Server Error`.
    pub fn validate_raw_json_request(
        &self,
        spec: &ModelSpec,
        obj: &Map<String, Value>,
    ) -> Result<ReasoningEffortLevel, String> {
        let kw_map = obj.get("chat_template_kwargs").and_then(Value::as_object);
        let top_effort = obj.get("reasoning_effort").and_then(Value::as_str);
        let kw_effort = kw_map
            .and_then(|m| m.get("reasoning_effort"))
            .and_then(Value::as_str);
        let responses_effort = obj
            .get("reasoning")
            .and_then(|v| v.get("effort"))
            .and_then(Value::as_str);
        let top_enable_thinking = match obj.get("enable_thinking") {
            Some(v) => parse_enable_thinking_field(v, "enable_thinking")?,
            None => None,
        };
        let kw_enable_thinking = match kw_map.and_then(|m| m.get("enable_thinking")) {
            Some(v) => parse_enable_thinking_field(v, "chat_template_kwargs.enable_thinking")?,
            None => None,
        };
        let anthropic_enable_thinking = obj.get("thinking").and_then(parse_anthropic_thinking_field);

        let raw_effort = top_effort.or(kw_effort).or(responses_effort);
        self.resolve_reasoning_fields(
            spec,
            raw_effort,
            top_enable_thinking,
            kw_enable_thinking,
            anthropic_enable_thinking,
        )
    }

    fn resolve_reasoning_fields(
        &self,
        spec: &ModelSpec,
        raw_effort: Option<&str>,
        top_enable_thinking: Option<bool>,
        kw_enable_thinking: Option<bool>,
        anthropic_enable_thinking: Option<bool>,
    ) -> Result<ReasoningEffortLevel, String> {
        let is_glm = is_glm_spec(spec);
        let fallback_effort = if self.default_effort == ReasoningEffortLevel::Off {
            ReasoningEffortLevel::High
        } else {
            self.default_effort
        };

        if let (Some(top), Some(kw)) = (top_enable_thinking, kw_enable_thinking)
            && top != kw
        {
            return Err(
                "conflicting request options: enable_thinking conflicts with chat_template_kwargs.enable_thinking"
                    .to_string(),
            );
        }
        let merged_enable = top_enable_thinking.or(kw_enable_thinking);
        if let (Some(en), Some(anth)) = (merged_enable, anthropic_enable_thinking)
            && en != anth
        {
            return Err(
                "conflicting request options: enable_thinking conflicts with thinking.type"
                    .to_string(),
            );
        }
        let enable_thinking = merged_enable.or(anthropic_enable_thinking);

        let requested_effort = match raw_effort {
            Some(s) => Some(ReasoningEffortLevel::parse(s, is_glm)?),
            None => None,
        };

        if enable_thinking == Some(false)
            && let Some(eff) = requested_effort
            && eff != ReasoningEffortLevel::Off
        {
            if self.force_thinking && self.force_action == ForceThinkingAction::UpgradeToDefault {
                return Ok(eff);
            }
            return Err(format!(
                "conflicting request options: enable_thinking=false conflicts with reasoning_effort={:?}",
                eff.as_str()
            ));
        }
        if enable_thinking == Some(true) && requested_effort == Some(ReasoningEffortLevel::Off) {
            return Err(
                "conflicting request options: enable_thinking=true conflicts with reasoning_effort=\"off\""
                    .to_string(),
            );
        }

        let effective = if enable_thinking == Some(false) {
            ReasoningEffortLevel::Off
        } else {
            requested_effort.unwrap_or(self.default_effort)
        };

        if effective == ReasoningEffortLevel::Off {
            if self.force_thinking {
                return match self.force_action {
                    ForceThinkingAction::Reject => Err(if anthropic_enable_thinking == Some(false) {
                        "thinking is enforced (--force-thinking); thinking.type=\"disabled\" / enable_thinking=false is rejected"
                            .to_string()
                    } else {
                        "thinking is enforced (--force-thinking); reasoning_effort=\"off\" / enable_thinking=false is rejected"
                            .to_string()
                    }),
                    ForceThinkingAction::UpgradeToDefault => Ok(fallback_effort),
                };
            }
            if is_glm {
                return Err(
                    "GLM-5.3-Flash always opens a reasoning segment; reasoning_effort=\"off\" is not supported"
                        .to_string(),
                );
            }
        }
        Ok(effective)
    }
}

fn parse_enable_thinking_field(val: &Value, field_name: &str) -> Result<Option<bool>, String> {
    match val {
        Value::Bool(b) => Ok(Some(*b)),
        Value::Null => Ok(None),
        _ => Err(format!("invalid {field_name}: expected a JSON boolean")),
    }
}

fn parse_anthropic_thinking_field(val: &Value) -> Option<bool> {
    let kind = val.as_object()?.get("type")?.as_str()?.trim();
    if kind.eq_ignore_ascii_case("disabled") {
        Some(false)
    } else if kind.eq_ignore_ascii_case("enabled") || kind.eq_ignore_ascii_case("adaptive") {
        Some(true)
    } else {
        None
    }
}

/// Resolves whether the in-process FFI `BanzEngineHandle` must stay in CPU-only dry-run mode.
///
/// When `use_runner_backend` is `true`, the child `--serve-stdio` runner subprocess exclusively
/// owns the Gaudi 2 `/dev/accel/*` device(s). Forcing the in-process FFI handle into dry-run mode
/// prevents double-opening the same card (`EBUSY` on `/dev/accel/accel*`, Pass-4 P1).
pub fn resolve_ffi_dry_run(
    cfg_dry_run_cpu_only: bool,
    use_runner_backend: bool,
) -> (bool, Option<&'static str>) {
    if use_runner_backend && !cfg_dry_run_cpu_only {
        (
            true,
            Some(
                "warning: --live ignored for in-process FFI because --backend runner manages \
                 Gaudi 2 devices in the child runner subprocess; keeping FFI in dry-run mode \
                 to avoid EBUSY double-open",
            ),
        )
    } else {
        (cfg_dry_run_cpu_only, None)
    }
}

/// Default minimum free HBM reserve in GiB (`2.0`) before spilling/rejecting admission.
pub const DEFAULT_MIN_FREE_HBM_GIB: f64 = 2.0;

/// Execution backend selection for `banz-f1-server --backend auto|ffi|runner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendMode {
    /// Selects `runner` if `--runner-bin` is supplied, otherwise in-process C ABI `ffi`.
    #[default]
    Auto,
    /// In-process C ABI (`libbanz_f1.so`) backend.
    Ffi,
    /// Persistent `--serve-stdio` framed-JSONL fast-runner subprocess backend (`RunnerBridge`).
    Runner,
}

impl BackendMode {
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ffi" => Ok(Self::Ffi),
            "runner" => Ok(Self::Runner),
            other => Err(format!(
                "invalid --backend value {other:?}; expected 'auto', 'ffi', or 'runner'"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ffi => "ffi",
            Self::Runner => "runner",
        }
    }
}

/// 1-token golden boot check state exposed on `/health`, `/ready`, and `/v1/engine/status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BootCheckState {
    Pending = 0,
    Pass = 1,
    Fail = 2,
}

impl BootCheckState {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Pass,
            2 => Self::Fail,
            _ => Self::Pending,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Pass => "pass",
            Self::Fail => "fail",
        }
    }
}

/// Configuration for launching the Banz F1 HTTP server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub model_id: String,
    pub world_size: u32,
    pub rank: u32,
    pub dry_run_cpu_only: bool,
    pub max_queue_depth: usize,
    pub fair_admit_ms: u64,
    pub prefix_cache_capacity: usize,
    pub enable_demo: bool,
    /// Execution backend selection (`--backend auto|ffi|runner`).
    pub backend: BackendMode,
    /// Optional path to fast runner binary speaking `--serve-stdio` JSONL (`--runner-bin`).
    pub runner_bin: Option<String>,
    /// Extra arguments forwarded to the runner subprocess (`--runner-args`).
    pub runner_args: Vec<String>,
    /// Optional runner cold-startup timeout in seconds waiting for `{"event":"ready"}`
    /// (`--runner-startup-timeout-secs` / `BANZ_RUNNER_STARTUP_TIMEOUT_SECS`, default `300`).
    pub runner_startup_timeout_secs: Option<u64>,
    /// Optional post-ready runner watchdog silence timeout in seconds
    /// (`--runner-watchdog-timeout-secs` / `BANZ_RUNNER_WATCHDOG_TIMEOUT_SECS`, default `30`).
    pub runner_watchdog_timeout_secs: Option<u64>,
    /// Optional extended post-ready watchdog timeout in seconds while awaiting first token of a
    /// prefill (`--runner-prefill-timeout-secs` / `BANZ_RUNNER_PREFILL_TIMEOUT_SECS`, default `120`, `0` = use watchdog).
    pub runner_prefill_timeout_secs: Option<u64>,
    /// Optional API key protecting `/v1/*` and `/metrics` via `Authorization: Bearer` or `x-api-key`
    /// (`--api-key` / `BANZ_API_KEY`, default `None` = disabled; empty string rejected fail-closed).
    pub api_key: Option<String>,
    /// Explicit opt-in permitting per-request `"levers"` overrides on inference POST bodies
    /// (`--allow-request-levers`, default `false` fail-closed, P1-4).
    pub allow_request_levers: bool,
    /// Bounded deadline for sending one SSE event into a client's channel before treating the
    /// client as stalled and cancelling only that request (default `30s`, P0-1).
    pub client_send_timeout: Duration,
    /// Bounded host-RAM KV + recurrent state LRU offload cache in GiB (`--host-kv-cache-gib`, default `0.0`).
    pub host_kv_cache_gib: f64,
    /// Optional NVMe L2 persistent prefix block store (`--prefix-disk-dir` / `BANZ_PREFIX_L2_NVME_DIR`).
    /// Default `None` (disabled; zero behavior change when unset).
    pub nvme_l2_store: Option<Arc<NvmePrefixL2Store>>,
    /// Minimum free HBM reserve in GiB before spilling warm prefix blocks or rejecting (`--min-free-hbm-gib`, default `2.0`).
    pub min_free_hbm_gib: f64,
    /// Streaming infinite repetition-loop guard window (`--max-repeat-window`, default `64`, `0` disables).
    pub max_repeat_window: usize,
    /// Optional 1-token golden boot check prompt token ID (`--boot-check-prompt-id`).
    pub boot_check_prompt_id: Option<u32>,
    /// Optional expected greedy output token ID for 1-token golden boot check (`--boot-check-expected-tok`).
    pub boot_check_expected_tok: Option<u32>,
    /// Optional explicit path to a HuggingFace `tokenizer.json` loaded via `resin-recipe`.
    pub tokenizer_path: Option<String>,
    /// Optional model checkpoint directory containing `tokenizer.json` / `config.json`.
    pub model_dir: Option<String>,
    /// Optional packed `.bnzw` directory (`manifest.json` + `rank{r}.bnzw`) for C ABI v2 `load_model`.
    pub weights_dir: Option<String>,
    /// Optional baked MME descriptor cache file (`.bzf1`) for C ABI v2 `load_model`.
    pub mme_cache_path: Option<String>,
    /// Optional declarative schema_version=1 JSON model spec path passed via `--spec`.
    pub spec_path: Option<String>,
    /// Default output token budget when omitted by caller (default 4096, capped at `max_context`).
    pub default_max_output_tokens: usize,
    /// Number of Data-Parallel replicas managed by `DpPrefixRouter` (e.g., 1, 2 for 2xTP4, 8 for 8xTP1).
    pub dp_replicas: usize,
    /// Optional explicit EOS token IDs merged with `spec.eos_token_ids` and HF tokenizer special tokens.
    pub eos_token_ids: Vec<u32>,
    /// Opt-in execution-time prefix-cache prefill skip (default `false` until per-request owned
    /// KV block tables and 4096-grain recurrent state snapshots exist, Track C R1).
    /// Prefix-cache lookup hits are still tracked for telemetry when `false`.
    pub enable_prefix_prefill_skip: bool,
    /// Optional server default reasoning effort (`--reasoning-effort xhigh|high|low|off`).
    /// When `None`, defaults explicitly to `high` for both Qwen4 and GLM-5.3-Flash (never silent GLM `'max'`).
    pub reasoning_effort: Option<String>,
    /// Enforces thinking-always mode (`--force-thinking`), rejecting or upgrading `off` / `enable_thinking=false`.
    pub force_thinking: bool,
    /// Conflict handling policy when `force_thinking == true` (default: `Reject`).
    pub force_thinking_action: ForceThinkingAction,
    /// Optional override for Qwen4 `preserve_thinking` (defaults to `true` for Qwen4).
    pub preserve_thinking: Option<bool>,
    /// Optional override for GLM-5.3-Flash `clear_thinking` (defaults to `false` for GLM-5.3-Flash).
    pub clear_thinking: Option<bool>,
    /// Repeatable CLI speed lever override strings (`"key=val"` or CSV `"k1=v1,k2=v2"`).
    pub lever_overrides: Vec<String>,
    /// Rejects enabling any `experimental` speed lever in addition to `hw_fault_gated` levers.
    pub strict_levers: bool,
    /// Applies `BANZ_LEVERS` and `BANZ_LEVER_*` from the live process environment (default `true`).
    pub apply_env_levers: bool,
    /// Maximum cached exact-token radix prefix checkpoints (`--radix-prefix-max-entries`, `P6-18`).
    pub radix_prefix_max_entries: usize,
    /// Maximum tracked KV + recurrent checkpoint bytes in radix prefix tree (`P6-18`).
    pub radix_prefix_max_bytes: u64,
    /// Chunked-prefill preemption token budget passed on v2 `enqueue` when active decode slots exist
    /// (`--prefill-budget-tokens`, default `None` / `0` = auto: `2048` solo, `1024` concurrent;
    /// explicit `Some(n > 0)` overrides directly; `P6-23` / Wave-7).
    pub prefill_budget_tokens: Option<usize>,
    /// Optional idle-session host-DDR offload sweep threshold in seconds (`--idle-slot-offload-secs`,
    /// default `0` = disabled; gracefully ignored on legacy v1 runners, `P6-23`).
    pub idle_slot_offload_secs: u64,
    /// Optional path to `bench_results/auto_profile_lookup.json` produced by
    /// `tools/check_matrix_ledger.py --emit-lookup` (`--auto-profile-lookup`).
    pub auto_profile_lookup_path: Option<String>,
    /// Optional runtime context-length ceiling overriding `spec.max_context_tokens` when lower
    /// (`--max-context-tokens <u32>`, default `None` / `0` = use model spec ceiling).
    pub max_context_tokens: Option<u32>,
    /// Optional explicit concurrency / batch-slot ceiling overriding the TP-tier default
    /// `burst_max_c` (`--max-batch <usize>`, e.g. `32`/`64` on TP1 Qwen4 or `16`/`24` on TP4
    /// GLM-5.3; default `None` preserves existing TP-tier defaults, `R4-01`).
    pub max_batch: Option<usize>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".into(),
            model_id: "glm53_flash".into(),
            world_size: 4,
            rank: 0,
            dry_run_cpu_only: true,
            max_queue_depth: 128,
            fair_admit_ms: 5_000,
            prefix_cache_capacity: 512,
            enable_demo: false,
            backend: BackendMode::Auto,
            runner_bin: None,
            runner_args: Vec::new(),
            runner_startup_timeout_secs: None,
            runner_watchdog_timeout_secs: None,
            runner_prefill_timeout_secs: None,
            api_key: None,
            allow_request_levers: false,
            client_send_timeout: Duration::from_secs(DEFAULT_CLIENT_SEND_TIMEOUT_SECS),
            host_kv_cache_gib: 0.0,
            nvme_l2_store: None,
            min_free_hbm_gib: DEFAULT_MIN_FREE_HBM_GIB,
            max_repeat_window: DEFAULT_MAX_REPEAT_WINDOW,
            boot_check_prompt_id: None,
            boot_check_expected_tok: None,
            tokenizer_path: None,
            model_dir: None,
            weights_dir: None,
            mme_cache_path: None,
            spec_path: None,
            default_max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            dp_replicas: 1,
            eos_token_ids: Vec::new(),
            enable_prefix_prefill_skip: false,
            reasoning_effort: None,
            force_thinking: false,
            force_thinking_action: ForceThinkingAction::Reject,
            preserve_thinking: None,
            clear_thinking: None,
            lever_overrides: Vec::new(),
            strict_levers: false,
            apply_env_levers: true,
            radix_prefix_max_entries: DEFAULT_RADIX_MAX_ENTRIES,
            radix_prefix_max_bytes: DEFAULT_RADIX_MAX_BYTES,
            prefill_budget_tokens: None,
            idle_slot_offload_secs: 0,
            auto_profile_lookup_path: None,
            max_context_tokens: None,
            max_batch: None,
        }
    }
}

/// Returns the embedded canonical `schema_version = 1` JSON string for a built-in model ID.
fn builtin_model_spec_json(model_id: &str) -> Option<&'static str> {
    match canonical_model_id(model_id).as_str() {
        "glm53_flash" => Some(BUILTIN_GLM53_FLASH_JSON),
        "qwen4_35b_a3b" => Some(BUILTIN_QWEN4_35B_A3B_JSON),
        "deepseek_v4_engram" => Some(BUILTIN_DEEPSEEK_V4_ENGRAM_JSON),
        "minimax_m3" => Some(BUILTIN_MINIMAX_M3_JSON),
        "qwen_engram" => Some(BUILTIN_QWEN_ENGRAM_JSON),
        "diffusion_gemma" => Some(BUILTIN_DIFFUSION_GEMMA_JSON),
        "ernie55_flash" => Some(BUILTIN_ERNIE55_FLASH_JSON),
        "mimo_v26_flash" => Some(BUILTIN_MIMO_V26_FLASH_JSON),
        _ => None,
    }
}

fn resolve_model_spec_raw_json(
    cfg: &ServerConfig,
    spec: &ModelSpec,
) -> Result<Option<String>, String> {
    if let Some(ref spec_path) = cfg.spec_path {
        let raw = std::fs::read_to_string(spec_path)
            .map_err(|e| format!("failed to read --spec {spec_path:?}: {e}"))?;
        if let Ok(val) = serde_json::from_str::<Value>(&raw)
            && let Some(file_id) = val.get("model_id").and_then(Value::as_str)
            && !file_id.is_empty()
            && canonical_model_id(file_id) != canonical_model_id(&spec.model_id)
            && let Some(builtin) = builtin_model_spec_json(&spec.model_id)
        {
            return Ok(Some(builtin.to_owned()));
        }
        return Ok(Some(raw));
    }
    Ok(builtin_model_spec_json(&spec.model_id).map(ToOwned::to_owned))
}

/// Resolves and validates layered [`SpeedLevers`] fail-closed in canonical order:
/// `default -> model spec raw JSON -> process env -> CLI lever_overrides -> validate()`.
pub fn resolve_speed_levers(cfg: &ServerConfig, spec: &ModelSpec) -> Result<SpeedLevers, String> {
    let opts = if cfg.strict_levers {
        ApplyOptions::strict_production()
    } else {
        ApplyOptions::permissive()
    };
    let mut levers = SpeedLevers::default();
    if let Some(raw_json) = resolve_model_spec_raw_json(cfg, spec)? {
        levers
            .merge_model_spec_json(&raw_json, opts)
            .map_err(|e| format!("invalid speed levers in model spec {:?}: {e}", spec.model_id))?;
    } else {
        levers.model_id = Some(spec.model_id.clone());
    }
    if cfg.apply_env_levers {
        levers
            .apply_process_env(opts)
            .map_err(|e| format!("invalid speed lever in environment: {e}"))?;
    }
    for entry in &cfg.lever_overrides {
        levers
            .parse_overrides(entry, LeverSource::Cli, opts)
            .map_err(|e| format!("invalid --lever override {entry:?}: {e}"))?;
    }
    levers
        .validate(opts)
        .map_err(|e| format!("speed lever validation failed: {e}"))?;
    Ok(levers)
}

/// Attempts a zero-weight host-side N-gram suffix draft when [`PromptLookupDrafter`] is active.
pub fn try_prompt_lookup_draft(
    drafter: Option<&mut PromptLookupDrafter>,
    context_tail: &[u32],
    max_k: usize,
) -> Option<DraftMatch> {
    if max_k == 0 {
        return None;
    }
    drafter?.draft_for_context(context_tail, Some(max_k))
}

/// Host-DDR conditional-memory layout dispatched by the HTTP worker (`P0-12`):
/// selects consecutive-prime [`PlePrimeLayout`] for Qwen4 / prime-sized PLE specs and
/// [`EngramTableLayout`] for uniform-bucket Engram specs (e.g., DeepSeek-V4 Engram).
#[derive(Debug, Clone)]
enum ServerEngramLayout {
    Uniform(EngramTableLayout),
    PlePrime {
        layouts: Vec<PlePrimeLayout>,
    },
}

fn spec_uses_ple_prime_layout(spec: &ModelSpec, cfg: &EngramConfig) -> bool {
    cfg.ngram_vocab_size_base.is_some()
        || spec.model_id.to_ascii_lowercase().starts_with("qwen4")
        || spec
            .hf_model_type
            .as_deref()
            .is_some_and(|t| t.to_ascii_lowercase().starts_with("qwen4"))
}

impl ServerEngramLayout {
    const BASE_HOST_VA: u64 = 0x0000_7000_0000_0000;
    const PLE_DEFAULT_SEED: u64 = 0x5157_454E_3450_4C45; // "QWEN4PLE"

    fn from_spec(spec: &ModelSpec) -> Result<Option<Self>, String> {
        let Some(engram_cfg) = spec.engram.as_ref() else {
            return Ok(None);
        };
        if spec_uses_ple_prime_layout(spec, engram_cfg) {
            if engram_cfg.engram_layers.is_empty() {
                return Err("PLE engram config must declare at least one target layer".into());
            }
            let mut layouts = Vec::with_capacity(engram_cfg.engram_layers.len());
            let mut cursor_va = Self::BASE_HOST_VA;
            for &layer_id in &engram_cfg.engram_layers {
                let ple = PlePrimeLayout::from_engram_config(
                    engram_cfg,
                    layer_id,
                    cursor_va,
                    Self::PLE_DEFAULT_SEED,
                    spec.pad_token_id,
                )
                .map_err(|e| format!("PlePrimeLayout(layer {layer_id}) failed: {e}"))?;
                let bytes = ple
                    .total_host_bytes()
                    .ok_or_else(|| format!("PlePrimeLayout(layer {layer_id}) byte size overflow"))?;
                let aligned_bytes = (bytes.saturating_add(4095)) & !4095u64;
                cursor_va = cursor_va
                    .checked_add(aligned_bytes)
                    .ok_or_else(|| "PlePrimeLayout host VA overflow".to_string())?;
                layouts.push(ple);
            }
            Ok(Some(Self::PlePrime { layouts }))
        } else {
            let mut layout = EngramTableLayout::from_config(engram_cfg, Self::BASE_HOST_VA)
                .map_err(|e| e.to_string())?;
            if let Some(pad) = spec.pad_token_id {
                layout = layout.with_pad_token_id(pad);
            }
            Ok(Some(Self::Uniform(layout)))
        }
    }

    const fn kind_name(&self) -> &'static str {
        match self {
            Self::Uniform(_) => "uniform_engram",
            Self::PlePrime { .. } => "ple_prime",
        }
    }

    fn plan_pdma_counts(&self, step_id: u64, history_tail: &[u32], step_tokens: &[u32]) -> (u64, u64) {
        if step_tokens.is_empty() {
            return (0, 0);
        }
        match self {
            Self::Uniform(layout) => {
                let plan = layout.plan_step_prefetch(step_id, history_tail, step_tokens);
                (plan.total_pdma_transfers as u64, plan.total_transfer_bytes)
            }
            Self::PlePrime { layouts } => {
                let mut total_xfers = 0u64;
                let mut total_bytes = 0u64;
                for ple in layouts {
                    if let Ok(per_tok_rows) = ple.plan_step_global_rows(history_tail, step_tokens) {
                        let valid_rows: u64 = per_tok_rows
                            .iter()
                            .flat_map(|cols| cols.iter())
                            .filter(|&&r| ple.global_row_host_va(r).is_some())
                            .count() as u64;
                        total_xfers = total_xfers.saturating_add(valid_rows);
                        total_bytes = total_bytes
                            .saturating_add(valid_rows.saturating_mul(ple.packed_row_bytes as u64));
                    }
                }
                (total_xfers, total_bytes)
            }
        }
    }
}

/// Builds an offset-tracking ordinary HF tokenizer matching `resin-recipe::TokenizerEncoder`
/// so prefix-tokenization cache hits reproduce 100% identical token IDs on literal control text.
fn build_ordinary_tokenizer(tokenizer: &Tokenizer) -> Result<Tokenizer, String> {
    let mut ordinary = tokenizer.clone();
    let controls: Vec<_> = ordinary
        .get_added_tokens_decoder()
        .into_values()
        .filter(|token| token.content.starts_with('<') || token.content.starts_with('｜'))
        .map(|token| token.special(true))
        .collect();
    ordinary
        .add_special_tokens(controls)
        .map_err(|e| format!("failed to configure ordinary tokenizer: {e}"))?;
    ordinary.set_encode_special_tokens(true);
    Ok(ordinary)
}

/// Real HuggingFace `tokenizer.json` backend via `resin-recipe`, with clean deterministic
/// fallback when running `--demo` or unit tests without a checkpoint directory on disk.
pub enum PromptTokenizer {
    HuggingFace {
        tokenizer: Arc<Tokenizer>,
        encoder: Box<TokenizerEncoder>,
        ordinary: Option<Arc<Tokenizer>>,
        prefix_tok_cache: Option<Arc<Mutex<PrefixTokenizationCache>>>,
        source: String,
    },
    DeterministicFallback {
        vocab_size: u32,
    },
}

/// Encoded prompt token IDs paired with `[start_tok, end_tok)` span offsets.
pub type PromptSpanOffsets = (Vec<u32>, Vec<(usize, usize)>);

impl PromptTokenizer {
    /// Loads a real HF `tokenizer.json` from `cfg.tokenizer_path` or `cfg.model_dir/tokenizer.json`.
    /// Fails closed when no tokenizer is configured unless `cfg.enable_demo` (`--demo`) is set (`P0-5`).
    pub fn load_or_fallback(cfg: &ServerConfig, spec: &ModelSpec) -> Result<Self, String> {
        let candidate: Option<PathBuf> = if let Some(path) = &cfg.tokenizer_path {
            Some(PathBuf::from(path))
        } else {
            cfg.model_dir
                .as_ref()
                .map(|dir| Path::new(dir).join("tokenizer.json"))
        };

        match candidate {
            Some(path) if path.is_file() => Self::from_file(&path),
            Some(path) if cfg.enable_demo => {
                // Clean fallback ONLY when running `--demo` without a model dir on disk.
                let _ = path;
                Ok(Self::DeterministicFallback {
                    vocab_size: spec.vocab_size,
                })
            }
            Some(path) => Err(format!(
                "tokenizer file not found at {} (pass --demo to allow deterministic fallback)",
                path.display()
            )),
            None if cfg.enable_demo => Ok(Self::DeterministicFallback {
                vocab_size: spec.vocab_size,
            }),
            None => Err(
                "no tokenizer configured: pass --model-dir <hf_dir> or --tokenizer <tokenizer.json> (or --demo)"
                    .to_string(),
            ),
        }
    }

    /// Loads a real HF `tokenizer.json` from disk using `resin-recipe`.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let tok = Tokenizer::from_file(path)
            .map_err(|e| format!("failed to load HF tokenizer {}: {e}", path.display()))?;
        let arc_tok = Arc::new(tok);
        let encoder = TokenizerEncoder::new(Arc::clone(&arc_tok))
            .map_err(|e| format!("failed to initialize resin-recipe TokenizerEncoder: {e}"))?;
        let cache_on = prefix_tok_cache_env_enabled();
        let ordinary = if cache_on {
            build_ordinary_tokenizer(&arc_tok).ok().map(Arc::new)
        } else {
            None
        };
        let prefix_tok_cache = cache_on.then(|| Arc::new(Mutex::new(PrefixTokenizationCache::default())));
        Ok(Self::HuggingFace {
            tokenizer: arc_tok,
            encoder: Box::new(encoder),
            ordinary,
            prefix_tok_cache,
            source: path.display().to_string(),
        })
    }

    /// Loads a real HF `tokenizer.json` from raw UTF-8 JSON bytes (useful for embedded specs & tests).
    pub fn from_json_bytes(bytes: &[u8], source_label: impl Into<String>) -> Result<Self, String> {
        let tok = Tokenizer::from_bytes(bytes)
            .map_err(|e| format!("failed to parse HF tokenizer JSON: {e}"))?;
        let arc_tok = Arc::new(tok);
        let encoder = TokenizerEncoder::new(Arc::clone(&arc_tok))
            .map_err(|e| format!("failed to initialize resin-recipe TokenizerEncoder: {e}"))?;
        let cache_on = prefix_tok_cache_env_enabled();
        let ordinary = if cache_on {
            build_ordinary_tokenizer(&arc_tok).ok().map(Arc::new)
        } else {
            None
        };
        let prefix_tok_cache = cache_on.then(|| Arc::new(Mutex::new(PrefixTokenizationCache::default())));
        Ok(Self::HuggingFace {
            tokenizer: arc_tok,
            encoder: Box::new(encoder),
            ordinary,
            prefix_tok_cache,
            source: source_label.into(),
        })
    }

    /// Explicitly enables or disables the bounded LRU prompt prefix tokenization cache.
    pub fn with_prefix_tok_cache(mut self, enabled: bool) -> Self {
        if let Self::HuggingFace {
            ref tokenizer,
            ref mut ordinary,
            ref mut prefix_tok_cache,
            ..
        } = self
        {
            if enabled {
                if ordinary.is_none() {
                    *ordinary = build_ordinary_tokenizer(tokenizer).ok().map(Arc::new);
                }
                if prefix_tok_cache.is_none() {
                    *prefix_tok_cache = Some(Arc::new(Mutex::new(PrefixTokenizationCache::default())));
                }
            } else {
                *ordinary = None;
                *prefix_tok_cache = None;
            }
        }
        self
    }

    /// Returns a snapshot of prefix tokenization cache statistics when enabled.
    pub fn prefix_tok_cache_stats(&self) -> Option<PrefixTokCacheStats> {
        match self {
            Self::HuggingFace {
                prefix_tok_cache: Some(cache),
                ..
            } => cache.lock().ok().map(|c| c.stats()),
            _ => None,
        }
    }

    /// Encodes an ordinary text span via the verified prefix tokenization cache when active,
    /// falling back cleanly to full `encoder.encode_text` on cache miss or anchor mismatch.
    fn encode_hf_text(
        encoder: &TokenizerEncoder,
        ordinary: Option<&Arc<Tokenizer>>,
        prefix_tok_cache: Option<&Arc<Mutex<PrefixTokenizationCache>>>,
        text: &str,
    ) -> Result<Vec<u32>, String> {
        let Some(cache_arc) = prefix_tok_cache else {
            return encoder
                .encode_text(text)
                .map_err(|e| format!("tokenizer encode error: {e}"));
        };
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let (lookup, min_prefix_bytes, min_exact_bytes) = match cache_arc.lock() {
            Ok(mut c) => (c.lookup(text), c.min_prefix_bytes(), c.min_exact_bytes()),
            Err(_) => {
                return encoder
                    .encode_text(text)
                    .map_err(|e| format!("tokenizer encode error: {e}"));
            }
        };

        match lookup {
            PrefixTokLookup::ExactHit(arc_ids) => return Ok((*arc_ids).clone()),
            PrefixTokLookup::PrefixPlan(plan) => {
                type TailEncodeOut = (Vec<u32>, Option<Vec<(usize, usize)>>);
                let tail = &text[plan.anchor_byte..];
                let tail_res: Result<TailEncodeOut, String> =
                    if let Some(ord) = ordinary {
                        ord.encode(tail, false)
                            .map(|enc| (enc.get_ids().to_vec(), Some(enc.get_offsets().to_vec())))
                            .map_err(|e| format!("tokenizer encode error: {e}"))
                    } else {
                        encoder
                            .encode_text(tail)
                            .map(|ids| (ids, None))
                            .map_err(|e| format!("tokenizer encode error: {e}"))
                    };
                if let Ok((tail_ids, tail_offs)) = tail_res
                    && let Some(merged) = plan.verify_and_merge(&tail_ids)
                {
                    let merged_offs = tail_offs
                        .as_deref()
                        .and_then(|to| plan.merge_offsets(to, text.len()));
                    if let Ok(mut c) = cache_arc.lock() {
                        c.record_prefix_hit(plan.anchor_byte);
                        // Only insert a new tip entry when the prompt grew materially past the
                        // matched prefix (avoiding near-duplicate 32 KB copies on short warm suffixes).
                        if text.len() >= min_prefix_bytes
                            && (text.len() == plan.lcp_bytes
                                || text.len().saturating_sub(plan.lcp_bytes) >= 256)
                        {
                            c.insert(text, merged.clone(), merged_offs);
                        }
                    }
                    return Ok(merged);
                }
                if let Ok(mut c) = cache_arc.lock() {
                    c.record_anchor_reject();
                }
            }
            PrefixTokLookup::Miss => {}
        }

        // Cold miss or fail-closed anchor rejection: run full tokenization outside lock.
        if text.len() >= min_prefix_bytes
            && let Some(ord) = ordinary
        {
            let enc = ord
                .encode(text, false)
                .map_err(|e| format!("tokenizer encode error: {e}"))?;
            let ids = enc.get_ids().to_vec();
            let offs = enc.get_offsets().to_vec();
            if let Ok(mut c) = cache_arc.lock() {
                c.insert(text, ids.clone(), Some(offs));
            }
            return Ok(ids);
        }

        let ids = encoder
            .encode_text(text)
            .map_err(|e| format!("tokenizer encode error: {e}"))?;
        if text.len() >= min_exact_bytes
            && let Ok(mut c) = cache_arc.lock()
        {
            c.insert(text, ids.clone(), None);
        }
        Ok(ids)
    }

    pub fn mode_name(&self) -> &'static str {
        match self {
            Self::HuggingFace { .. } => "hf_resin_recipe",
            Self::DeterministicFallback { .. } => "deterministic_fallback",
        }
    }

    pub fn source_label(&self) -> Option<&str> {
        match self {
            Self::HuggingFace { source, .. } => Some(source.as_str()),
            Self::DeterministicFallback { .. } => None,
        }
    }

    /// Encodes plain text into token IDs via `resin-recipe::TokenizerEncoder` or `--demo` fallback.
    /// Returns `Err` on encode failure or empty encoding; never silently substitutes `[16]` (`P0-5`).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        match self {
            Self::HuggingFace {
                encoder,
                ordinary,
                prefix_tok_cache,
                ..
            } => {
                let ids = Self::encode_hf_text(
                    encoder.as_ref(),
                    ordinary.as_ref(),
                    prefix_tok_cache.as_ref(),
                    text,
                )?;
                if ids.is_empty() {
                    return Err("tokenizer encoded empty token sequence".to_string());
                }
                Ok(ids)
            }
            Self::DeterministicFallback { vocab_size } => {
                Ok(tokenize_deterministic(text, *vocab_size))
            }
        }
    }

    /// Encodes a structured chat-template [`Prompt`] preserving explicit control-token spans
    /// via `Prompt::encode` (`P0-6`), returning `Err` on any missing control token or encode failure.
    pub fn encode_prompt(&self, prompt: &Prompt) -> Result<Vec<u32>, String> {
        let (ids, _spans) = self.encode_prompt_with_span_offsets(prompt)?;
        Ok(ids)
    }

    /// Encodes `prompt` identically to [`Self::encode_prompt`] while also recording each
    /// [`PromptSpan`]'s `[start_tok, end_tok)` slice inside the returned token vector
    /// (`HuggingFace` mode; empty span vector in `DeterministicFallback` mode).
    pub fn encode_prompt_with_span_offsets(
        &self,
        prompt: &Prompt,
    ) -> Result<PromptSpanOffsets, String> {
        match self {
            Self::HuggingFace {
                encoder,
                ordinary,
                prefix_tok_cache,
                ..
            } => {
                let mut ids = Vec::new();
                let mut span_offsets = Vec::with_capacity(prompt.spans.len());
                for span in &prompt.spans {
                    let start = ids.len();
                    match span {
                        PromptSpan::Text(text) => {
                            let part = Self::encode_hf_text(
                                encoder.as_ref(),
                                ordinary.as_ref(),
                                prefix_tok_cache.as_ref(),
                                text,
                            )
                            .map_err(|e| format!("chat template encode error: {e}"))?;
                            ids.extend(part);
                        }
                        PromptSpan::Special(token) => {
                            let id = encoder
                                .special_id(token)
                                .map_err(|e| format!("chat template encode error: {e}"))?;
                            ids.push(id);
                        }
                    }
                    span_offsets.push((start, ids.len()));
                }
                if ids.is_empty() {
                    return Err("rendered prompt encoded to empty token sequence".to_string());
                }
                Ok((ids, span_offsets))
            }
            Self::DeterministicFallback { vocab_size } => Ok((
                tokenize_deterministic(&prompt.rendered_text(), *vocab_size),
                Vec::new(),
            )),
        }
    }

    /// Creates one zero-trace incremental streaming decoder per request to preserve split
    /// multi-byte UTF-8 sequences across token boundaries (`P0-4`, `R57-14`).
    pub fn new_stream_decoder(&self) -> Result<Option<RequestStreamDecoder>, String> {
        match self {
            Self::HuggingFace { tokenizer, .. } => Ok(Some(RequestStreamDecoder::Incremental(
                TokenizerDecoder::new_text_only(Arc::clone(tokenizer)),
            ))),
            Self::DeterministicFallback { .. } => Ok(None),
        }
    }

    /// Decodes a complete token slice in one shot (utility for diagnostics & tests).
    pub fn decode_tokens(&self, ids: &[u32]) -> Option<String> {
        let mut dec = self.new_stream_decoder().ok()??;
        let mut out = dec.push(ids, 0).ok()?;
        out.push_str(&dec.finish().ok()?);
        Some(out)
    }

    /// Probes standard EOS special tokens present in a loaded HF `tokenizer.json`.
    pub fn probe_eos_token_ids(&self) -> Vec<u32> {
        let Self::HuggingFace { tokenizer, .. } = self else {
            return Vec::new();
        };
        const CANDIDATE_EOS_TOKENS: &[&str] = &[
            "</s>",
            "<|endoftext|>",
            "<|im_end|>",
            "<|eot_id|>",
            "<eos>",
            "<end_of_turn>",
            "<｜end▁of▁sentence｜>",
        ];
        CANDIDATE_EOS_TOKENS
            .iter()
            .filter_map(|tok| tokenizer.token_to_id(tok))
            .collect()
    }

    /// Builds a packed vocabulary bitmask (`apply_vocab_bitmask.o` ABI) for `constraint`.
    /// Assumes generation starts outside `<think>`; prefer [`Self::build_initial_vocab_bitmask_with_thinking`]
    /// when a rendered chat template already opens an unclosed `<think>` tag (Bug #8).
    pub fn build_initial_vocab_bitmask(
        &self,
        vocab_size: u32,
        constraint: StructuredOutputConstraint,
        eos_ids: &[u32],
        allow_thinking_prefix: bool,
    ) -> VocabBitmaskMetadata {
        self.build_initial_vocab_bitmask_with_thinking(
            vocab_size,
            constraint,
            eos_ids,
            allow_thinking_prefix,
            false,
        )
    }

    /// Builds a per-step initial vocabulary bitmask (`apply_vocab_bitmask.o` ABI) that respects
    /// `<think>...</think>` state (`starts_in_thinking = true` when the rendered prompt ends with
    /// an unclosed `<think>` tag, as in GLM-5.3-Flash and Qwen4 always-thinking templates; Bug #8).
    /// When `starts_in_thinking` is true, reasoning prose and `</think>` stay permitted and
    /// `defer_until_think_close` is set to `true` so `<think>` is never clamped with `<tool_call>`.
    pub fn build_initial_vocab_bitmask_with_thinking(
        &self,
        vocab_size: u32,
        constraint: StructuredOutputConstraint,
        eos_ids: &[u32],
        allow_thinking_prefix: bool,
        starts_in_thinking: bool,
    ) -> VocabBitmaskMetadata {
        match self {
            Self::HuggingFace { tokenizer, .. } => {
                let loaded_vocab = tokenizer.get_vocab_size(true).min(vocab_size as usize) as u32;
                let mut bm = match &constraint {
                    StructuredOutputConstraint::StrictToolCall { forced_name, .. } => {
                        let fsm = ToolCallConstraintFsm::new(
                            allow_thinking_prefix,
                            starts_in_thinking,
                            forced_name.clone(),
                        );
                        VocabBitmaskMetadata::from_tool_fsm_scan(
                            loaded_vocab,
                            constraint,
                            &fsm,
                            eos_ids,
                            |id| tokenizer.decode(&[id], false).ok().filter(|s| !s.is_empty()),
                        )
                    }
                    StructuredOutputConstraint::JsonObject
                    | StructuredOutputConstraint::JsonSchema { .. } => {
                        let grammar = JsonGrammarState::for_json_object_in_thinking(
                            allow_thinking_prefix,
                            starts_in_thinking,
                        );
                        VocabBitmaskMetadata::from_grammar_scan(
                            loaded_vocab,
                            constraint,
                            &grammar,
                            eos_ids,
                            |id| tokenizer.decode(&[id], false).ok().filter(|s| !s.is_empty()),
                        )
                    }
                };
                // Preserve exact model `active_cols = vocab_size` while keeping unmapped tail bits 0.
                let full_words = vocab_size.div_ceil(32) as usize;
                if bm.words.len() < full_words {
                    bm.words.resize(full_words, 0u32);
                }
                bm.active_cols = vocab_size;
                bm.mask_words = full_words as u32;
                bm
            }
            Self::DeterministicFallback { .. } => {
                VocabBitmaskMetadata::all_allowed(vocab_size, constraint)
                    .with_defer_until_think_close(starts_in_thinking || allow_thinking_prefix)
            }
        }
    }
}

/// Per-request stateful token decoder preserving incomplete multi-byte UTF-8 across steps (`P0-4`).
pub enum RequestStreamDecoder {
    Incremental(TokenizerDecoder),
    Accumulating {
        tokenizer: Arc<Tokenizer>,
        ids: Vec<u32>,
        emitted: String,
    },
}

impl RequestStreamDecoder {
    /// Zero-trace single-token streaming decode hot path (`R57-14`).
    pub fn push_text_only(&mut self, token_id: u32) -> Result<String, String> {
        match self {
            Self::Incremental(dec) => dec
                .push_text_only(token_id)
                .map_err(|e| format!("tokenizer decode error: {e}")),
            Self::Accumulating { .. } => self.push(&[token_id], 0),
        }
    }

    pub fn push(&mut self, ids: &[u32], _token_start: u32) -> Result<String, String> {
        match self {
            Self::Incremental(dec) => dec
                .push_text_slice_only(ids)
                .map_err(|e| format!("tokenizer decode error: {e}")),
            Self::Accumulating {
                tokenizer,
                ids: acc,
                emitted,
            } => {
                acc.extend_from_slice(ids);
                let full = tokenizer
                    .decode(acc, false)
                    .map_err(|e| format!("tokenizer decode error: {e}"))?;
                // Hold back trailing Unicode replacement char produced by incomplete UTF-8 byte runs.
                let safe_end = full.trim_end_matches('\u{FFFD}').len();
                let safe = &full[..safe_end];
                let out = if let Some(delta) = safe.strip_prefix(emitted.as_str()) {
                    let s = delta.to_owned();
                    emitted.push_str(&s);
                    s
                } else {
                    String::new()
                };
                // Keep a bounded sliding anchor window once UTF-8 completes so decode stays O(N)
                // instead of O(N^2) across long 16K+ token replies ([B-P1-5]).
                const ACCUM_COMPACT_THRESHOLD: usize = 64;
                const ACCUM_ANCHOR_TOKENS: usize = 16;
                if safe_end == full.len() && acc.len() > ACCUM_COMPACT_THRESHOLD {
                    let drop_n = acc.len() - ACCUM_ANCHOR_TOKENS;
                    acc.drain(..drop_n);
                    *emitted = tokenizer
                        .decode(acc, false)
                        .map_err(|e| format!("tokenizer decode error: {e}"))?;
                }
                Ok(out)
            }
        }
    }

    pub fn finish(&mut self) -> Result<String, String> {
        match self {
            Self::Incremental(dec) => dec
                .finish_text_only()
                .map_err(|e| format!("tokenizer finish error: {e}")),
            Self::Accumulating {
                tokenizer,
                ids,
                emitted,
            } => {
                let full = tokenizer
                    .decode(ids, false)
                    .map_err(|e| format!("tokenizer finish error: {e}"))?;
                let tail = full
                    .strip_prefix(emitted.as_str())
                    .unwrap_or_default()
                    .to_owned();
                ids.clear();
                emitted.clear();
                Ok(tail)
            }
        }
    }
}

/// Resolves canonical `eos_token_ids` for a model spec, merging:
/// 1) Explicit `cfg.eos_token_ids`
/// 2) `spec.eos_token_ids` (single source of truth from `models/*.json` `architecture.eos_token_ids`, `P0-8`)
/// 3) `spec.diffusion` EOS IDs (when present)
/// 4) Optional `<model_dir>/config.json` `eos_token_id`
/// 5) Standard EOS special tokens probed from a loaded HF `tokenizer.json`.
pub fn resolve_eos_token_ids(
    cfg: &ServerConfig,
    spec: &ModelSpec,
    tokenizer: &PromptTokenizer,
) -> Vec<u32> {
    let mut ids = BTreeSet::new();
    for &id in &cfg.eos_token_ids {
        ids.insert(id);
    }
    let use_qwen4_canonical_eos = is_qwen4_spec(spec)
        && (spec.eos_token_ids.is_empty()
            || spec
                .eos_token_ids
                .iter()
                .all(|id| STALE_QWEN23_EOS_TOKEN_IDS.contains(id)));
    if use_qwen4_canonical_eos {
        // Replace missing or stale Qwen2/3 [151645, 151643] with canonical Qwen4 [248046, 248044].
        ids.extend(QWEN4_CANONICAL_EOS_TOKEN_IDS);
    } else {
        ids.extend(spec.eos_token_ids.iter().copied());
    }
    if let Some(diff) = &spec.diffusion {
        for eos in diff.all_eos_token_ids() {
            ids.insert(eos);
        }
    }

    // Optional `<model_dir>/config.json` `eos_token_id` (single integer or array of integers).
    if let Some(dir) = &cfg.model_dir {
        let config_path = Path::new(dir).join("config.json");
        if let Ok(raw) = std::fs::read_to_string(config_path)
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
            && let Some(eos_val) = val.get("eos_token_id")
        {
            match eos_val {
                Value::Number(n) => {
                    if let Some(u) = n.as_u64().and_then(|v| u32::try_from(v).ok()) {
                        ids.insert(u);
                    }
                }
                Value::Array(arr) => {
                    for elem in arr {
                        if let Some(u) = elem.as_u64().and_then(|v| u32::try_from(v).ok()) {
                            ids.insert(u);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for id in tokenizer.probe_eos_token_ids() {
        ids.insert(id);
    }

    ids.into_iter().collect()
}

/// Computes effective `max_output_tokens`: defaults to `default_max_output_tokens` (4096)
/// and caps strictly at the model's remaining context budget (`max_context_tokens - input_tokens`),
/// removing the old hardcoded 256-token ceiling.
pub fn resolve_max_output_tokens(
    requested: Option<usize>,
    default_max_output_tokens: usize,
    max_context_tokens: u32,
    input_tokens: usize,
) -> usize {
    let ctx_cap = (max_context_tokens as usize)
        .saturating_sub(input_tokens)
        .max(1);
    let effective_default = default_max_output_tokens.max(1).min(ctx_cap);
    requested.unwrap_or(effective_default).clamp(1, ctx_cap)
}

/// Live atomic telemetry shared between the Banz F1 engine worker, `/metrics`, and `/v1/engine/status`.
#[derive(Debug)]
pub struct EngineTelemetry {
    pub model_id: String,
    pub family: String,
    pub world_size: u32,
    pub decode_loop: &'static str,
    pub has_engram: bool,
    pub engram_layout_kind: &'static str,
    pub prefix_prefill_skip_enabled: bool,
    pub has_diffusion: bool,
    pub dry_run_cpu_only: bool,
    pub tokenizer_mode: &'static str,
    pub max_context_tokens: u32,
    pub default_max_output_tokens: usize,
    pub eos_token_ids: Vec<u32>,
    pub dp_replicas: usize,
    pub dual_step_ab_enabled: bool,
    pub dual_step_ab_planned: bool,
    pub decode_interleave_budget: DecodeInterleaveBudget,
    pub mtp_cutoff_summary: MtpCutoffSummary,
    pub reasoning_policy: ReasoningPolicy,
    pub levers: Arc<SpeedLevers>,
    pub prompt_lookup_enabled: bool,
    pub requests_completed: AtomicU64,
    pub steps_executed: AtomicU64,
    pub total_rows_executed: AtomicU64,
    pub fast_ar_shm_steps: AtomicU64,
    pub rmw_sram_moe_steps: AtomicU64,
    pub engram_pdma_transfers: AtomicU64,
    pub engram_pdma_bytes: AtomicU64,
    pub diffusion_blocks_committed: AtomicU64,
    pub diffusion_denoise_steps: AtomicU64,
    pub prefix_cache_lookups: AtomicU64,
    pub prefix_cache_hits: AtomicU64,
    pub prefix_cache_misses: AtomicU64,
    pub prefix_cache_matched_tokens: AtomicU64,
    pub prefix_cache_prompt_tokens_total: AtomicU64,
    pub observed_prefill_us_total: AtomicU64,
    pub observed_prefill_tokens_total: AtomicU64,
    pub prefix_cache_entries: AtomicU64,
    pub prefix_cache_supersedes: AtomicU64,
    pub last_draft_k: AtomicU32,
    pub last_accepted_drafts_bits: AtomicU64,
    pub last_step_ms_bits: AtomicU64,
    pub last_resolved_max_output_tokens: AtomicU64,
    pub stop_string_halts: AtomicU64,
    pub eos_token_halts: AtomicU64,
    pub dp_healthy_replicas: AtomicU64,
    pub dp_routed_requests: AtomicU64,
    pub dp_prefix_affinity_hits: AtomicU64,
    pub dp_load_balanced_fallbacks: AtomicU64,
    pub dp_explicit_rank_routes: AtomicU64,
    pub prompt_lookup_lookups: AtomicU64,
    pub prompt_lookup_hits: AtomicU64,
    pub prompt_lookup_tokens_drafted: AtomicU64,
    pub backend_mode: &'static str,
    pub nanoflow_mixed_step_enabled: bool,
    pub adaptive_curve_k_enabled: bool,
    pub tp_tier_nominal_max_c: usize,
    pub tp_tier_burst_max_c: usize,
    pub host_kv_offload: HostKvOffloadCache,
    pub nvme_l2_store: Option<Arc<NvmePrefixL2Store>>,
    pub runner_bridge: Option<RunnerBridge>,
    pub min_free_hbm_bytes: u64,
    pub reported_free_hbm_bytes: AtomicU64,
    pub has_reported_free_hbm: AtomicBool,
    pub hbm_reserve_spills: AtomicU64,
    pub hbm_reserve_rejections: AtomicU64,
    pub max_repeat_window: usize,
    pub nan_guard_aborts: AtomicU64,
    pub repeat_loop_aborts: AtomicU64,
    pub bitmask_requests_total: AtomicU64,
    pub bitmask_words_emitted_total: AtomicU64,
    pub paged_kv_prefix_block_hits: AtomicU64,
    pub boot_check_state: AtomicU8,
    pub boot_check_detail: Mutex<Option<String>>,
    pub worker_alive: AtomicBool,
    pub radix_prefix: Arc<Mutex<RadixPrefixTree>>,
    pub prefill_budget_tokens: Option<usize>,
    pub idle_slot_offload_secs: u64,
    pub auto_profile_lookup: Option<Arc<AutoProfileLookup>>,
    pub last_auto_profile_k: AtomicU32,
    pub last_auto_profile_chunk: AtomicU64,
}

impl EngineTelemetry {
    /// Returns the current 1-token golden boot check status (`pending`, `pass`, or `fail`).
    pub fn boot_check(&self) -> BootCheckState {
        BootCheckState::from_u8(self.boot_check_state.load(Ordering::Acquire))
    }

    /// Updates the atomic boot check state and optional diagnostic message.
    pub fn set_boot_check(&self, state: BootCheckState, detail: Option<String>) {
        if let Ok(mut g) = self.boot_check_detail.lock() {
            *g = detail;
        }
        self.boot_check_state.store(state as u8, Ordering::Release);
    }

    pub fn boot_check_detail_text(&self) -> Option<String> {
        self.boot_check_detail.lock().ok().and_then(|g| g.clone())
    }

    /// Records the latest observed free HBM bytes on the active Gaudi 2 rank.
    pub fn set_reported_free_hbm_bytes(&self, bytes: u64) {
        self.reported_free_hbm_bytes.store(bytes, Ordering::Relaxed);
        self.has_reported_free_hbm.store(true, Ordering::Relaxed);
    }

    /// Records one prefix/radix KV cache lookup along with its matched token count.
    pub fn record_prefix_cache_lookup(&self, prompt_tokens: usize, matched_tokens: usize) {
        self.prefix_cache_lookups.fetch_add(1, Ordering::Relaxed);
        self.prefix_cache_prompt_tokens_total
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        if matched_tokens > 0 {
            self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
            self.prefix_cache_matched_tokens
                .fetch_add(matched_tokens as u64, Ordering::Relaxed);
        } else {
            self.prefix_cache_misses.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records speculative/decode step metrics emitted by the runner (`draft_k`, `accepted_drafts`, `step_ms`).
    pub fn record_spec_step_stats(
        &self,
        draft_k: Option<u32>,
        accepted_drafts: Option<f64>,
        step_ms: Option<f64>,
    ) {
        if let Some(dk) = draft_k {
            self.last_draft_k.store(dk, Ordering::Relaxed);
        }
        if let Some(acc) = accepted_drafts
            && acc.is_finite()
            && acc >= 0.0
        {
            self.last_accepted_drafts_bits
                .store(acc.to_bits(), Ordering::Relaxed);
        }
        if let Some(ms) = step_ms
            && ms.is_finite()
            && ms > 0.0
        {
            self.last_step_ms_bits
                .store(ms.to_bits(), Ordering::Relaxed);
        }
    }

    pub fn last_accepted_drafts(&self) -> Option<f64> {
        let v = f64::from_bits(self.last_accepted_drafts_bits.load(Ordering::Relaxed));
        v.is_finite().then_some(v)
    }

    pub fn last_step_ms(&self) -> Option<f64> {
        let v = f64::from_bits(self.last_step_ms_bits.load(Ordering::Relaxed));
        v.is_finite().then_some(v)
    }

    /// Records measured cold/uncached prefill time (`ttft_ms`) for honest TTFT-saved estimates.
    pub fn record_prefill_observation(&self, uncached_tokens: usize, ttft_ms: f64) {
        if uncached_tokens == 0 || !ttft_ms.is_finite() || ttft_ms <= 0.0 {
            return;
        }
        let us = (ttft_ms * 1_000.0).round() as u64;
        if us > 0 {
            self.observed_prefill_us_total
                .fetch_add(us, Ordering::Relaxed);
            self.observed_prefill_tokens_total
                .fetch_add(uncached_tokens as u64, Ordering::Relaxed);
        }
    }

    /// Returns a point-in-time snapshot of prefix/radix KV cache hit and TTFT-savings stats.
    pub fn prefix_cache_snapshot(&self) -> PrefixCacheTelemetry {
        const DEFAULT_PREFILL_MS_PER_TOK: f64 = 1.0; // Conservative 1,000 tok/s fallback baseline.
        let lookups = self.prefix_cache_lookups.load(Ordering::Relaxed);
        let hits = self.prefix_cache_hits.load(Ordering::Relaxed);
        let misses = self.prefix_cache_misses.load(Ordering::Relaxed);
        let matched_tokens = self.prefix_cache_matched_tokens.load(Ordering::Relaxed);
        let prompt_tokens_total = self.prefix_cache_prompt_tokens_total.load(Ordering::Relaxed);
        let obs_us = self.observed_prefill_us_total.load(Ordering::Relaxed);
        let obs_toks = self.observed_prefill_tokens_total.load(Ordering::Relaxed);
        let (rate_ms_per_tok, ttft_estimate_source) = if obs_us > 0 && obs_toks > 0 {
            ((obs_us as f64 / 1_000.0) / (obs_toks as f64), "observed_prefill")
        } else {
            (DEFAULT_PREFILL_MS_PER_TOK, "baseline_1000_tok_s")
        };
        let hit_rate = if lookups == 0 {
            0.0
        } else {
            (hits as f64) / (lookups as f64)
        };
        let token_hit_rate = if prompt_tokens_total == 0 {
            0.0
        } else {
            ((matched_tokens as f64) / (prompt_tokens_total as f64)).clamp(0.0, 1.0)
        };
        PrefixCacheTelemetry {
            entries: self.prefix_cache_entries.load(Ordering::Relaxed),
            lookups,
            hits,
            misses,
            supersedes: self.prefix_cache_supersedes.load(Ordering::Relaxed),
            matched_tokens,
            prompt_tokens_total,
            hit_rate,
            token_hit_rate,
            estimated_ttft_saved_ms: (matched_tokens as f64) * rate_ms_per_tok,
            ttft_estimate_source,
        }
    }

    /// Returns the concurrency-aware adaptive speculative depth ladder for this model and TP tier.
    pub fn adaptive_spec_status(&self) -> AdaptiveSpecStatus {
        let model_kind = SpecModelKind::from_model_id(&self.model_id);
        let d1 = select_adaptive_spec_for_levers(1, self.world_size, model_kind, &self.levers);
        let d4 = select_adaptive_spec_for_levers(4, self.world_size, model_kind, &self.levers);
        let d8 = select_adaptive_spec_for_levers(8, self.world_size, model_kind, &self.levers);
        let d12 = select_adaptive_spec_for_levers(12, self.world_size, model_kind, &self.levers);
        let d16 = select_adaptive_spec_for_levers(16, self.world_size, model_kind, &self.levers);
        AdaptiveSpecStatus {
            enabled: self.levers.adaptive_spec_depth,
            model_kind: model_kind.as_str(),
            preferred_drafter: d1.preferred_drafter.as_str(),
            tp_size: self.world_size,
            block_size_b1: d1.block_size,
            block_size_b4: d4.block_size,
            block_size_b8: d8.block_size,
            block_size_b12: d12.block_size,
            block_size_b16: d16.block_size,
        }
    }

    /// Returns the latest observed free HBM bytes (from direct report or `RunnerBridge` stats).
    pub fn current_free_hbm_bytes(&self) -> Option<u64> {
        if let Some(ref rb) = self.runner_bridge
            && let Some(b) = rb.last_free_hbm_bytes()
        {
            self.set_reported_free_hbm_bytes(b);
            return Some(b);
        }
        if self.has_reported_free_hbm.load(Ordering::Relaxed) {
            Some(self.reported_free_hbm_bytes.load(Ordering::Relaxed))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        spec: &ModelSpec,
        world_size: u32,
        dry_run_cpu_only: bool,
        tokenizer_mode: &'static str,
        default_max_output_tokens: usize,
        eos_token_ids: Vec<u32>,
        dp_replicas: usize,
        engram_layout_kind: &'static str,
        prefix_prefill_skip_enabled: bool,
        dual_step_ab_enabled: bool,
        dual_step_ab_planned: bool,
        decode_interleave_budget: DecodeInterleaveBudget,
        mtp_cutoff_summary: MtpCutoffSummary,
        reasoning_policy: ReasoningPolicy,
        levers: Arc<SpeedLevers>,
        prompt_lookup_enabled: bool,
        backend_mode: &'static str,
        tp_tier_nominal_max_c: usize,
        tp_tier_burst_max_c: usize,
        host_kv_offload: HostKvOffloadCache,
        runner_bridge: Option<RunnerBridge>,
        min_free_hbm_bytes: u64,
        max_repeat_window: usize,
        initial_boot_check: BootCheckState,
    ) -> Self {
        let decode_loop = match spec.decode_loop {
            DecodeLoopMode::Autoregressive => "autoregressive",
            DecodeLoopMode::Speculative { .. } => "speculative",
            DecodeLoopMode::BlockDiffusion => "block_diffusion",
        };
        let dp = dp_replicas.max(1);
        let nanoflow_mixed_step_enabled = levers.nanoflow_mixed_step;
        let adaptive_curve_k_enabled = levers.adaptive_curve_k;
        Self {
            model_id: spec.model_id.clone(),
            family: spec.family.clone(),
            world_size,
            decode_loop,
            has_engram: spec.engram.is_some(),
            engram_layout_kind,
            prefix_prefill_skip_enabled,
            has_diffusion: spec.diffusion.is_some(),
            dry_run_cpu_only,
            tokenizer_mode,
            max_context_tokens: spec.max_context_tokens,
            default_max_output_tokens,
            eos_token_ids,
            dp_replicas: dp,
            dual_step_ab_enabled,
            dual_step_ab_planned,
            decode_interleave_budget,
            mtp_cutoff_summary,
            reasoning_policy,
            levers,
            prompt_lookup_enabled,
            requests_completed: AtomicU64::new(0),
            steps_executed: AtomicU64::new(0),
            total_rows_executed: AtomicU64::new(0),
            fast_ar_shm_steps: AtomicU64::new(0),
            rmw_sram_moe_steps: AtomicU64::new(0),
            engram_pdma_transfers: AtomicU64::new(0),
            engram_pdma_bytes: AtomicU64::new(0),
            diffusion_blocks_committed: AtomicU64::new(0),
            diffusion_denoise_steps: AtomicU64::new(0),
            prefix_cache_lookups: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_misses: AtomicU64::new(0),
            prefix_cache_matched_tokens: AtomicU64::new(0),
            prefix_cache_prompt_tokens_total: AtomicU64::new(0),
            observed_prefill_us_total: AtomicU64::new(0),
            observed_prefill_tokens_total: AtomicU64::new(0),
            prefix_cache_entries: AtomicU64::new(0),
            prefix_cache_supersedes: AtomicU64::new(0),
            last_draft_k: AtomicU32::new(0),
            last_accepted_drafts_bits: AtomicU64::new(f64::NAN.to_bits()),
            last_step_ms_bits: AtomicU64::new(f64::NAN.to_bits()),
            last_resolved_max_output_tokens: AtomicU64::new(default_max_output_tokens as u64),
            stop_string_halts: AtomicU64::new(0),
            eos_token_halts: AtomicU64::new(0),
            dp_healthy_replicas: AtomicU64::new(dp as u64),
            dp_routed_requests: AtomicU64::new(0),
            dp_prefix_affinity_hits: AtomicU64::new(0),
            dp_load_balanced_fallbacks: AtomicU64::new(0),
            dp_explicit_rank_routes: AtomicU64::new(0),
            prompt_lookup_lookups: AtomicU64::new(0),
            prompt_lookup_hits: AtomicU64::new(0),
            prompt_lookup_tokens_drafted: AtomicU64::new(0),
            backend_mode,
            nanoflow_mixed_step_enabled,
            adaptive_curve_k_enabled,
            tp_tier_nominal_max_c,
            tp_tier_burst_max_c,
            host_kv_offload,
            nvme_l2_store: None,
            runner_bridge,
            min_free_hbm_bytes,
            reported_free_hbm_bytes: AtomicU64::new(0),
            has_reported_free_hbm: AtomicBool::new(false),
            hbm_reserve_spills: AtomicU64::new(0),
            hbm_reserve_rejections: AtomicU64::new(0),
            max_repeat_window,
            nan_guard_aborts: AtomicU64::new(0),
            repeat_loop_aborts: AtomicU64::new(0),
            bitmask_requests_total: AtomicU64::new(0),
            bitmask_words_emitted_total: AtomicU64::new(0),
            paged_kv_prefix_block_hits: AtomicU64::new(0),
            boot_check_state: AtomicU8::new(initial_boot_check as u8),
            boot_check_detail: Mutex::new(None),
            worker_alive: AtomicBool::new(true),
            radix_prefix: Arc::new(Mutex::new(RadixPrefixTree::default())),
            prefill_budget_tokens: None,
            idle_slot_offload_secs: 0,
            auto_profile_lookup: None,
            last_auto_profile_k: AtomicU32::new(0),
            last_auto_profile_chunk: AtomicU64::new(0),
        }
    }

    fn encode_prometheus_snapshot(&self) -> Vec<u8> {
        let labels = vec![
            LabelPair {
                name: "model_name".into(),
                value: self.model_id.clone(),
            },
            LabelPair {
                name: "tp_world_size".into(),
                value: self.world_size.to_string(),
            },
            LabelPair {
                name: "decode_loop".into(),
                value: self.decode_loop.into(),
            },
        ];

        let counter = |name: &str, help: &str, val: u64| MetricFamily {
            name: name.into(),
            help: help.into(),
            r#type: ProtoMetricType::Counter as i32,
            metric: vec![Metric {
                label: labels.clone(),
                counter: Some(Counter {
                    value: val as f64,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let gauge = |name: &str, help: &str, val: u64| MetricFamily {
            name: name.into(),
            help: help.into(),
            r#type: ProtoMetricType::Gauge as i32,
            metric: vec![Metric {
                label: labels.clone(),
                gauge: Some(Gauge { value: val as f64 }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let gauge_f64 = |name: &str, help: &str, val: f64| MetricFamily {
            name: name.into(),
            help: help.into(),
            r#type: ProtoMetricType::Gauge as i32,
            metric: vec![Metric {
                label: labels.clone(),
                gauge: Some(Gauge { value: val }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let pc_snap = self.prefix_cache_snapshot();

        let mut families = vec![
            counter(
                "banz_requests_completed_total",
                "Completed generation requests processed by Banz F1 Engine.",
                self.requests_completed.load(Ordering::Relaxed),
            ),
            counter(
                "banz_steps_executed_total",
                "Direct-SCAL steps submitted to libbanz_f1.",
                self.steps_executed.load(Ordering::Relaxed),
            ),
            counter(
                "banz_rows_executed_total",
                "Total MME/TPC token rows executed across steps.",
                self.total_rows_executed.load(Ordering::Relaxed),
            ),
            counter(
                "banz_engram_pdma_transfers_total",
                "Coalesced Host-RAM Engram async PDMA transfers planned.",
                self.engram_pdma_transfers.load(Ordering::Relaxed),
            ),
            counter(
                "banz_engram_pdma_bytes_total",
                "Total Engram conditional-memory bytes planned over SCAL_PDMA_TX_DATA_GROUP.",
                self.engram_pdma_bytes.load(Ordering::Relaxed),
            ),
            counter(
                "banz_diffusion_blocks_committed_total",
                "Block-Diffusion blocks atomically committed to causal KV.",
                self.diffusion_blocks_committed.load(Ordering::Relaxed),
            ),
            counter(
                "banz_diffusion_denoise_steps_total",
                "Block-Diffusion denoising passes executed.",
                self.diffusion_denoise_steps.load(Ordering::Relaxed),
            ),
            counter(
                "banz_stop_string_halts_total",
                "Generations terminated cleanly by StopHoldbackFilter stop-string match.",
                self.stop_string_halts.load(Ordering::Relaxed),
            ),
            counter(
                "banz_eos_token_halts_total",
                "Generations terminated cleanly by model eos_token_ids match.",
                self.eos_token_halts.load(Ordering::Relaxed),
            ),
            counter(
                "banz_dp_prefix_affinity_hits_total",
                "Requests routed to warm DP replicas by DpPrefixRouter prefix affinity.",
                self.dp_prefix_affinity_hits.load(Ordering::Relaxed),
            ),
            gauge(
                "banz_active_draft_k",
                "Most recent CurveK/scheduler speculative draft width K.",
                u64::from(self.last_draft_k.load(Ordering::Relaxed)),
            ),
            gauge_f64(
                "banz_last_accepted_drafts",
                "Most recent mean accepted draft tokens per verify step reported by the runner.",
                self.last_accepted_drafts().unwrap_or(0.0),
            ),
            gauge_f64(
                "banz_last_step_ms",
                "Most recent decode/verify step latency (ms) reported by the runner.",
                self.last_step_ms().unwrap_or(0.0),
            ),
            counter(
                "banz_runner_checkpoint_evictions_total",
                "Proactive runner checkpoint_evicted LRU notifications processed to prune radix_prefix.",
                self.runner_bridge
                    .as_ref()
                    .map_or(0, |b| b.snapshot().runner_checkpoint_evictions),
            ),
            gauge(
                "banz_prefix_cache_entries",
                "Active 128-token joint KV+recurrent radix prefix entries.",
                self.prefix_cache_entries.load(Ordering::Relaxed),
            ),
            counter(
                "banz_prefix_cache_lookups_total",
                "Total prefix/radix KV cache lookups evaluated across requests.",
                pc_snap.lookups,
            ),
            counter(
                "banz_prefix_cache_hits_total",
                "Total prefix/radix KV cache lookups matching >= 128 exact tokens.",
                pc_snap.hits,
            ),
            counter(
                "banz_prefix_cache_matched_tokens_total",
                "Cumulative exact matched prefix KV tokens across all requests.",
                pc_snap.matched_tokens,
            ),
            gauge_f64(
                "banz_prefix_cache_hit_rate",
                "Cumulative prefix/radix KV cache request hit rate in [0.0, 1.0].",
                pc_snap.hit_rate,
            ),
            gauge_f64(
                "banz_prefix_cache_estimated_ttft_saved_ms",
                "Estimated cumulative prefill TTFT saved (ms) from matched radix/prefix KV tokens.",
                pc_snap.estimated_ttft_saved_ms,
            ),
            counter(
                "banz_host_kv_offload_hits_total",
                "Host-RAM KV + recurrent state LRU offload cache hits.",
                self.host_kv_offload.snapshot().hits,
            ),
            counter(
                "banz_host_kv_offload_misses_total",
                "Host-RAM KV + recurrent state LRU offload cache misses.",
                self.host_kv_offload.snapshot().misses,
            ),
            counter(
                "banz_host_kv_offload_evictions_total",
                "Host-RAM KV + recurrent state LRU offload cache evictions.",
                self.host_kv_offload.snapshot().evictions,
            ),
            gauge(
                "banz_host_kv_offload_used_bytes",
                "Current bytes resident in host-RAM KV + recurrent state LRU cache.",
                self.host_kv_offload.snapshot().used_bytes,
            ),
            gauge(
                "banz_host_kv_offload_budget_bytes",
                "Configured byte budget for host-RAM KV + recurrent state LRU cache.",
                self.host_kv_offload.snapshot().budget_bytes,
            ),
            gauge(
                "banz_host_kv_offload_entries",
                "Current entry count in host-RAM KV + recurrent state LRU cache.",
                self.host_kv_offload.snapshot().entry_count,
            ),
            counter(
                "banz_vocab_bitmask_requests_total",
                "Requests armed with apply_vocab_bitmask structured-output/tool-call constraints.",
                self.bitmask_requests_total.load(Ordering::Relaxed),
            ),
            counter(
                "banz_hbm_reserve_spills_total",
                "Warm HBM KV prefix blocks spilled to host RAM to protect the free-HBM reserve.",
                self.hbm_reserve_spills.load(Ordering::Relaxed),
            ),
            counter(
                "banz_hbm_reserve_rejections_total",
                "Requests rejected because free HBM remained below --min-free-hbm-gib after spill.",
                self.hbm_reserve_rejections.load(Ordering::Relaxed),
            ),
            counter(
                "banz_nan_guard_aborts_total",
                "Streaming decodes aborted by TokenStreamGuard on NaN/Inf score or invalid token ID.",
                self.nan_guard_aborts.load(Ordering::Relaxed),
            ),
            counter(
                "banz_repeat_loop_aborts_total",
                "Streaming decodes aborted by TokenStreamGuard on infinite repetition loop.",
                self.repeat_loop_aborts.load(Ordering::Relaxed),
            ),
        ];
        if let Some(ref nvme) = self.nvme_l2_store
            && nvme.is_enabled()
        {
            let nvme_snap = nvme.snapshot();
            families.extend([
                counter(
                    "banz_nvme_l2_hits_total",
                    "NVMe L2 persistent prefix block cache hits (verified magic, fingerprint, and CRC32).",
                    nvme_snap.hits,
                ),
                counter(
                    "banz_nvme_l2_misses_total",
                    "NVMe L2 persistent prefix block cache misses (including corrupt or fingerprint rejections).",
                    nvme_snap.misses,
                ),
                counter(
                    "banz_nvme_l2_writes_total",
                    "NVMe L2 persistent prefix block cache atomic writes.",
                    nvme_snap.writes,
                ),
                gauge(
                    "banz_nvme_l2_bytes",
                    "Current bytes stored on disk in NVMe L2 persistent prefix block cache.",
                    nvme_snap.used_bytes,
                ),
                gauge(
                    "banz_nvme_l2_max_bytes",
                    "Configured byte budget for NVMe L2 persistent prefix block cache.",
                    nvme_snap.max_bytes,
                ),
                gauge(
                    "banz_nvme_l2_entries",
                    "Current entry count in NVMe L2 persistent prefix block cache.",
                    nvme_snap.entry_count,
                ),
                counter(
                    "banz_nvme_l2_evictions_total",
                    "NVMe L2 persistent prefix block cache LRU evictions.",
                    nvme_snap.evictions,
                ),
                counter(
                    "banz_nvme_l2_corrupt_rejections_total",
                    "NVMe L2 persistent prefix blocks rejected on corrupt framing or CRC32 mismatch.",
                    nvme_snap.corrupt_rejections,
                ),
            ]);
        }
        encode_metrics(&families)
    }
}

/// Prefix/radix KV cache hit & estimated TTFT-savings telemetry nested in `EngineStatusResponse`.
#[derive(Debug, Clone, Serialize)]
pub struct PrefixCacheTelemetry {
    pub entries: u64,
    pub lookups: u64,
    pub hits: u64,
    pub misses: u64,
    pub supersedes: u64,
    pub matched_tokens: u64,
    pub prompt_tokens_total: u64,
    pub hit_rate: f64,
    pub token_hit_rate: f64,
    pub estimated_ttft_saved_ms: f64,
    pub ttft_estimate_source: &'static str,
}

/// Concurrency-aware adaptive speculative draft block-size summary (`b=8 -> 4 -> 2 -> 0`).
#[derive(Debug, Clone, Serialize)]
pub struct AdaptiveSpecStatus {
    pub enabled: bool,
    pub model_kind: &'static str,
    pub preferred_drafter: &'static str,
    pub tp_size: u32,
    pub block_size_b1: usize,
    pub block_size_b4: usize,
    pub block_size_b8: usize,
    pub block_size_b12: usize,
    pub block_size_b16: usize,
}

/// DP prefix-router telemetry nested inside `EngineStatusResponse`.
#[derive(Debug, Clone, Serialize)]
pub struct DpRouterStatus {
    pub dp_replicas: usize,
    pub healthy_replicas: u64,
    pub total_routed: u64,
    pub prefix_affinity_hits: u64,
    pub load_balanced_fallbacks: u64,
    pub explicit_dp_rank_routes: u64,
}

/// JSON response payload for `GET /v1/engine/status`.
#[derive(Debug, Clone, Serialize)]
pub struct EngineStatusResponse {
    pub status: &'static str,
    pub engine_version: String,
    pub model_id: String,
    pub family: String,
    pub world_size: u32,
    pub decode_loop: &'static str,
    pub has_engram: bool,
    pub has_diffusion: bool,
    pub dry_run_cpu_only: bool,
    pub tokenizer_mode: &'static str,
    pub max_context_tokens: u32,
    pub default_max_output_tokens: usize,
    pub last_resolved_max_output_tokens: u64,
    pub eos_token_ids: Vec<u32>,
    pub requests_completed: u64,
    pub steps_executed: u64,
    pub total_rows_executed: u64,
    pub fast_ar_shm_steps: u64,
    pub rmw_sram_moe_steps: u64,
    pub engram_pdma_transfers: u64,
    pub engram_pdma_bytes: u64,
    pub diffusion_blocks_committed: u64,
    pub diffusion_denoise_steps: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_entries: u64,
    pub prefix_cache_supersedes: u64,
    pub last_draft_k: u32,
    pub last_accepted_drafts: Option<f64>,
    pub last_step_ms: Option<f64>,
    pub stop_string_halts: u64,
    pub eos_token_halts: u64,
    pub dp_router: DpRouterStatus,
    /// Pre-baked Gaudi 2 MME-ridge prefill chunk sweet spots (`[64, 128, 256, 512, 1024, 1536, 2048]`).
    pub prefill_ridge_buckets: Vec<usize>,
    /// Canonical KV prefix-cache block reuse grain in tokens (`128`).
    pub prefix_block_grain_tokens: usize,
    /// Canonical recurrent STATE checkpoint grain in tokens (`4096`, `P1-18`).
    pub state_checkpoint_grain_tokens: usize,
    /// Whether NanoFlow Dual-Step A/B micro-batch execution is currently wired live (`false` until live dual-stream lands, `P1-15`).
    pub dual_step_ab_enabled: bool,
    /// Whether NanoFlow Dual-Step A/B micro-batch overlap is planned (`true`).
    pub dual_step_ab_planned: bool,
    /// Explicit decode-interleave prefill budget (`512` with active decode, `2048` idle).
    pub decode_interleave_budget: DecodeInterleaveBudget,
    /// Active host-DDR conditional memory layout kind (`"none"`, `"uniform_engram"`, or `"ple_prime"`).
    pub engram_layout_kind: &'static str,
    /// Whether execution-time prefix-cache prefill skip is enabled (`false` until per-request owned KV blocks exist).
    pub prefix_prefill_skip_enabled: bool,
    /// Per-model MTP concurrency auto-cutoff ladder summary.
    pub mtp_cutoff_table: MtpCutoffSummary,
    /// Active thinking-always & reasoning-effort policy.
    pub reasoning_policy: ReasoningPolicy,
    /// Total registered Intel Gaudi 2 speed levers (`76`).
    pub active_levers_count: usize,
    /// Count of speed levers overridden from built-in defaults across model_spec/env/cli layers.
    pub overridden_levers_count: usize,
    /// Resolved `drafter_mode` speed lever value (`off|mtp|dflash2|dspine2|dfly2|prompt_lookup`).
    pub active_drafter_mode: &'static str,
    /// Whether the host-side zero-weight `PromptLookupDrafter` (`GE_DRAFTER_PROMPT_LOOKUP = 6`) is active.
    pub prompt_lookup_enabled: bool,
    /// Cumulative `PromptLookupDrafter` suffix lookup hits.
    pub prompt_lookup_hits: u64,
    /// Cumulative candidate draft tokens produced by `PromptLookupDrafter`.
    pub prompt_lookup_tokens_drafted: u64,
    /// Resolved execution backend (`"ffi"` or `"runner"`).
    pub backend_mode: &'static str,
    /// 1-token golden boot check state (`"pending"`, `"pass"`, or `"fail"`).
    pub boot_check: &'static str,
    /// Whether `nanoflow_mixed_step` chunked prefill + decode mixing is enabled.
    pub nanoflow_mixed_step_enabled: bool,
    /// Whether online `adaptive_curve_k` EWMA draft width selection is enabled.
    pub adaptive_curve_k_enabled: bool,
    /// Locked TP-tier nominal and burst concurrency ceilings.
    pub tp_tier_nominal_max_c: usize,
    pub tp_tier_burst_max_c: usize,
    /// Host-RAM KV + recurrent state LRU offload cache metrics snapshot.
    pub host_kv_offload: HostKvOffloadSnapshot,
    /// NVMe L2 persistent prefix block store telemetry snapshot when active (`--prefix-disk-dir`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvme_l2: Option<NvmePrefixL2Snapshot>,
    /// Persistent `--serve-stdio` runner bridge metrics snapshot when active.
    pub runner_bridge: Option<RunnerBridgeSnapshot>,
    /// Structured-output / strict tool-call bitmask request counters (`apply_vocab_bitmask`).
    pub bitmask_requests_total: u64,
    pub bitmask_words_emitted_total: u64,
    /// Per-request paged 128-token KV prefix block sharing hits.
    pub paged_kv_prefix_block_hits: u64,
    /// Free HBM reserve configuration & enforcement counters.
    pub min_free_hbm_bytes: u64,
    pub reported_free_hbm_bytes: Option<u64>,
    pub hbm_reserve_spills: u64,
    pub hbm_reserve_rejections: u64,
    /// Streaming NaN / OOV / infinite repetition-loop guard settings & counters.
    pub max_repeat_window: usize,
    pub nan_guard_aborts: u64,
    pub repeat_loop_aborts: u64,
    /// Prefix/radix KV cache hit rate, matched tokens, and estimated TTFT saved telemetry.
    pub prefix_cache: PrefixCacheTelemetry,
    /// Exact-token compressed Radix Prefix Tree telemetry (`P6-18` / `P6-23`).
    pub radix_prefix: RadixPrefixStats,
    /// Configured chunked-prefill preemption budget (tokens) when decode slots are active (`P6-23`).
    pub prefill_budget_tokens: Option<usize>,
    /// Idle-session host-DDR offload threshold in seconds (`0` = disabled, `P6-23`).
    pub idle_slot_offload_secs: u64,
    /// Whether `auto_profile_lookup.json` was loaded (falls back to built-in heuristics when false).
    pub auto_profile_lookup_loaded: bool,
    /// Number of verified decode entries in `auto_profile_lookup.json` (`0` if absent).
    pub auto_profile_decode_entries: usize,
    /// Most recently resolved `k` from `AutoProfileLookup` / heuristic fallback on a live request (`P2-11`).
    pub last_auto_profile_k: u32,
    /// Most recently resolved prefill chunk size from `AutoProfileLookup` / fallback (`P2-11`).
    pub last_auto_profile_chunk: u64,
    /// Concurrency-aware adaptive speculative depth routing ladder (`adaptive_spec_depth`).
    pub adaptive_spec: AdaptiveSpecStatus,
}

async fn ready_handler(State(telemetry): State<Arc<EngineTelemetry>>) -> Response {
    // P2-5: check both is_alive() AND is_ready() so a runner reloading weights after a crash
    // reports 503 not_ready instead of 200 ready.
    let runner_ok = telemetry
        .runner_bridge
        .as_ref()
        .is_none_or(|rb| rb.is_alive() && rb.is_ready());
    let alive = telemetry.worker_alive.load(Ordering::Relaxed) && runner_ok;
    let bc = telemetry.boot_check();
    let detail = telemetry.boot_check_detail_text();
    let mut body = serde_json::json!({
        "status": if alive && bc == BootCheckState::Pass { "ready" } else { "not_ready" },
        "boot_check": bc.as_str(),
        "detail": detail,
        "backend": telemetry.backend_mode,
        "host_kv_offload": telemetry.host_kv_offload.snapshot(),
    });
    if let Some(ref nvme) = telemetry.nvme_l2_store
        && nvme.is_enabled()
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("nvme_l2".into(), serde_json::json!(nvme.snapshot()));
    }
    if alive && bc == BootCheckState::Pass {
        (StatusCode::OK, Json(body)).into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
    }
}

async fn augment_health_middleware(
    State(telemetry): State<Arc<EngineTelemetry>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if req.method() == Method::GET && req.uri().path() == "/health" {
        // P2-5: report 503 unavailable if the runner supervisor permanently exhausted max_restarts.
        let supervisor_ok = telemetry
            .runner_bridge
            .as_ref()
            .is_none_or(|rb| !rb.is_exhausted());
        let alive = telemetry.worker_alive.load(Ordering::Relaxed) && supervisor_ok;
        let bc = telemetry.boot_check();
        let mut body = serde_json::json!({
            "status": if alive { "ok" } else { "unavailable" },
            "boot_check": bc.as_str(),
            "detail": telemetry.boot_check_detail_text(),
            "backend": telemetry.backend_mode,
            "supervisor_exhausted": !supervisor_ok,
            "host_kv_offload": telemetry.host_kv_offload.snapshot(),
            "min_free_hbm_bytes": telemetry.min_free_hbm_bytes,
            "reported_free_hbm_bytes": telemetry.current_free_hbm_bytes(),
        });
        if let Some(ref nvme) = telemetry.nvme_l2_store
            && nvme.is_enabled()
            && let Some(obj) = body.as_object_mut()
        {
            obj.insert("nvme_l2".into(), serde_json::json!(nvme.snapshot()));
        }
        let code = if alive {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        return (code, Json(body)).into_response();
    }
    next.run(req).await
}

async fn engine_levers_handler(
    State(telemetry): State<Arc<EngineTelemetry>>,
) -> ([(HeaderName, &'static str); 1], String) {
    (
        [(CONTENT_TYPE, "application/json")],
        telemetry.levers.to_endpoint_json(),
    )
}

async fn engine_status_handler(
    State(telemetry): State<Arc<EngineTelemetry>>,
) -> Json<EngineStatusResponse> {
    Json(EngineStatusResponse {
        status: "ready",
        engine_version: engine_version(),
        model_id: telemetry.model_id.clone(),
        family: telemetry.family.clone(),
        world_size: telemetry.world_size,
        decode_loop: telemetry.decode_loop,
        has_engram: telemetry.has_engram,
        has_diffusion: telemetry.has_diffusion,
        dry_run_cpu_only: telemetry.dry_run_cpu_only,
        tokenizer_mode: telemetry.tokenizer_mode,
        max_context_tokens: telemetry.max_context_tokens,
        default_max_output_tokens: telemetry.default_max_output_tokens,
        last_resolved_max_output_tokens: telemetry
            .last_resolved_max_output_tokens
            .load(Ordering::Relaxed),
        eos_token_ids: telemetry.eos_token_ids.clone(),
        requests_completed: telemetry.requests_completed.load(Ordering::Relaxed),
        steps_executed: telemetry.steps_executed.load(Ordering::Relaxed),
        total_rows_executed: telemetry.total_rows_executed.load(Ordering::Relaxed),
        fast_ar_shm_steps: telemetry.fast_ar_shm_steps.load(Ordering::Relaxed),
        rmw_sram_moe_steps: telemetry.rmw_sram_moe_steps.load(Ordering::Relaxed),
        engram_pdma_transfers: telemetry.engram_pdma_transfers.load(Ordering::Relaxed),
        engram_pdma_bytes: telemetry.engram_pdma_bytes.load(Ordering::Relaxed),
        diffusion_blocks_committed: telemetry.diffusion_blocks_committed.load(Ordering::Relaxed),
        diffusion_denoise_steps: telemetry.diffusion_denoise_steps.load(Ordering::Relaxed),
        prefix_cache_hits: telemetry.prefix_cache_hits.load(Ordering::Relaxed),
        prefix_cache_entries: telemetry.prefix_cache_entries.load(Ordering::Relaxed),
        prefix_cache_supersedes: telemetry.prefix_cache_supersedes.load(Ordering::Relaxed),
        last_draft_k: telemetry.last_draft_k.load(Ordering::Relaxed),
        last_accepted_drafts: telemetry.last_accepted_drafts(),
        last_step_ms: telemetry.last_step_ms(),
        stop_string_halts: telemetry.stop_string_halts.load(Ordering::Relaxed),
        eos_token_halts: telemetry.eos_token_halts.load(Ordering::Relaxed),
        dp_router: DpRouterStatus {
            dp_replicas: telemetry.dp_replicas,
            healthy_replicas: telemetry.dp_healthy_replicas.load(Ordering::Relaxed),
            total_routed: telemetry.dp_routed_requests.load(Ordering::Relaxed),
            prefix_affinity_hits: telemetry.dp_prefix_affinity_hits.load(Ordering::Relaxed),
            load_balanced_fallbacks: telemetry.dp_load_balanced_fallbacks.load(Ordering::Relaxed),
            explicit_dp_rank_routes: telemetry.dp_explicit_rank_routes.load(Ordering::Relaxed),
        },
        prefill_ridge_buckets: PREFILL_RIDGE_BUCKETS.to_vec(),
        prefix_block_grain_tokens: PREFIX_BLOCK_GRAIN_TOKENS,
        state_checkpoint_grain_tokens: STATE_CHECKPOINT_GRAIN_TOKENS,
        dual_step_ab_enabled: telemetry.dual_step_ab_enabled,
        dual_step_ab_planned: telemetry.dual_step_ab_planned,
        decode_interleave_budget: telemetry.decode_interleave_budget,
        engram_layout_kind: telemetry.engram_layout_kind,
        prefix_prefill_skip_enabled: telemetry.prefix_prefill_skip_enabled,
        mtp_cutoff_table: telemetry.mtp_cutoff_summary.clone(),
        reasoning_policy: telemetry.reasoning_policy.clone(),
        active_levers_count: SPEED_LEVER_COUNT,
        overridden_levers_count: telemetry.levers.overridden_count(),
        active_drafter_mode: telemetry.levers.drafter_mode.as_str(),
        prompt_lookup_enabled: telemetry.prompt_lookup_enabled,
        prompt_lookup_hits: telemetry.prompt_lookup_hits.load(Ordering::Relaxed),
        prompt_lookup_tokens_drafted: telemetry
            .prompt_lookup_tokens_drafted
            .load(Ordering::Relaxed),
        backend_mode: telemetry.backend_mode,
        boot_check: telemetry.boot_check().as_str(),
        nanoflow_mixed_step_enabled: telemetry.nanoflow_mixed_step_enabled,
        adaptive_curve_k_enabled: telemetry.adaptive_curve_k_enabled,
        tp_tier_nominal_max_c: telemetry.tp_tier_nominal_max_c,
        tp_tier_burst_max_c: telemetry.tp_tier_burst_max_c,
        host_kv_offload: telemetry.host_kv_offload.snapshot(),
        nvme_l2: telemetry
            .nvme_l2_store
            .as_ref()
            .filter(|s| s.is_enabled())
            .map(|s| s.snapshot()),
        runner_bridge: telemetry.runner_bridge.as_ref().map(RunnerBridge::snapshot),
        bitmask_requests_total: telemetry.bitmask_requests_total.load(Ordering::Relaxed),
        bitmask_words_emitted_total: telemetry
            .bitmask_words_emitted_total
            .load(Ordering::Relaxed),
        paged_kv_prefix_block_hits: telemetry.paged_kv_prefix_block_hits.load(Ordering::Relaxed),
        min_free_hbm_bytes: telemetry.min_free_hbm_bytes,
        reported_free_hbm_bytes: telemetry.current_free_hbm_bytes(),
        hbm_reserve_spills: telemetry.hbm_reserve_spills.load(Ordering::Relaxed),
        hbm_reserve_rejections: telemetry.hbm_reserve_rejections.load(Ordering::Relaxed),
        max_repeat_window: telemetry.max_repeat_window,
        nan_guard_aborts: telemetry.nan_guard_aborts.load(Ordering::Relaxed),
        repeat_loop_aborts: telemetry.repeat_loop_aborts.load(Ordering::Relaxed),
        prefix_cache: telemetry.prefix_cache_snapshot(),
        radix_prefix: telemetry
            .radix_prefix
            .lock()
            .map(|t| t.stats())
            .unwrap_or_default(),
        prefill_budget_tokens: telemetry.prefill_budget_tokens,
        idle_slot_offload_secs: telemetry.idle_slot_offload_secs,
        auto_profile_lookup_loaded: telemetry.auto_profile_lookup.is_some(),
        auto_profile_decode_entries: telemetry
            .auto_profile_lookup
            .as_ref()
            .map_or(0, |t| t.decode_count()),
        last_auto_profile_k: telemetry.last_auto_profile_k.load(Ordering::Relaxed),
        last_auto_profile_chunk: telemetry.last_auto_profile_chunk.load(Ordering::Relaxed),
        adaptive_spec: telemetry.adaptive_spec_status(),
    })
}

/// Constructed Axum HTTP application together with its telemetry and worker task handle.
pub struct BanzHttpApp {
    pub router: Router,
    pub telemetry: Arc<EngineTelemetry>,
    pub metrics: MetricsEndpoint,
    pub spec: ModelSpec,
    pub levers: Arc<SpeedLevers>,
    pub runner_bridge: Option<RunnerBridge>,
}

impl BanzHttpApp {
    /// Gracefully shuts down any attached `--serve-stdio` runner subprocess.
    pub fn shutdown_runner(&self) {
        if let Some(ref rb) = self.runner_bridge {
            rb.shutdown();
        }
    }
}

/// Builds the Axum HTTP router and spawns the background Banz F1 engine worker task.
///
/// Must be called inside a Tokio runtime context.
pub fn build_http_app(
    cfg: &ServerConfig,
    registry: &ModelRegistry,
) -> Result<BanzHttpApp, String> {
    let spec = registry
        .get(&cfg.model_id)
        .ok_or_else(|| {
            format!(
                "unknown model_id {:?}; available presets: {:?}",
                cfg.model_id,
                registry.model_ids()
            )
        })?
        .clone();

    let tokenizer = Arc::new(PromptTokenizer::load_or_fallback(cfg, &spec)?);
    build_http_app_with_tokenizer(cfg, spec, tokenizer)
}

/// Extracts an explicit `--max-batch` / `--max-seqs` value from `--runner-args` (if present)
/// so high-concurrency runner configs (e.g. Qwen4 `B=64`) are not artificially clamped by the
/// default TP-tier `burst_max_c` (`R4-01`).
fn infer_runner_max_batch(runner_args: &[String]) -> Option<usize> {
    let mut found: Option<usize> = None;
    let mut i = 0;
    while i < runner_args.len() {
        let arg = runner_args[i].as_str();
        if let Some(val) = arg
            .strip_prefix("--max-batch=")
            .or_else(|| arg.strip_prefix("--max-seqs="))
        {
            if let Ok(n) = val.parse::<usize>()
                && n > 0
            {
                found = Some(n);
            }
            i += 1;
            continue;
        }
        if matches!(arg, "--max-batch" | "--max-seqs") {
            if let Some(val) = runner_args.get(i + 1)
                && let Ok(n) = val.parse::<usize>()
                && n > 0
            {
                found = Some(n);
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    found
}

/// Builds the Axum HTTP router with a caller-supplied `PromptTokenizer` (e.g., from bytes in tests).
pub fn build_http_app_with_tokenizer(
    cfg: &ServerConfig,
    mut spec: ModelSpec,
    tokenizer: Arc<PromptTokenizer>,
) -> Result<BanzHttpApp, String> {
    // P2-8: fail closed if an empty/whitespace API key was passed rather than silently disabling auth.
    if let Some(ref raw_key) = cfg.api_key
        && raw_key.trim().is_empty()
    {
        return Err("invalid --api-key: API key must not be empty".to_owned());
    }
    if cfg.allow_request_levers && cfg.api_key.is_none() {
        return Err(
            "--allow-request-levers requires --api-key or BANZ_API_KEY to be set".to_owned(),
        );
    }
    // Wave-9: clamp spec.max_context_tokens downward to the live runner KV/DSA arena ceiling when configured.
    if let Some(cap) = cfg.max_context_tokens.filter(|&c| c > 0) {
        spec.max_context_tokens = spec.max_context_tokens.min(cap);
    }

    let levers = Arc::new(resolve_speed_levers(cfg, &spec)?);
    let reasoning_policy = ReasoningPolicy::from_server_config_and_levers(cfg, &spec, &levers)?;

    // PromptLookup is a zero-weight host-side Rust drafter (no checkpoint
    // weights required). Explicitly requesting drafter_mode=prompt_lookup re-arms Autoregressive
    // or Speculative specs to GE_DRAFTER_PROMPT_LOOKUP (6), while rejecting incompatible
    // BlockDiffusion specs; status flag derives strictly from the armed decode_loop.
    let prompt_lookup_from_lever = (levers.drafter_mode == DrafterMode::PromptLookup
        && levers.sources[LeverId::DrafterMode.index()] != LeverSource::Default)
        || levers.prompt_lookup_spec;
    if prompt_lookup_from_lever {
        if matches!(
            spec.decode_loop,
            DecodeLoopMode::Autoregressive | DecodeLoopMode::Speculative { .. }
        ) {
            spec = spec.with_armed_speculation(
                DrafterKind::PromptLookup,
                PromptLookupConfig::default().max_draft_k as u32,
            );
        } else {
            return Err(format!(
                "drafter_mode=prompt_lookup is incompatible with decode_loop {:?} on model '{}'",
                spec.decode_loop, spec.model_id
            ));
        }
    }
    let prompt_lookup_enabled = matches!(
        spec.decode_loop,
        DecodeLoopMode::Speculative {
            drafter: DrafterKind::PromptLookup,
            ..
        }
    );
    let prompt_lookup = if prompt_lookup_enabled {
        let mut pl_cfg = PromptLookupConfig::default();
        if let DecodeLoopMode::Speculative {
            drafter: DrafterKind::PromptLookup,
            max_draft_k,
        } = spec.decode_loop
            && max_draft_k > 0
        {
            pl_cfg.max_draft_k = max_draft_k as usize;
        }
        Some(PromptLookupDrafter::new(pl_cfg))
    } else {
        None
    };

    let effective_prefix_prefill_skip = cfg.enable_prefix_prefill_skip || levers.prefix_prefill_skip;

    // Validate host-RAM KV offload budget and minimum free-HBM reserve fail-closed.
    let host_kv_budget_bytes = parse_host_kv_cache_gib_bytes(cfg.host_kv_cache_gib)?;
    let nvme_l2_store = cfg.nvme_l2_store.clone().filter(|s| s.is_enabled());
    let host_kv_offload =
        HostKvOffloadCache::new(host_kv_budget_bytes).with_nvme_l2(nvme_l2_store.clone());
    if !cfg.min_free_hbm_gib.is_finite() || cfg.min_free_hbm_gib < 0.0 {
        return Err(format!(
            "invalid --min-free-hbm-gib value {}; expected finite value >= 0",
            cfg.min_free_hbm_gib
        ));
    }
    let min_free_hbm_bytes = (cfg.min_free_hbm_gib * (BYTES_PER_GIB as f64)).round() as u64;

    // Resolve TP-tier concurrency preset (`TP1 default 32`, `TP2 12`, `TP4 32`, `TP8 32`),
    // honoring explicit `--max-batch` (e.g. `B=32/64` Qwen4 TP1, `C=16/24` GLM-5.3 TP4; `R4-01`)
    // or lifting above default if `--runner-args` explicitly requests a higher `--max-batch`/`--max-seqs`.
    let mut cb_cfg = ContinuousBatchConfig::for_world_size(cfg.world_size);
    let tp_tier = cb_cfg.tp_tier();
    let default_tier_preset = tp_tier.preset();
    let effective_max_batch = match cfg.max_batch {
        Some(n) => Some(n),
        None => infer_runner_max_batch(&cfg.runner_args)
            .filter(|&n| n > default_tier_preset.burst_max_c),
    };
    let tier_preset = tp_tier.preset_with_max_batch(effective_max_batch)?;
    cb_cfg.max_batch_override = effective_max_batch;
    cb_cfg.nanoflow_mixed_step = levers.nanoflow_mixed_step;
    cb_cfg.adaptive_curve_k = levers.adaptive_curve_k;
    cb_cfg.prefix_prefill_skip = effective_prefix_prefill_skip;
    cb_cfg.max_draft_k = spec.max_draft_k();
    cb_cfg.is_wide_drafter = spec.uses_wide_spec_drafter();
    cb_cfg.mixed_budget.fair_admit_ms = cfg.fair_admit_ms;

    // Resolve backend mode (`auto|ffi|runner`).
    let use_runner_backend = match cfg.backend {
        BackendMode::Runner => {
            if cfg.runner_bin.as_deref().is_none_or(|s| s.trim().is_empty()) {
                return Err(
                    "--backend runner requires --runner-bin <path> (e.g. banz_glm53_runner or banz_qwen4_tp_runner)"
                        .to_owned(),
                );
            }
            true
        }
        BackendMode::Ffi => false,
        BackendMode::Auto => cfg.runner_bin.as_deref().is_some_and(|s| !s.trim().is_empty()),
    };
    let backend_mode_str = if use_runner_backend { "runner" } else { "ffi" };

    let runner_bridge = if use_runner_backend {
        Some(RunnerBridge::spawn(runner_bridge_config(
            cfg,
            tier_preset.burst_max_c,
        )?)?)
    } else {
        None
    };

    let (ffi_dry_run_cpu_only, ffi_dry_run_warn) =
        resolve_ffi_dry_run(cfg.dry_run_cpu_only, use_runner_backend);
    if let Some(warn_msg) = ffi_dry_run_warn {
        eprintln!("{warn_msg}");
    }

    let ge_cfg = spec
        .to_ge_engine_config_with_max_batch(
            cfg.world_size,
            cfg.rank,
            ffi_dry_run_cpu_only,
            None,
            effective_max_batch.map(|b| b as u32),
        )
        .map_err(|e| e.to_string())?;
    let mut engine = BanzEngineHandle::create(&ge_cfg)
        .map_err(|st| format!("ge_engine_create failed with status {st}"))?;

    if !use_runner_backend
        && let Some(ref weights_dir) = cfg.weights_dir
    {
        engine
            .load_model(
                weights_dir,
                cfg.mme_cache_path.as_deref(),
                cfg.spec_path.as_deref(),
            )
            .map_err(|st| match engine.last_error() {
                Some(detail) => format!("ge_engine_load_model failed ({st}): {detail}"),
                None => format!("ge_engine_load_model failed: {st}"),
            })?;
    }

    // P0-12: Select consecutive-prime `PlePrimeLayout` for Qwen4 / prime-sized PLE specs,
    // or `EngramTableLayout` for uniform Engram specs.
    let engram_layout = ServerEngramLayout::from_spec(&spec)?;
    let engram_layout_kind = engram_layout
        .as_ref()
        .map_or("none", ServerEngramLayout::kind_name);

    let eos_token_ids = resolve_eos_token_ids(cfg, &spec, &tokenizer);
    let dp_replicas = cfg.dp_replicas.max(1);
    let default_max_out = cfg
        .default_max_output_tokens
        .clamp(1, (spec.max_context_tokens as usize).max(1));

    let mtp_cutoff = match spec.decode_loop {
        DecodeLoopMode::Speculative { .. } => MtpCutoffTable::for_model(&spec.model_id),
        DecodeLoopMode::Autoregressive | DecodeLoopMode::BlockDiffusion => {
            MtpCutoffTable::disabled(&spec.model_id)
        }
    };
    let decode_interleave_budget = DecodeInterleaveBudget::default();
    // P1-15: Honestly report dual_step_ab_enabled = false until live dual-stream execution lands.
    let dual_step_ab_enabled = false;
    let dual_step_ab_planned = true;

    let run_boot_check = use_runner_backend
        || cfg.boot_check_prompt_id.is_some()
        || cfg.boot_check_expected_tok.is_some();
    let initial_boot_check = if run_boot_check {
        BootCheckState::Pending
    } else {
        BootCheckState::Pass
    };

    let radix_prefix = Arc::new(Mutex::new(RadixPrefixTree::new(
        cfg.radix_prefix_max_entries,
        cfg.radix_prefix_max_bytes,
    )));
    // immediately prune `radix_prefix` whenever the runner proactively emits
    // `{"event":"checkpoint_evicted",...}` on internal LRU drop, preventing phantom hits and
    // stale `evict_slot` errors. Strictly generation-fenced and non-blocking.
    if let Some(ref bridge) = runner_bridge {
        let prune_radix = Arc::clone(&radix_prefix);
        bridge.set_checkpoint_evicted_callback(Arc::new(move |ck_id, runner_gen| {
            if let Ok(mut rt) = prune_radix.lock() {
                let _ = rt.remove_checkpoint_for_gen(ck_id, runner_gen);
            }
        }));
    }
    let auto_profile_lookup = match cfg.auto_profile_lookup_path.as_deref() {
        Some(path) if !path.trim().is_empty() => {
            Some(Arc::new(AutoProfileLookup::load_from_file(path.trim())?))
        }
        _ => AutoProfileLookup::load_optional_file(DEFAULT_AUTO_PROFILE_LOOKUP_PATH).map(Arc::new),
    };
    let mut telemetry_val = EngineTelemetry::new(
        &spec,
        cfg.world_size,
        ffi_dry_run_cpu_only,
        tokenizer.mode_name(),
        default_max_out,
        eos_token_ids.clone(),
        dp_replicas,
        engram_layout_kind,
        effective_prefix_prefill_skip,
        dual_step_ab_enabled,
        dual_step_ab_planned,
        decode_interleave_budget,
        mtp_cutoff.summary(),
        reasoning_policy.clone(),
        Arc::clone(&levers),
        prompt_lookup_enabled,
        backend_mode_str,
        tier_preset.nominal_max_c,
        tier_preset.burst_max_c,
        host_kv_offload.clone(),
        runner_bridge.clone(),
        min_free_hbm_bytes,
        cfg.max_repeat_window,
        initial_boot_check,
    );
    telemetry_val.nvme_l2_store = nvme_l2_store;
    telemetry_val.radix_prefix = Arc::clone(&radix_prefix);
    telemetry_val.prefill_budget_tokens = cfg.prefill_budget_tokens.filter(|&b| b > 0);
    telemetry_val.idle_slot_offload_secs = cfg.idle_slot_offload_secs;
    telemetry_val.auto_profile_lookup = auto_profile_lookup;
    let telemetry = Arc::new(telemetry_val);
    let metrics = MetricsEndpoint::new(spec.model_id.clone());
    let _ = metrics.publish(vec![telemetry.encode_prometheus_snapshot()]);

    // P6-23 / P1-2 / P2-9: Optional idle-session host-DDR offload background hook.
    // Fenced by runner restart generation; checks `prefix_checkpoints` before marking offloaded
    // and reverts via `unmark_offloaded_for_gen` whenever `evict_idle_slot_for_gen` does not return Ok(true).
    if cfg.idle_slot_offload_secs > 0
        && let Some(idle_bridge) = runner_bridge.clone()
    {
        let idle_radix = Arc::clone(&radix_prefix);
        let threshold_ms = cfg.idle_slot_offload_secs.saturating_mul(1_000);
        let sweep_interval = Duration::from_millis((threshold_ms / 4).clamp(100, 5_000));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(sweep_interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker.tick().await;
            while !idle_bridge.is_shutting_down() {
                ticker.tick().await;
                if idle_bridge.is_shutting_down() {
                    break;
                }
                let caps = idle_bridge.protocol_caps();
                if !caps.continuous_batching || !caps.prefix_checkpoints {
                    continue;
                }
                let runner_gen = idle_bridge.generation();
                let candidates = idle_radix
                    .lock()
                    .map(|mut t| {
                        t.collect_idle_checkpoints_for_gen(
                            unix_now_ms(),
                            threshold_ms,
                            16,
                            runner_gen,
                        )
                    })
                    .unwrap_or_default();
                for cand in candidates {
                    let sent_ok = matches!(
                        idle_bridge.evict_idle_slot_for_gen(
                            cand.checkpoint_id,
                            cand.slot_affinity,
                            true,
                            runner_gen,
                        ),
                        Ok(true)
                    );
                    if !sent_ok
                        && let Ok(mut t) = idle_radix.lock()
                    {
                        t.unmark_offloaded_for_gen(cand.checkpoint_id, runner_gen);
                    }
                }
            }
        });
    }

    let engine_arc = Arc::new(Mutex::new(engine));
    if run_boot_check {
        let prompt_tok = cfg.boot_check_prompt_id.unwrap_or(1);
        let expected_tok = cfg.boot_check_expected_tok;
        let bc_telemetry = Arc::clone(&telemetry);
        let bc_vocab = spec.vocab_size;
        let bc_effort = reasoning_policy.default_effort.as_str().to_owned();
        if let Some(rb) = runner_bridge.clone() {
            tokio::spawn(async move {
                run_runner_golden_boot_check(
                    rb,
                    bc_telemetry,
                    prompt_tok,
                    expected_tok,
                    bc_vocab,
                    bc_effort,
                )
                .await;
            });
        } else {
            let bc_engine = Arc::clone(&engine_arc);
            let bc_demo = cfg.enable_demo;
            tokio::spawn(async move {
                run_ffi_golden_boot_check(
                    bc_engine,
                    bc_telemetry,
                    prompt_tok,
                    expected_tok,
                    bc_vocab,
                    bc_demo,
                )
                .await;
            });
        }
    }

    let kv_pool_blocks = ((spec.max_context_tokens as usize).div_ceil(KV_GRAIN_TOKENS) * 4)
        .clamp(64, 16_384);
    let paged_kv = PagedKvBlockAllocator::new(
        spec.model_id.clone(),
        kv_pool_blocks,
        tier_preset.burst_max_c.max(8) * 2,
        1024 * 1024, // 1 MiB nominal INT4 KV block accounting for reserve reclaim estimates
    );
    let continuous_sched = ContinuousBatchScheduler::new(cb_cfg, Some(mtp_cutoff.clone()))
        .map_err(|e| format!("failed to initialize ContinuousBatchScheduler: {e}"))?;

    let (jobs_tx, jobs_rx) = mpsc::channel::<GenerationJob>(
        cfg.max_queue_depth
            .max(tier_preset.burst_max_c.saturating_mul(2))
            .max(1),
    );

    let worker = BanzEngineWorker {
        spec: spec.clone(),
        reasoning_policy: reasoning_policy.clone(),
        base_levers: Arc::clone(&levers),
        strict_levers: cfg.strict_levers,
        allow_request_levers: cfg.allow_request_levers,
        client_send_timeout: cfg.client_send_timeout,
        engine: engine_arc,
        runner_bridge: runner_bridge.clone(),
        tokenizer: Arc::clone(&tokenizer),
        eos_token_ids,
        default_max_output_tokens: default_max_out,
        enable_demo: cfg.enable_demo,
        enable_prefix_prefill_skip: effective_prefix_prefill_skip,
        adaptive_curve_k_enabled: levers.adaptive_curve_k,
        max_repeat_window: cfg.max_repeat_window,
        min_free_hbm_bytes,
        prompt_lookup,
        scheduler: GaudiScheduler::new(
            cfg.world_size,
            spec.max_draft_k(),
            spec.uses_wide_spec_drafter(),
            cfg.fair_admit_ms,
        ),
        continuous_sched,
        curve_k: Arc::new(Mutex::new(
            CurveKEstimator::new(vec![0, 1, 2, 3, 7, 8, 15, 16], 0.35).with_mtp_cutoff(mtp_cutoff),
        )),
        prefix_cache: Arc::new(Mutex::new(JointPrefixCache::new(cfg.prefix_cache_capacity))),
        paged_kv: Arc::new(Mutex::new(paged_kv)),
        host_kv_offload,
        dp_router: Arc::new(Mutex::new(DpPrefixRouter::new(dp_replicas))),
        engram_layout,
        telemetry: Arc::clone(&telemetry),
        metrics: metrics.clone(),
        next_req_num: 1,
        next_kv_block_id: Arc::new(AtomicU64::new(1)),
    };
    tokio::spawn(worker.run(jobs_rx));

    let policy_guard = Arc::new(RequestPolicyGuard {
        spec: spec.clone(),
        policy: reasoning_policy.clone(),
        allow_request_levers: cfg.allow_request_levers,
    });
    let tok_for_counter = Arc::clone(&tokenizer);
    let spec_for_counter = spec.clone();
    let policy_for_counter = reasoning_policy;
    let token_counter: TokenCounter = Arc::new(move |req, reply| {
        let tok = Arc::clone(&tok_for_counter);
        let spec = spec_for_counter.clone();
        let policy = policy_for_counter.clone();
        tokio::task::spawn_blocking(move || {
            let result = render_chat_prompt_with_policy(&spec, &req, &policy)
                .and_then(|prompt| tok.encode_prompt(&prompt))
                .map(|tokens| tokens.len());
            let _ = reply.send(result);
        });
    });

    let routes = RouteConfig {
        enable_openai: true,
        enable_anthropic: true,
        enable_demo: cfg.enable_demo,
        enable_priority_scheduling: true,
        routed_dp_size: dp_replicas,
        context_length: crate::dsv41_serve::context_limit(&spec, false).map_or(spec.max_context_tokens, |c| c.max_tokens),
        image_passthrough: crate::dsv41_serve::is_dsv41_spec(&spec) && crate::dsv41_vision::enabled(),
        input_modalities: if crate::dsv41_serve::is_dsv41_spec(&spec) && crate::dsv41_vision::enabled() {
            vec!["text".into(), "image".into()]
        } else {
            vec!["text".into()]
        },
        model_aliases: crate::model_registry::served_name_aliases(&spec.model_id),
        context_limit: crate::dsv41_serve::context_limit(&spec, crate::dsv41_serve::long_slot_enabled()),
        ..RouteConfig::default()
    };

    let status_router = Router::new()
        .route("/ready", get(ready_handler))
        .route("/v1/engine/status", get(engine_status_handler))
        .route("/v1/engine/levers", get(engine_levers_handler))
        .with_state(Arc::clone(&telemetry));

    let mut router = resin_router(
        spec.model_id.clone(),
        jobs_tx,
        Some(token_counter),
        routes,
        Some(metrics.clone()),
    )
    .layer(middleware::from_fn_with_state(
        policy_guard,
        request_policy_and_session_middleware,
    ))
    .layer(middleware::from_fn_with_state(
        Arc::clone(&telemetry),
        augment_health_middleware,
    ))
    .merge(status_router);

    if let Some(key) = cfg.api_key.as_deref() {
        let expected_key: Arc<str> = Arc::from(key.trim());
        router = router.layer(middleware::from_fn_with_state(
            expected_key,
            api_key_auth_middleware,
        ));
    }

    Ok(BanzHttpApp {
        router,
        telemetry,
        metrics,
        spec,
        levers,
        runner_bridge,
    })
}

/// Binds `cfg.bind_addr` and serves the Banz F1 HTTP API until Ctrl-C shutdown.
pub async fn serve(cfg: ServerConfig, registry: ModelRegistry) -> Result<(), String> {
    let app = build_http_app(&cfg, &registry)?;
    let runner_for_shutdown = app.runner_bridge.clone();
    let listener = tokio::net::TcpListener::bind(&cfg.bind_addr)
        .await
        .map_err(|e| format!("failed to bind {}: {e}", cfg.bind_addr))?;
    println!(
        "Banz F1 Engine HTTP listening on http://{} | backend={} | model={} ({}) | TP{}xDP{} | mode={} | tok={} | max_out_default={} | host_kv_gib={} | min_free_hbm_gib={} | engram={} | diffusion={} | dry_run={}",
        cfg.bind_addr,
        app.telemetry.backend_mode,
        app.spec.model_id,
        app.spec.family,
        cfg.world_size,
        app.telemetry.dp_replicas,
        app.telemetry.decode_loop,
        app.telemetry.tokenizer_mode,
        app.telemetry.default_max_output_tokens,
        cfg.host_kv_cache_gib,
        cfg.min_free_hbm_gib,
        app.telemetry.has_engram,
        app.telemetry.has_diffusion,
        app.telemetry.dry_run_cpu_only,
    );
    let res = serve_router_with_shutdown(listener, app.router, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
    .map_err(|e| format!("HTTP server error: {e}"));
    if let Some(rb) = runner_for_shutdown {
        rb.shutdown();
    }
    res
}

struct RequestPolicyGuard {
    spec: ModelSpec,
    policy: ReasoningPolicy,
    allow_request_levers: bool,
}

fn is_anthropic_path(path: &str) -> bool {
    matches!(path, "/v1/messages" | "/v1/messages/count_tokens")
}

fn format_middleware_error(path: &str, error_type: &str, message: impl Into<String>) -> Value {
    let msg = message.into();
    if is_anthropic_path(path) {
        serde_json::json!({
            "type": "error",
            "error": {
                "type": error_type,
                "message": msg,
            }
        })
    } else {
        serde_json::json!({
            "error": {
                "message": msg,
                "type": error_type,
            }
        })
    }
}

fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = a.len() ^ b.len();
    for i in 0..max_len {
        let xa = a.get(i).copied().unwrap_or(0);
        let xb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(xa ^ xb);
    }
    diff == 0
}

async fn api_key_auth_middleware(
    State(expected_key): State<Arc<str>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let path = req.uri().path();
    if matches!(path, "/health" | "/ready" | "/") {
        return next.run(req).await;
    }
    // P2-8: accept if EITHER x-api-key OR Authorization: Bearer matches (so a stale x-api-key
    // header does not shadow a valid Bearer token).
    let x_api_ok = req
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .is_some_and(|tok| ct_eq_bytes(tok.as_bytes(), expected_key.as_bytes()));
    // NIT 8: RFC 6750 / 9110 case-insensitive `Bearer` auth scheme comparison.
    let bearer_ok = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| {
            let trimmed = s.trim_start();
            let (scheme, rest) = trimmed.split_once(char::is_whitespace)?;
            scheme.eq_ignore_ascii_case("bearer").then_some(rest.trim())
        })
        .filter(|tok| !tok.is_empty())
        .is_some_and(|tok| ct_eq_bytes(tok.as_bytes(), expected_key.as_bytes()));
    if x_api_ok || bearer_ok {
        return next.run(req).await;
    }
    let err_type = if is_anthropic_path(path) {
        "authentication_error"
    } else {
        "invalid_request_error"
    };
    let body = format_middleware_error(path, err_type, "missing or invalid API key");
    (StatusCode::UNAUTHORIZED, Json(body)).into_response()
}

fn resolve_timeout_env(name: &str) -> Result<Option<u64>, String> {
    match std::env::var(name) {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            trimmed
                .parse::<u64>()
                .map(Some)
                .map_err(|_| format!("invalid {name} value {raw:?}; expected non-negative integer seconds"))
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(format!("invalid non-UTF-8 {name} environment variable")),
    }
}

/// The runner bridge's config from the server's: the runner command, the in-flight cap and the timeouts.
pub fn runner_bridge_config(
    cfg: &ServerConfig,
    burst_max_c: usize,
) -> Result<RunnerBridgeConfig, String> {
    let bin = cfg
        .runner_bin
        .clone()
        .ok_or_else(|| "--backend runner requires --runner-bin <path>".to_owned())?;
    let (startup_secs, watchdog_secs, prefill_secs) = resolve_runner_timeouts(cfg)?;
    let mut rcfg = RunnerBridgeConfig::new(bin, cfg.runner_args.clone());
    rcfg.max_inflight = burst_max_c.max(1);
    rcfg.startup_timeout = Duration::from_secs(startup_secs);
    // A request (the boot probe first) may wait at the slot gate as long as the runner may take to start.
    rcfg.slot_wait_timeout = rcfg.slot_wait_timeout.max(rcfg.startup_timeout);
    rcfg.watchdog_timeout = Duration::from_secs(watchdog_secs);
    rcfg.prefill_watchdog_timeout = if prefill_secs == 0 {
        None
    } else {
        Some(Duration::from_secs(prefill_secs.max(watchdog_secs)))
    };
    Ok(rcfg)
}

/// Resolves `(startup_secs, watchdog_secs, prefill_secs)` with precedence `CLI/cfg > env > default`.
pub fn resolve_runner_timeouts(cfg: &ServerConfig) -> Result<(u64, u64, u64), String> {
    let startup = match cfg.runner_startup_timeout_secs {
        Some(v) => v,
        None if cfg.apply_env_levers => resolve_timeout_env("BANZ_RUNNER_STARTUP_TIMEOUT_SECS")?
            .unwrap_or(DEFAULT_RUNNER_STARTUP_TIMEOUT_SECS),
        None => DEFAULT_RUNNER_STARTUP_TIMEOUT_SECS,
    };
    let watchdog = match cfg.runner_watchdog_timeout_secs {
        Some(v) => v,
        None if cfg.apply_env_levers => resolve_timeout_env("BANZ_RUNNER_WATCHDOG_TIMEOUT_SECS")?
            .unwrap_or(DEFAULT_RUNNER_WATCHDOG_TIMEOUT_SECS),
        None => DEFAULT_RUNNER_WATCHDOG_TIMEOUT_SECS,
    };
    let prefill = match cfg.runner_prefill_timeout_secs {
        Some(v) => v,
        None if cfg.apply_env_levers => resolve_timeout_env("BANZ_RUNNER_PREFILL_TIMEOUT_SECS")?
            .unwrap_or(DEFAULT_RUNNER_PREFILL_TIMEOUT_SECS),
        None => DEFAULT_RUNNER_PREFILL_TIMEOUT_SECS,
    };
    Ok((startup, watchdog, prefill))
}

fn is_reasoning_policy_path(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions"
            | "/v1/responses"
            | "/v1/messages"
            | "/v1/messages/count_tokens"
    )
}

/// Combined HTTP POST pre-processing middleware:
/// 1. Enforces `--force-thinking` / GLM always-thinking / reasoning-effort validation before
///    enqueueing so rejected requests (`reasoning_effort: "off"`, nested or top-level
///    `enable_thinking: false`, Anthropic `thinking: {"type": "disabled"}`) fail fast with
///    HTTP `400 Bad Request` and structured JSON error body (Pass-4 P2 fix).
/// 2. Forwards `x-session-id` / `x-conversation-id` headers into the JSON object so
///    `resin-http`'s `#[serde(flatten)] extra` preserves them cleanly (`P1-17`).
async fn request_policy_and_session_middleware(
    State(guard): State<Arc<RequestPolicyGuard>>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
    if req.method() != Method::POST {
        return next.run(req).await;
    }

    let is_inference_path = is_reasoning_policy_path(req.uri().path());
    let check_policy = is_inference_path
        && (guard.policy.force_thinking
            || is_glm_spec(&guard.spec)
            || is_qwen4_spec(&guard.spec));
    let check_levers_forbidden = is_inference_path && !guard.allow_request_levers;
    let header_session = req
        .headers()
        .get("x-session-id")
        .or_else(|| req.headers().get("x-conversation-id"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let header_steer = req
        .headers()
        .get("x-banz-steer")
        .and_then(|v| v.to_str().ok())
        .and_then(parse_optional_bool_flag);
    let header_patch = req
        .headers()
        .get("x-banz-patch")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    if !check_policy
        && !check_levers_forbidden
        && header_session.is_none()
        && header_steer.is_none()
        && header_patch.is_none()
    {
        return next.run(req).await;
    }

    let req_path = req.uri().path().to_owned();
    let (mut parts, body) = req.into_parts();
    const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;
    if let Ok(bytes) = to_bytes(body, MAX_HTTP_BODY_BYTES).await {
        if let Ok(mut val) = serde_json::from_slice::<Value>(&bytes)
            && let Some(obj) = val.as_object_mut()
        {
            // P1-4: reject per-request "levers" by default (HTTP 403) before enqueueing unless
            // server was explicitly started with --allow-request-levers.
            if check_levers_forbidden
                && let Some(lv) = obj.get("levers")
                && !lv.is_null()
            {
                let err_type = if is_anthropic_path(&req_path) {
                    "permission_error"
                } else {
                    "invalid_request_error"
                };
                let err_body = format_middleware_error(
                    &req_path,
                    err_type,
                    "per-request 'levers' overrides are disabled by default; start server with --allow-request-levers to opt in",
                );
                return (StatusCode::FORBIDDEN, Json(err_body)).into_response();
            }
            // P2-12: Always enforce reasoning policy on inference requests regardless of `"model"`
            // string, since this server instance serves a single configured `spec` (no bypass!).
            if check_policy
                && let Err(message) = guard.policy.validate_raw_json_request(&guard.spec, obj)
            {
                let err_body =
                    format_middleware_error(&req_path, "invalid_request_error", message);
                return (StatusCode::BAD_REQUEST, Json(err_body)).into_response();
            }
            let mut body_modified = false;
            if let Some(session_key) = header_session {
                obj.entry("x-session-id".to_string())
                    .or_insert_with(|| Value::String(session_key));
                body_modified = true;
            }
            if let Some(steer_flag) = header_steer {
                obj.entry("steer".to_string())
                    .or_insert_with(|| Value::Bool(steer_flag));
                body_modified = true;
            }
            if let Some(patch_name) = header_patch {
                obj.entry("patch".to_string())
                    .or_insert_with(|| Value::String(patch_name));
                body_modified = true;
            }
            if body_modified && let Ok(updated) = serde_json::to_vec(&val) {
                parts.headers.remove(CONTENT_LENGTH);
                req = Request::from_parts(parts, Body::from(updated));
                return next.run(req).await;
            }
        }
        req = Request::from_parts(parts, Body::from(bytes));
    } else {
        let err_body = format_middleware_error(
            &req_path,
            "request_too_large",
            format!("request body exceeds maximum allowed size of {MAX_HTTP_BODY_BYTES} bytes"),
        );
        return (StatusCode::PAYLOAD_TOO_LARGE, Json(err_body)).into_response();
    }
    next.run(req).await
}

struct OwnedV1Step {
    step_id: u64,
    flight_slot: u32,
    num_decode_seqs: u32,
    num_prefill_prompts: u32,
    total_prefill_tokens: u32,
    draft_k: u32,
    seq_ids: Vec<u32>,
    active_state_slots: Vec<u32>,
    per_seq_draft_k: Vec<u32>,
}

struct OwnedV2Step {
    step_id: u64,
    flight_slot: u32,
    num_decode_seqs: u32,
    num_prefill_prompts: u32,
    total_prefill_tokens: u32,
    draft_k: u32,
    seq_ids: Vec<u32>,
    active_state_slots: Vec<u32>,
    per_seq_draft_k: Vec<u32>,
    input_ids: Vec<i32>,
    positions: Vec<i32>,
    query_start_loc: Vec<u32>,
    kv_block_table: Vec<u32>,
    context_lens: Vec<u32>,
    temperature: Vec<f32>,
    seeds: Vec<u64>,
    num_seqs: u32,
    max_blocks_per_seq: u32,
    max_draft_k: u32,
}

struct GenerationOutput {
    token_chunks: Vec<(u32, String)>,
    output_tokens: usize,
    ttft_ms: f64,
    eos_hit: bool,
    hit_length_limit: bool,
    /// Set when the real V2 decode loop already streamed events directly to `job.events`.
    already_streamed: bool,
    matched_stop_seq: Option<String>,
}

fn levers_to_json_value(levers: &SpeedLevers) -> Value {
    let raw = levers.to_endpoint_json();
    let parsed: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
    if let Some(arr) = parsed.get("levers").and_then(Value::as_array) {
        let mut map = Map::with_capacity(arr.len());
        for item in arr {
            if let (Some(name), Some(val)) = (
                item.get("name").and_then(Value::as_str),
                item.get("value").cloned(),
            ) {
                map.insert(name.to_owned(), val);
            }
        }
        return Value::Object(map);
    }
    Value::Object(Map::new())
}

/// Returns ONLY per-request speed-lever overrides that actually differ from immutable
/// `base_levers` (designed for per-request lever-scoped runners such as `banz_glm53_runner`;
/// verify Qwen4 runner scoping before enabling `--allow-request-levers`).
/// Returns `Err` fail-closed when `allow_request_levers == false` (P1-4), and `Ok(Value::Null)`
/// (omitted from wire JSONL) when the request omits `"levers"` or matches `base_levers` ([A-P1-2]).
fn extract_request_lever_overrides(
    extra: &std::collections::BTreeMap<String, Value>,
    base_levers: &SpeedLevers,
    strict_levers: bool,
    allow_request_levers: bool,
) -> Result<Value, String> {
    let Some(raw_val) = extra.get("levers") else {
        return Ok(Value::Null);
    };
    if raw_val.is_null() {
        return Ok(Value::Null);
    }
    if !allow_request_levers {
        return Err(
            "per-request 'levers' overrides are disabled by default; start server with --allow-request-levers to opt in"
                .to_owned(),
        );
    }
    let Some(req_map) = raw_val.as_object() else {
        return Err("invalid per-request 'levers': expected JSON object".to_owned());
    };
    if req_map.is_empty() {
        return Ok(Value::Null);
    }
    let opts = if strict_levers {
        ApplyOptions::strict_production()
    } else {
        ApplyOptions::permissive()
    };
    let mut trial = base_levers.clone();
    let encoded = serde_json::to_string(raw_val)
        .map_err(|e| format!("failed to encode per-request 'levers': {e}"))?;
    trial
        .merge_levers_json(&encoded, LeverSource::RuntimeApi, opts)
        .map_err(|e| format!("invalid per-request 'levers': {e}"))?;
    trial
        .validate(opts)
        .map_err(|e| format!("invalid per-request 'levers': {e}"))?;

    let base_map = levers_to_json_value(base_levers);
    let trial_map = levers_to_json_value(&trial);
    let mut diff = Map::new();
    if let (Some(bm), Some(tm)) = (base_map.as_object(), trial_map.as_object()) {
        for (k, new_v) in tm {
            if bm.get(k) != Some(new_v) {
                diff.insert(k.clone(), new_v.clone());
            }
        }
    }
    if diff.is_empty() {
        Ok(Value::Null)
    } else {
        Ok(Value::Object(diff))
    }
}

/// Sends a single event into the per-request HTTP client channel with a bounded deadline so a
/// stalled or sleeping SSE consumer cancels cleanly instead of blocking indefinitely (P0-1).
async fn send_client_event(
    tx: &mpsc::Sender<GenerationEvent>,
    ev: GenerationEvent,
    deadline: Duration,
) -> bool {
    if deadline.is_zero() {
        return tx.send(ev).await.is_ok();
    }
    matches!(tokio::time::timeout(deadline, tx.send(ev)).await, Ok(Ok(())))
}

static NEXT_UNSEEDED_NONCE: AtomicU64 = AtomicU64::new(1);

/// Generates a non-repeating per-request seed for unseeded `temperature > 0` runner calls
/// so retries do not silently collapse to `seed = 0` ([B-P2-1]). Sets bit 62 to stay well
/// above small explicit test seeds.
fn next_unseeded_runner_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let nonce = NEXT_UNSEEDED_NONCE.fetch_add(1, Ordering::Relaxed);
    let mut x = nanos ^ nonce.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (x ^ (x >> 31)) | (1u64 << 62)
}

fn select_tool_call_format(spec: &ModelSpec) -> ToolCallFormat {
    if is_glm_spec(spec) {
        ToolCallFormat::GlmXml
    } else if is_qwen4_spec(spec) {
        ToolCallFormat::QwenXml
    } else if crate::dsv41_serve::is_dsv41_spec(spec) {
        ToolCallFormat::Json
    } else {
        ToolCallFormat::Auto
    }
}

async fn run_runner_golden_boot_check(
    bridge: RunnerBridge,
    telemetry: Arc<EngineTelemetry>,
    prompt_tok: u32,
    expected_tok: Option<u32>,
    vocab_size: u32,
    reasoning_effort: String,
) {
    let req = RunnerGenerateRequest {
        cmd: "generate".to_owned(),
        id: 0,
        prompt_ids: vec![prompt_tok],
        max_tokens: 1,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed: Some(0),
        stop: Vec::new(),
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        reasoning_effort,
        cached_prefix_tokens: 0,
        prefix_block_hashes: Vec::new(),
        vocab_bitmask: None,
        levers: Value::Null,
        ..RunnerGenerateRequest::default()
    };
    let mut stream = match bridge.submit(req).await {
        Ok(s) => s,
        Err(e) => {
            telemetry.set_boot_check(BootCheckState::Fail, Some(format!("boot submit failed: {e}")));
            return;
        }
    };
    let mut guard = TokenStreamGuard::new(vocab_size, 0);
    let mut first_tok: Option<u32> = None;
    let mut saw_text = false;
    let boot_gen = stream.admitted_generation();
    while let Some(ev) = stream.recv().await {
        if let Some(ck_id) = ev
            .stats
            .as_ref()
            .and_then(|s| s.checkpoint_id)
            .or(ev.checkpoint_id)
            .filter(|&id| id != 0)
        {
            // P1-3: Never leak any checkpoint saved during the 1-token golden boot check.
            let _ = bridge.evict_slot_for_gen(ck_id, boot_gen);
        }
        if let Some(err) = ev.error {
            telemetry.set_boot_check(BootCheckState::Fail, Some(format!("boot runner error: {err}")));
            return;
        }
        if let Err(abort) = guard.check_token(ev.tok, ev.prob, ev.logprob, ev.score_nan) {
            telemetry.set_boot_check(BootCheckState::Fail, Some(format!("boot guard abort: {abort}")));
            return;
        }
        if let Some(raw_tok) = ev.tok
            && first_tok.is_none()
        {
            first_tok = Some(raw_tok as u32);
        }
        if ev.text.as_deref().is_some_and(|s| !s.is_empty()) {
            saw_text = true;
        }
        if ev.done {
            break;
        }
    }
    if first_tok.is_none() && !saw_text {
        telemetry.set_boot_check(
            BootCheckState::Fail,
            Some("boot check produced empty output (no token or text)".to_owned()),
        );
        return;
    }
    if let Some(exp) = expected_tok
        && first_tok != Some(exp)
    {
        telemetry.set_boot_check(
            BootCheckState::Fail,
            Some(format!(
                "boot check greedy token mismatch: expected {exp}, got {first_tok:?}"
            )),
        );
        return;
    }
    telemetry.set_boot_check(BootCheckState::Pass, None);
}

async fn run_ffi_golden_boot_check(
    engine: Arc<Mutex<BanzEngineHandle>>,
    telemetry: Arc<EngineTelemetry>,
    prompt_tok: u32,
    expected_tok: Option<u32>,
    vocab_size: u32,
    enable_demo: bool,
) {
    if prompt_tok >= vocab_size {
        telemetry.set_boot_check(
            BootCheckState::Fail,
            Some(format!("boot prompt token {prompt_tok} >= vocab_size {vocab_size}")),
        );
        return;
    }
    let res = tokio::task::spawn_blocking(move || {
        let mut guard = engine
            .lock()
            .map_err(|_| "engine mutex poisoned".to_owned())?;
        if enable_demo {
            let batch = GeStepBatch {
                step_id: 0,
                flight_slot: 0,
                num_decode_seqs: 0,
                num_prefill_prompts: 1,
                total_prefill_tokens: 1,
                draft_k: 0,
                seq_ids: ptr::null(),
                active_state_slots: ptr::null(),
                per_seq_draft_k: ptr::null(),
                tree_mask_bits: ptr::null(),
                shared_indexer_topk_va: 0,
            };
            guard
                .submit_step(&batch)
                .map_err(|st| format!("boot submit_step failed: {st}"))?;
            guard
                .wait_flight(0)
                .map_err(|st| format!("boot wait_flight failed: {st}"))?;
            let demo_tok = (prompt_tok.wrapping_add(17)) % vocab_size.max(1);
            return Ok::<u32, String>(demo_tok);
        }
        let input_ids = [prompt_tok as i32];
        let positions = [0i32];
        let qsl = [0u32, 1u32];
        let block_table = [0u32];
        let ctx_lens = [1u32];
        let temp = [0.0f32];
        let seeds = [0u64];
        let mut out_ids = [-1i32; 1];
        let mut out_acc = [0u32; 1];
        let seq_ids = [1u32];
        let state_slots = [0u32];
        let batch = GeStepBatch {
            step_id: 0,
            flight_slot: 0,
            num_decode_seqs: 0,
            num_prefill_prompts: 1,
            total_prefill_tokens: 1,
            draft_k: 0,
            seq_ids: seq_ids.as_ptr(),
            active_state_slots: state_slots.as_ptr(),
            per_seq_draft_k: ptr::null(),
            tree_mask_bits: ptr::null(),
            shared_indexer_topk_va: 0,
        };
        let io = GeTokenIo {
            input_ids: input_ids.as_ptr(),
            positions: positions.as_ptr(),
            query_start_loc: qsl.as_ptr(),
            kv_block_table: block_table.as_ptr(),
            context_lens: ctx_lens.as_ptr(),
            temperature: temp.as_ptr(),
            seeds: seeds.as_ptr(),
            out_token_ids: out_ids.as_mut_ptr(),
            out_accepted: out_acc.as_mut_ptr(),
            num_tokens: 1,
            num_seqs: 1,
            max_blocks_per_seq: 1,
            max_draft_k: 0,
        };
        guard
            .submit_step_v2(&batch, &io)
            .map_err(|st| format!("boot submit_step_v2 failed: {st}"))?;
        guard
            .wait_flight(0)
            .map_err(|st| format!("boot wait_flight failed: {st}"))?;
        let raw = out_ids[0];
        if raw < 0 || raw as u32 >= vocab_size {
            return Err(format!("boot sampled invalid token id {raw}"));
        }
        Ok(raw as u32)
    })
    .await;

    match res {
        Ok(Ok(tok)) => {
            if let Some(exp) = expected_tok
                && tok != exp
            {
                telemetry.set_boot_check(
                    BootCheckState::Fail,
                    Some(format!(
                        "boot check greedy token mismatch: expected {exp}, got {tok}"
                    )),
                );
                return;
            }
            telemetry.set_boot_check(BootCheckState::Pass, None);
        }
        Ok(Err(e)) => telemetry.set_boot_check(BootCheckState::Fail, Some(e)),
        Err(e) => telemetry.set_boot_check(
            BootCheckState::Fail,
            Some(format!("boot check task failed: {e}")),
        ),
    }
}

/// Checks reported free HBM against `min_free_hbm_bytes`; if below reserve, attempts to spill
/// warm unreferenced prefix blocks from `paged_kv` into `host_kv_offload`, rejecting admission
/// fail-closed if free HBM remains below the reserve threshold.
fn enforce_hbm_reserve(
    telemetry: &EngineTelemetry,
    min_free_hbm_bytes: u64,
    paged_kv: &Mutex<PagedKvBlockAllocator>,
    host_kv_offload: &HostKvOffloadCache,
) -> Result<(), String> {
    if min_free_hbm_bytes == 0 {
        return Ok(());
    }
    let Some(free_bytes) = telemetry.current_free_hbm_bytes() else {
        return Ok(());
    };
    if free_bytes >= min_free_hbm_bytes {
        return Ok(());
    }
    let deficit = min_free_hbm_bytes - free_bytes;
    let (spilled_blocks, reclaimed_bytes) = if let Ok(mut alloc) = paged_kv.lock() {
        let blk_bytes = alloc.bytes_per_block_hbm().max(1);
        let need_blocks = deficit.div_ceil(blk_bytes) as usize;
        alloc.spill_warm_blocks(need_blocks, Some(host_kv_offload))
    } else {
        (0, 0)
    };
    if spilled_blocks > 0 {
        telemetry
            .hbm_reserve_spills
            .fetch_add(spilled_blocks as u64, Ordering::Relaxed);
        telemetry.set_reported_free_hbm_bytes(free_bytes.saturating_add(reclaimed_bytes));
    }
    let effective_free = free_bytes.saturating_add(reclaimed_bytes);
    if effective_free < min_free_hbm_bytes {
        telemetry
            .hbm_reserve_rejections
            .fetch_add(1, Ordering::Relaxed);
        return Err(format!(
            "admission refused: free HBM ({:.2} GiB after spilling {} warm blocks) is below --min-free-hbm-gib reserve ({:.2} GiB)",
            effective_free as f64 / (BYTES_PER_GIB as f64),
            spilled_blocks,
            min_free_hbm_bytes as f64 / (BYTES_PER_GIB as f64),
        ));
    }
    Ok(())
}

fn parse_optional_bool_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "on" | "yes" => Some(true),
        "false" | "0" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn extract_optional_steer_flag(extra: &std::collections::BTreeMap<String, Value>) -> Option<bool> {
    match extra.get("steer") {
        Some(Value::Bool(b)) => Some(*b),
        Some(Value::String(s)) => parse_optional_bool_flag(s),
        _ => None,
    }
}

fn extract_optional_patch_selector(
    extra: &std::collections::BTreeMap<String, Value>,
) -> Option<String> {
    extra
        .get("patch")
        .or_else(|| extra.get("x-banz-patch"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn extract_optional_finite_f64(extra: &std::collections::BTreeMap<String, Value>, key: &str) -> Option<f64> {
    extra
        .get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
}

fn sync_dp_telemetry_from(router: &Mutex<DpPrefixRouter>, telemetry: &EngineTelemetry) {
    let Ok(g) = router.lock() else {
        return;
    };
    let dp = g.telemetry();
    telemetry
        .dp_healthy_replicas
        .store(dp.healthy_replicas as u64, Ordering::Relaxed);
    telemetry
        .dp_routed_requests
        .store(dp.total_routed, Ordering::Relaxed);
    telemetry
        .dp_prefix_affinity_hits
        .store(dp.prefix_affinity_hits, Ordering::Relaxed);
    telemetry
        .dp_load_balanced_fallbacks
        .store(dp.load_balanced_fallbacks, Ordering::Relaxed);
    telemetry
        .dp_explicit_rank_routes
        .store(dp.explicit_dp_rank_routes, Ordering::Relaxed);
}

/// Estimates realistic 4-bit KV cache bytes per token from `ModelSpec` when a runner omits
/// explicit `checkpoint_bytes` (`P2-8`).
fn estimate_model_kv_bytes_per_token(spec: &ModelSpec) -> u64 {
    // Under <=4-bit KV policy, K + V = 2 tensors * 0.5 bytes/element = 1 byte per (layer * kv_head * head_dim),
    // plus small per-block FP16/BF16 scale overhead (~6.25%, approximated via *17/16).
    let layers = u64::from(spec.num_layers.max(1));
    let heads = u64::from(spec.num_kv_heads.max(1));
    let dim = u64::from(spec.head_dim.max(1));
    let raw = layers.saturating_mul(heads).saturating_mul(dim);
    raw.saturating_add(raw / 16).max(256)
}

#[allow(clippy::too_many_arguments)]
async fn handle_runner_job(
    req_num: u64,
    job: GenerationJob,
    bridge: RunnerBridge,
    spec: ModelSpec,
    reasoning_policy: ReasoningPolicy,
    base_levers: Arc<SpeedLevers>,
    strict_levers: bool,
    allow_request_levers: bool,
    client_send_timeout: Duration,
    tokenizer: Arc<PromptTokenizer>,
    eos_token_ids: Vec<u32>,
    default_max_output_tokens: usize,
    enable_prefix_prefill_skip: bool,
    adaptive_curve_k_enabled: bool,
    max_repeat_window: usize,
    min_free_hbm_bytes: u64,
    curve_k: Arc<Mutex<CurveKEstimator>>,
    prefix_cache: Arc<Mutex<JointPrefixCache>>,
    paged_kv: Arc<Mutex<PagedKvBlockAllocator>>,
    host_kv_offload: HostKvOffloadCache,
    dp_router: Arc<Mutex<DpPrefixRouter>>,
    telemetry: Arc<EngineTelemetry>,
    metrics: MetricsEndpoint,
    next_kv_block_id: Arc<AtomicU64>,
) {
    if job.events.is_closed() {
        return;
    }
    let start = Instant::now();
    metrics.observe_queue_time(start.saturating_duration_since(job.enqueued_at).as_secs_f64());

    if let Err(message) =
        enforce_hbm_reserve(&telemetry, min_free_hbm_bytes, &paged_kv, &host_kv_offload)
    {
        let _ = metrics.publish(vec![telemetry.encode_prometheus_snapshot()]);
        let _ = job.events.send(GenerationEvent::Error { message }).await;
        return;
    }

    let request_levers = match extract_request_lever_overrides(
        &job.request.extra,
        &base_levers,
        strict_levers,
        allow_request_levers,
    ) {
        Ok(lv) => lv,
        Err(message) => {
            let _ = send_client_event(
                &job.events,
                GenerationEvent::Error { message },
                client_send_timeout,
            )
            .await;
            return;
        }
    };

    let constraint =
        match StructuredOutputConstraint::from_request_fields(&job.request.tools, &job.request.extra)
        {
            Ok(c) => c,
            Err(message) => {
                let _ = job.events.send(GenerationEvent::Error { message }).await;
                return;
            }
        };
    let rendered_prompt =
        match render_chat_prompt_with_policy(&spec, &job.request, &reasoning_policy) {
            Ok(p) => p,
            Err(message) => {
                let _ = job.events.send(GenerationEvent::Error { message }).await;
                return;
            }
        };
    let starts_in_thinking = prompt_opens_unclosed_thinking(&rendered_prompt.rendered_text());
    let runner_caps = bridge.protocol_caps();
    let vocab_bitmask = constraint.map(|c| {
        let allow_think = reasoning_policy.force_thinking
            || reasoning_policy.default_effort != ReasoningEffortLevel::Off;
        let bm = if runner_caps.per_step_vocab_bitmask {
            tokenizer.build_initial_vocab_bitmask_with_thinking(
                spec.vocab_size,
                c,
                &eos_token_ids,
                allow_think,
                starts_in_thinking,
            )
        } else {
            // Bug #8 fix: Current `--serve-stdio` runners (`banz_glm53_runner`,
            // `banz_qwen4_runner`) apply a single static `vocab_bitmask` on every decode step
            // without advancing a per-token grammar FSM. Sending a pruned step-0 mask clamps
            // `<think>...</think>` prose, masks out `</think>`, tool names, args, `</tool_call>`,
            // and EOS, causing repeated `<tool_call>` loops on real HF tokenizers. Emit an honest
            // `all_allowed` mask (`enforced_via_vocab_scan = false`) with `defer_until_think_close`
            // metadata unless the runner explicitly advertises `per_step_vocab_bitmask: true`.
            VocabBitmaskMetadata::all_allowed(spec.vocab_size, c)
                .with_defer_until_think_close(starts_in_thinking || allow_think)
        };
        telemetry
            .bitmask_requests_total
            .fetch_add(1, Ordering::Relaxed);
        telemetry
            .bitmask_words_emitted_total
            .fetch_add(u64::from(bm.mask_words), Ordering::Relaxed);
        bm
    });
    let tok_for_encode = Arc::clone(&tokenizer);
    let spec_for_ckpt = spec.clone();
    let req_for_ckpt = job.request.clone();
    let (prompt_tokens, sys_ckpt_ends) = match tokio::task::spawn_blocking(move || {
        let (ids, span_offsets) = tok_for_encode.encode_prompt_with_span_offsets(&rendered_prompt)?;
        let ckpts = compute_sys_ckpt_ends(
            &spec_for_ckpt,
            &req_for_ckpt,
            &rendered_prompt,
            &ids,
            &span_offsets,
            &tok_for_encode,
        );
        Ok::<(Vec<u32>, Vec<usize>), String>((ids, ckpts))
    })
    .await
    {
        Ok(Ok(pair)) => pair,
        Ok(Err(message)) => {
            let _ = job.events.send(GenerationEvent::Error { message }).await;
            return;
        }
        Err(e) => {
            let _ = job
                .events
                .send(GenerationEvent::Error {
                    message: format!("prompt tokenization task failed: {e}"),
                })
                .await;
            return;
        }
    };
    if job.events.is_closed() {
        return;
    }
    let (prompt_tokens, vision_stage) =
        match crate::dsv41_media::attach(&spec, &job.request, prompt_tokens, req_num).await {
            Ok(pair) => pair,
            Err(message) => {
                let _ = job.events.send(GenerationEvent::Error { message }).await;
                return;
            }
        };
    let input_tokens = prompt_tokens.len().max(1);
    let max_out = resolve_max_output_tokens(
        job.request.max_output_tokens,
        default_max_output_tokens,
        spec.max_context_tokens,
        input_tokens,
    );
    telemetry
        .last_resolved_max_output_tokens
        .store(max_out as u64, Ordering::Relaxed);

    let aligned_prefix = JointPrefixCache::align_prefix_tokens(input_tokens);
    let rolling_hashes = compute_rolling_block_hashes(&prompt_tokens);
    let session_id = derive_session_id(&job.request, &prompt_tokens);
    let dp_affinity_key = rolling_hashes.first().map(|d| d.derive_u64_key());
    let dp_route_res = {
        let guard = dp_router
            .lock()
            .map_err(|_| "dp_router mutex poisoned".to_owned());
        guard.and_then(|mut r| {
            r.route(dp_affinity_key, job.request.routed_dp_rank)
                .map_err(|e| e.to_string())
        })
    };
    let routed_dp = match dp_route_res {
        Ok(dp) => dp,
        Err(message) => {
            let _ = job.events.send(GenerationEvent::Error { message }).await;
            return;
        }
    };

    // P1-2: Capture exact runner restart generation once; `RadixPrefixTree::*_for_gen` auto-clears
    // under its mutex whenever the generation advances, `RadixPinGuard` skips stale unpins, and
    // `RunnerGenerateRequest::fence_generation` strips stale hints right inside `submit()`'s lock.
    let runner_gen = bridge.generation();

    struct RadixPinGuard {
        tree: Arc<Mutex<RadixPrefixTree>>,
        checkpoint_id: Option<u64>,
        generation: u64,
    }
    impl Drop for RadixPinGuard {
        fn drop(&mut self) {
            if let Some(id) = self.checkpoint_id.take()
                && let Ok(mut rt) = self.tree.lock()
            {
                rt.unpin_for_gen(id, self.generation);
            }
        }
    }

    // P1-3 / P2-N2: Armed the instant the runner reports a saved `checkpoint_id`; disarmed ONLY
    // once `RadixPrefixTree::insert_for_gen` accepts `Some(saved_ck_id)` OR when the tree STILL
    // indexes that exact ID under `generation` (so an in-place extended / pinned ID is NEVER evicted!).
    struct RunnerCheckpointGuard {
        bridge: RunnerBridge,
        tree: Arc<Mutex<RadixPrefixTree>>,
        checkpoint_id: Option<u64>,
        generation: u64,
    }
    impl RunnerCheckpointGuard {
        fn evict_if_unindexed(&self, id: u64) {
            let still_indexed = self
                .tree
                .lock()
                .ok()
                .is_some_and(|rt| rt.contains_checkpoint_for_gen(id, self.generation));
            if !still_indexed {
                let _ = self.bridge.evict_slot_for_gen(id, self.generation);
            }
        }
        fn arm(&mut self, id: u64) {
            if let Some(prev) = self.checkpoint_id.replace(id)
                && prev != id
            {
                self.evict_if_unindexed(prev);
            }
        }
        fn disarm(&mut self) {
            self.checkpoint_id = None;
        }
    }
    impl Drop for RunnerCheckpointGuard {
        fn drop(&mut self) {
            if let Some(id) = self.checkpoint_id.take() {
                self.evict_if_unindexed(id);
            }
        }
    }

    let radix_hit = if enable_prefix_prefill_skip {
        telemetry.radix_prefix.lock().ok().and_then(|mut rt| {
            let hit = rt.lookup_longest_prefix_for_gen(&prompt_tokens, unix_now_ms(), runner_gen)?;
            if rt.pin_for_gen(hit.checkpoint_id, runner_gen) {
                Some(hit)
            } else {
                None
            }
        })
    } else {
        None
    };
    let _radix_pin_guard = RadixPinGuard {
        tree: Arc::clone(&telemetry.radix_prefix),
        checkpoint_id: radix_hit.as_ref().map(|h| h.checkpoint_id),
        generation: runner_gen,
    };
    let radix_matched = radix_hit.as_ref().map_or(0, |h| h.matched_tokens);
    let lookup_cached = prefix_cache
        .lock()
        .ok()
        .and_then(|mut pc| pc.lookup_longest_prefix(&prompt_tokens).map(|hit| hit.aligned_tokens))
        .unwrap_or(0)
        .max(radix_matched);
    telemetry.record_prefix_cache_lookup(input_tokens, lookup_cached);

    let kv_alloc = paged_kv.lock().ok().and_then(|mut a| {
        a.allocate_for_request(
            req_num,
            &prompt_tokens,
            input_tokens.saturating_add(max_out),
            enable_prefix_prefill_skip,
            Some(&host_kv_offload),
        )
        .ok()
    });
    // P2-5: Gate all prefix-skip hints strictly on `enable_prefix_prefill_skip`. When sending a
    // radix `checkpoint_id`, pin `cached_prefix_tokens` and `checkpoint_tokens` strictly to
    // `radix_matched` so the runner can never skip past the checkpoint's exact captured depth!
    let requested_cached_prefix_tokens = if enable_prefix_prefill_skip {
        if let Some(ref k) = kv_alloc
            && k.shared_prefix_blocks > 0
        {
            telemetry
                .paged_kv_prefix_block_hits
                .fetch_add(k.shared_prefix_blocks as u64, Ordering::Relaxed);
        }
        if radix_hit.is_some() {
            radix_matched.min(input_tokens.saturating_sub(1))
        } else {
            let alloc_cached = kv_alloc.as_ref().map_or(0, |k| k.cached_prefix_tokens);
            alloc_cached.max(lookup_cached).min(input_tokens.saturating_sub(1))
        }
    } else {
        0
    };
    // Honest usage accounting ([A-P1-5] / P6-18): stay 0 unless the runner explicitly confirms
    // `prefix_prefill_skipped: true` in its stats payload (never trust echoed hints blindly!).
    let mut actual_cached_tokens = 0usize;
    let mut runner_saved_checkpoint_id: Option<u64> = None;
    let mut runner_saved_checkpoint_tokens: Option<usize> = None;
    let mut runner_saved_checkpoint_bytes: Option<u64> = None;
    let mut runner_saved_slot_id: Option<usize> = None;
    let mut runner_saved_dsa_kpool = false;
    let mut runner_saved_spec_compat = false;
    let mut runner_ck_guard = RunnerCheckpointGuard {
        bridge: bridge.clone(),
        tree: Arc::clone(&telemetry.radix_prefix),
        checkpoint_id: None,
        generation: runner_gen,
    };

    // P2-11: Consult loaded `AutoProfileLookup` (with safe heuristic fallback) on the live request
    // path to select recommended draft `k` and prefill chunk size, capping `prefill_budget_config`
    // when active decode slots exist (computed fresh inside `submit()` at admission, NIT 7).
    let active_users_est = (bridge.snapshot().inflight as usize).saturating_add(1);
    let topo_label = format!("tp{}", telemetry.world_size.max(1));
    let uncached_est = input_tokens
        .saturating_sub(requested_cached_prefix_tokens)
        .max(1);
    let auto_sel = resolve_auto_profile_or_fallback(
        telemetry.auto_profile_lookup.as_deref(),
        &spec.model_id,
        &topo_label,
        telemetry.world_size.max(1),
        active_users_est,
        input_tokens,
        Some(&base_levers),
    );
    let resolved_prefill_chunk = match telemetry.auto_profile_lookup.as_deref() {
        Some(tbl) => {
            tbl.resolve_prefill_chunk(
                &spec.model_id,
                &topo_label,
                telemetry.world_size.max(1),
                active_users_est,
                uncached_est,
                requested_cached_prefix_tokens > 0,
            )
            .0
        }
        None => auto_sel.chunk,
    };
    telemetry
        .last_auto_profile_k
        .store(auto_sel.k as u32, Ordering::Relaxed);
    telemetry
        .last_auto_profile_chunk
        .store(resolved_prefill_chunk as u64, Ordering::Relaxed);
    // Wave-7: `None` / `Some(0)` selects auto mode (2048 solo via omitted wire cap, 1024 when
    // active_decode >= 1). An explicit `--prefill-budget-tokens N` (`N > 0`) is honored directly.
    let effective_prefill_budget_cfg = match telemetry.prefill_budget_tokens {
        Some(explicit) if explicit > 0 => Some(explicit),
        _ => Some(0),
    };

    let min_p = extract_optional_finite_f64(&job.request.extra, "min_p")
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    // P2-12: Map reasoning-policy errors directly to `GenerationEvent::Error` (never swallow!).
    let resolved_effort = match reasoning_policy.resolve_for_request(&spec, &job.request) {
        Ok(e) => e.as_str().to_owned(),
        Err(message) => {
            if let Ok(mut a) = paged_kv.lock() {
                let _ = a.release_request(req_num);
            }
            if let Ok(mut r) = dp_router.lock() {
                r.complete(routed_dp);
            }
            let _ = job.events.send(GenerationEvent::Error { message }).await;
            return;
        }
    };
    let prefix_block_hashes: Vec<String> = rolling_hashes
        .iter()
        .map(|d| format!("{:016x}{:016x}", d.hi, d.lo))
        .collect();
    let effective_temp = if job.request.temperature.is_finite() && job.request.temperature >= 0.0 {
        job.request.temperature
    } else {
        0.0
    };
    let effective_seed = match job.request.seed {
        Some(s) => Some(s as u64),
        None if effective_temp > 0.0 => Some(next_unseeded_runner_seed()),
        None => None,
    };

    let mut runner_req = RunnerGenerateRequest {
        cmd: "generate".to_owned(),
        id: 0,
        prompt_ids: prompt_tokens.clone(),
        max_tokens: max_out,
        temperature: effective_temp,
        top_k: job.request.top_k.unwrap_or(0),
        top_p: if job.request.top_p.is_finite() {
            job.request.top_p.clamp(0.0, 1.0)
        } else {
            1.0
        },
        min_p,
        seed: effective_seed,
        stop: job.request.stop.clone(),
        repetition_penalty: extract_optional_finite_f64(&job.request.extra, "repetition_penalty"),
        presence_penalty: extract_optional_finite_f64(&job.request.extra, "presence_penalty"),
        frequency_penalty: extract_optional_finite_f64(&job.request.extra, "frequency_penalty"),
        reasoning_effort: resolved_effort,
        cached_prefix_tokens: requested_cached_prefix_tokens,
        prefix_block_hashes,
        checkpoint_id: radix_hit.as_ref().map(|h| h.checkpoint_id),
        checkpoint_tokens: radix_hit
            .as_ref()
            .map(|h| h.matched_tokens.min(input_tokens.saturating_sub(1))),
        slot_affinity: radix_hit.as_ref().and_then(|h| h.slot_affinity),
        prefill_budget_tokens: None,
        sys_ckpt_ends,
        fence_generation: Some(runner_gen),
        prefill_budget_config: effective_prefill_budget_cfg,
        vocab_bitmask,
        levers: request_levers,
        steer: extract_optional_steer_flag(&job.request.extra),
        patch: extract_optional_patch_selector(&job.request.extra),
        ..RunnerGenerateRequest::default()
    };

    crate::dsv41_media::apply_to_runner_request(&mut runner_req, vision_stage.as_ref());
    // Submit to runner BEFORE emitting GenerationEvent::Started ([B-P2-3]); race against client
    // disconnect so a gone HTTP client never remains queued inside the FIFO slot gate (`P2-3`).
    let submit_res = tokio::select! {
        biased;
        () = job.events.closed() => {
            if let Ok(mut a) = paged_kv.lock() {
                let _ = a.release_request(req_num);
            }
            if let Ok(mut r) = dp_router.lock() {
                r.complete(routed_dp);
            }
            return;
        }
        res = bridge.submit(runner_req) => res,
    };
    let mut stream = match submit_res {
        Ok(s) => s,
        Err(message) => {
            if let Ok(mut a) = paged_kv.lock() {
                let _ = a.release_request(req_num);
            }
            if let Ok(mut r) = dp_router.lock() {
                r.complete(routed_dp);
            }
            let _ = job.events.send(GenerationEvent::Error { message }).await;
            return;
        }
    };
    // Use exact generation recorded under `submit()`'s admission lock (Audit #38b NIT 2).
    let admitted_gen = stream.admitted_generation();
    runner_ck_guard.generation = admitted_gen;

    if !send_client_event(
        &job.events,
        GenerationEvent::Started {
            input_tokens,
            cached_tokens: 0,
        },
        client_send_timeout,
    )
    .await
    {
        stream.cancel();
        if let Ok(mut a) = paged_kv.lock() {
            let _ = a.release_request(req_num);
        }
        if let Ok(mut r) = dp_router.lock() {
            r.complete(routed_dp);
        }
        return;
    }

    let disable_tools = tool_choice_is_none(&job.request.extra);
    let tc_format = if disable_tools {
        ToolCallFormat::Disabled
    } else {
        select_tool_call_format(&spec)
    };
    let mut opt_decoder = tokenizer.new_stream_decoder().ok().flatten();
    let mut tag_parser = StreamingTagParser::with_tools(job.request.tools.clone(), tc_format);
    if crate::dsv41_serve::is_dsv41_spec(&spec) && tc_format != ToolCallFormat::Disabled {
        tag_parser.enable_dsml();
    }
    let mut stop_filter = StopHoldbackFilter::new(job.request.stop.clone(), eos_token_ids.clone());
    // P2-12: Apply user stop_sequences strictly to visible text (NOT inside reasoning traces),
    // while still checking EOS token IDs inside reasoning.
    let mut reasoning_stop_filter = StopHoldbackFilter::new(Vec::new(), eos_token_ids.clone());
    let mut token_guard = TokenStreamGuard::new(spec.vocab_size, max_repeat_window);

    let mut sent_first_token = false;
    let mut ttft_ms = 0.0f64;
    let mut output_tokens = 0usize;
    let mut hit_eos = false;
    let mut hit_length = false;
    let mut matched_stop_seq: Option<String> = None;
    let mut stream_err: Option<String> = None;
    let mut cancelled_by_client = false;
    let mut started_tool_indices = BTreeSet::new();
    let mut saw_done = false;
    let mut await_trailing_done = false;

    loop {
        let next_ev = tokio::select! {
            biased;
            () = job.events.closed() => {
                cancelled_by_client = true;
                stream.cancel();
                break;
            }
            ev = stream.recv() => ev,
        };
        let Some(ev) = next_ev else {
            break;
        };
        // NIT-38c-a: Arm `runner_ck_guard` BEFORE checking `ev.error` so an error frame carrying
        // a saved `checkpoint_id` (nested in `stats` or flat top-level) is always evicted on drop.
        if let Some(ck_id) = ev
            .stats
            .as_ref()
            .and_then(|s| s.checkpoint_id)
            .or(ev.checkpoint_id)
            .filter(|&id| id != 0)
        {
            runner_saved_checkpoint_id = Some(ck_id);
            runner_ck_guard.arm(ck_id);
        }
        if let Some(err) = ev.error {
            stream_err = Some(err);
            break;
        }
        if let Some(ref st) = ev.stats {
            if st.prefix_prefill_skipped == Some(true)
                && let Some(ct) = st.cached_tokens
            {
                actual_cached_tokens = ct.min(input_tokens.saturating_sub(1));
            }
            if let Some(ck_toks) = st.checkpoint_tokens
                && ck_toks > 0
            {
                runner_saved_checkpoint_tokens = Some(ck_toks);
            }
            if let Some(ck_bytes) = st.checkpoint_bytes
                && ck_bytes > 0
            {
                runner_saved_checkpoint_bytes = Some(ck_bytes);
            }
            if let Some(sid) = st.slot_id {
                runner_saved_slot_id = Some(sid);
            }
            if let Some(dsa) = st.dsa_kpool_saved {
                runner_saved_dsa_kpool = dsa;
            }
            if let Some(sc) = st.spec_compatible {
                runner_saved_spec_compat = sc;
            }
            telemetry.record_spec_step_stats(st.draft_k, st.accepted_drafts, st.step_ms);
            if let Some(dk) = st.draft_k
                && adaptive_curve_k_enabled
                && let (Some(acc), Some(ms)) = (st.accepted_drafts, st.step_ms)
                && let Ok(mut ck) = curve_k.lock()
            {
                let active_b = (bridge.snapshot().inflight as usize).max(1);
                let regime = ContextRegime::classify(input_tokens + output_tokens);
                ck.record_with_regime(active_b, regime, dk, acc, ms);
            }
            if let Some(b) = st.free_hbm_bytes {
                telemetry.set_reported_free_hbm_bytes(b);
            } else if let Some(g) = st.free_hbm_gib
                && g.is_finite()
                && g >= 0.0
            {
                telemetry.set_reported_free_hbm_bytes((g * (BYTES_PER_GIB as f64)).round() as u64);
            }
            if let Some(t) = st.ttft_ms
                && t.is_finite()
                && t >= 0.0
                && ttft_ms == 0.0
            {
                ttft_ms = t;
            }
        }

        if let Err(abort) = token_guard.check_token(ev.tok, ev.prob, ev.logprob, ev.score_nan) {
            match abort {
                TokenGuardAbort::NonFiniteScore(_) | TokenGuardAbort::OutOfVocab { .. } => {
                    telemetry.nan_guard_aborts.fetch_add(1, Ordering::Relaxed);
                }
                TokenGuardAbort::RepetitionLoop { .. } => {
                    telemetry.repeat_loop_aborts.fetch_add(1, Ordering::Relaxed);
                }
            }
            stream.cancel();
            stream_err = Some(abort.to_string());
            break;
        }

        if let Some(raw_tok) = ev.tok {
            let tok_u32 = raw_tok as u32;
            if eos_token_ids.contains(&tok_u32) {
                telemetry.eos_token_halts.fetch_add(1, Ordering::Relaxed);
                if !ev.done {
                    await_trailing_done = true;
                }
                saw_done = true;
                break;
            }
        }

        if let Some(tc) = ev.tool_call {
            if !disable_tools {
                if !sent_first_token {
                    sent_first_token = true;
                    ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
                    if !send_client_event(
                        &job.events,
                        GenerationEvent::FirstToken,
                        client_send_timeout,
                    )
                    .await
                    {
                        cancelled_by_client = true;
                        stream.cancel();
                        break;
                    }
                    metrics.observe_first_token(start.elapsed().as_secs_f64());
                }
                if started_tool_indices.insert(tc.index) {
                    let id = tc
                        .id
                        .filter(|s| is_valid_tool_call_id(s))
                        .unwrap_or_else(next_unique_tool_call_id);
                    let name = tc.name.unwrap_or_else(|| "function".to_owned());
                    if !send_client_event(
                        &job.events,
                        GenerationEvent::ToolCallStart {
                            index: tc.index,
                            id,
                            name,
                        },
                        client_send_timeout,
                    )
                    .await
                    {
                        cancelled_by_client = true;
                        stream.cancel();
                        break;
                    }
                }
                if let Some(arg_delta) = tc.arguments_delta
                    && !arg_delta.is_empty()
                    && !send_client_event(
                        &job.events,
                        GenerationEvent::ToolCallArgumentsDelta {
                            index: tc.index,
                            delta: arg_delta,
                        },
                        client_send_timeout,
                    )
                    .await
                {
                    cancelled_by_client = true;
                    stream.cancel();
                    break;
                }
            }
            // P2-3: still count suppressed tool_use tokens when tool_choice is "none".
            output_tokens += 1;
        } else {
            // Note: live banz_glm53_runner emits `"text":""` alongside `"tok": id`; treat empty
            // string as absent so the HF incremental stream decoder runs on every token!
            let piece = if let Some(t) = ev.text.filter(|s| !s.is_empty()) {
                t
            } else if let Some(raw_tok) = ev.tok
                && let Some(dec) = opt_decoder.as_mut()
            {
                match dec.push_text_only(raw_tok as u32) {
                    Ok(s) => s,
                    Err(e) => {
                        stream.cancel();
                        stream_err = Some(e);
                        break;
                    }
                }
            } else {
                String::new()
            };

            let counted_step = ev.tok.is_some() || !piece.is_empty();
            if counted_step {
                output_tokens += 1;
                telemetry.steps_executed.fetch_add(1, Ordering::Relaxed);
                telemetry.total_rows_executed.fetch_add(1, Ordering::Relaxed);
                if !sent_first_token {
                    sent_first_token = true;
                    ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
                    if !send_client_event(
                        &job.events,
                        GenerationEvent::FirstToken,
                        client_send_timeout,
                    )
                    .await
                    {
                        cancelled_by_client = true;
                        stream.cancel();
                        break;
                    }
                    metrics.observe_first_token(start.elapsed().as_secs_f64());
                }
            }

            if !piece.is_empty() {
                let deltas = if ev.is_thinking == Some(true) {
                    tag_parser.push_thinking(&piece)
                } else {
                    tag_parser.push(&piece)
                };
                for d in deltas {
                    match d {
                        ParsedStreamDelta::Reasoning(r) => {
                            let step = if let Some(rt) = ev.tok {
                                reasoning_stop_filter.push_token_and_text(rt as u32, &r)
                            } else {
                                reasoning_stop_filter.push_text(&r)
                            };
                            if !step.emit.is_empty()
                                && !send_client_event(
                                    &job.events,
                                    GenerationEvent::ReasoningDelta(step.emit),
                                    client_send_timeout,
                                )
                                .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                            if let Some(reason) = step.stopped {
                                match reason {
                                    StopReason::StopString(seq) => {
                                        matched_stop_seq = Some(seq);
                                        telemetry
                                            .stop_string_halts
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                    StopReason::EosToken(_) => {
                                        if counted_step {
                                            output_tokens = output_tokens.saturating_sub(1);
                                        }
                                        hit_eos = true;
                                        telemetry
                                            .eos_token_halts
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                if !ev.done {
                                    if hit_eos {
                                        await_trailing_done = true;
                                    } else {
                                        stream.cancel();
                                    }
                                }
                                saw_done = true;
                                break;
                            }
                        }
                        ParsedStreamDelta::ToolCallStart { index, id, name } => {
                            let r_tail = reasoning_stop_filter.finish();
                            if !r_tail.is_empty()
                                && !send_client_event(
                                    &job.events,
                                    GenerationEvent::ReasoningDelta(r_tail),
                                    client_send_timeout,
                                )
                                .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                            let t_tail = stop_filter.finish();
                            if !t_tail.is_empty()
                                && !send_client_event(
                                    &job.events,
                                    GenerationEvent::TextDelta {
                                        delta: t_tail,
                                        logprobs: Vec::new(),
                                    },
                                    client_send_timeout,
                                )
                                .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                            started_tool_indices.insert(index);
                            if !send_client_event(
                                &job.events,
                                GenerationEvent::ToolCallStart { index, id, name },
                                client_send_timeout,
                            )
                            .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                        }
                        ParsedStreamDelta::ToolCallArgumentsDelta { index, delta } => {
                            if !delta.is_empty()
                                && !send_client_event(
                                    &job.events,
                                    GenerationEvent::ToolCallArgumentsDelta { index, delta },
                                    client_send_timeout,
                                )
                                .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                        }
                        ParsedStreamDelta::ToolCall {
                            index,
                            id,
                            name,
                            arguments,
                        } => {
                            let r_tail = reasoning_stop_filter.finish();
                            if !r_tail.is_empty()
                                && !send_client_event(
                                    &job.events,
                                    GenerationEvent::ReasoningDelta(r_tail),
                                    client_send_timeout,
                                )
                                .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                            let t_tail = stop_filter.finish();
                            if !t_tail.is_empty()
                                && !send_client_event(
                                    &job.events,
                                    GenerationEvent::TextDelta {
                                        delta: t_tail,
                                        logprobs: Vec::new(),
                                    },
                                    client_send_timeout,
                                )
                                .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                            started_tool_indices.insert(index);
                            if !send_client_event(
                                &job.events,
                                GenerationEvent::ToolCallStart { index, id, name },
                                client_send_timeout,
                            )
                            .await
                                || !send_client_event(
                                    &job.events,
                                    GenerationEvent::ToolCallArgumentsDelta {
                                        index,
                                        delta: arguments,
                                    },
                                    client_send_timeout,
                                )
                                .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                        }
                        ParsedStreamDelta::Text(txt) => {
                            let r_tail = reasoning_stop_filter.finish();
                            if !r_tail.is_empty()
                                && !send_client_event(
                                    &job.events,
                                    GenerationEvent::ReasoningDelta(r_tail),
                                    client_send_timeout,
                                )
                                .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                            let step = if let Some(rt) = ev.tok {
                                stop_filter.push_token_and_text(rt as u32, &txt)
                            } else {
                                stop_filter.push_text(&txt)
                            };
                            if !step.emit.is_empty()
                                && !send_client_event(
                                    &job.events,
                                    GenerationEvent::TextDelta {
                                        delta: step.emit,
                                        logprobs: Vec::new(),
                                    },
                                    client_send_timeout,
                                )
                                .await
                            {
                                cancelled_by_client = true;
                                stream.cancel();
                                break;
                            }
                            if let Some(reason) = step.stopped {
                                match reason {
                                    StopReason::StopString(seq) => {
                                        matched_stop_seq = Some(seq);
                                        telemetry
                                            .stop_string_halts
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                    StopReason::EosToken(_) => {
                                        if counted_step {
                                            output_tokens = output_tokens.saturating_sub(1);
                                        }
                                        hit_eos = true;
                                        telemetry
                                            .eos_token_halts
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                if !ev.done {
                                    if hit_eos {
                                        await_trailing_done = true;
                                    } else {
                                        stream.cancel();
                                    }
                                }
                                saw_done = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        if cancelled_by_client || matched_stop_seq.is_some() || hit_eos {
            break;
        }
        if ev.done {
            saw_done = true;
            if ev.finish_reason.as_deref() == Some("length") {
                hit_length = true;
            }
            if let Some(ref st) = ev.stats
                && let Some(ot) = st.output_tokens
            {
                output_tokens = ot;
            }
            break;
        }
        if output_tokens >= max_out {
            hit_length = true;
            await_trailing_done = true;
            saw_done = true;
            break;
        }
    }

    // Pass-7 (TP1 P2 #7 / TP2 S4B): When a v2 runner emits the final EOS / `max_out` token with
    // `done=false` immediately followed by a separate `{"event":"done","checkpoint_id":...}` frame,
    // wait for that terminal frame (returns in < 0.2 ms when already flushed). A worker that is
    // reading another long chat sends it seconds later; giving up then costs a full reread
    // instead of calling `stream.cancel()` prematurely. Eliminates spurious `requests_cancelled`
    // and `late_checkpoint_evictions` so `radix_prefix` indexes completed bit-63 checkpoints!
    if await_trailing_done && !cancelled_by_client && stream_err.is_none() {
        const TRAILING_DONE_GRACE: Duration = Duration::from_secs(20);
        let grace_deadline = tokio::time::Instant::now() + TRAILING_DONE_GRACE;
        let mut got_trailing_done = false;
        'trailing_done: loop {
            let rem = grace_deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                break 'trailing_done;
            }
            let next_trail = tokio::select! {
                biased;
                () = job.events.closed() => {
                    cancelled_by_client = true;
                    break 'trailing_done;
                }
                res = tokio::time::timeout(rem, stream.recv()) => match res {
                    Ok(opt) => opt,
                    Err(_) => break 'trailing_done,
                }
            };
            let Some(tev) = next_trail else {
                got_trailing_done = true;
                break 'trailing_done;
            };
            if let Some(ck_id) = tev
                .stats
                .as_ref()
                .and_then(|s| s.checkpoint_id)
                .or(tev.checkpoint_id)
                .filter(|&id| id != 0)
            {
                runner_saved_checkpoint_id = Some(ck_id);
                runner_ck_guard.arm(ck_id);
            }
            if tev.error.is_some() {
                // Request already delivered EOS / `max_out`; keep `runner_ck_guard` armed to evict
                // any checkpoint carried on the trailing error frame without indexing it.
                runner_saved_checkpoint_id = None;
                got_trailing_done = true;
                break 'trailing_done;
            }
            if tev.done {
                if let Some(ref st) = tev.stats {
                    if st.prefix_prefill_skipped == Some(true)
                        && let Some(ct) = st.cached_tokens
                    {
                        actual_cached_tokens = ct.min(input_tokens.saturating_sub(1));
                    }
                    if let Some(ck_toks) = st.checkpoint_tokens
                        && ck_toks > 0
                    {
                        runner_saved_checkpoint_tokens = Some(ck_toks);
                    }
                    if let Some(ck_bytes) = st.checkpoint_bytes
                        && ck_bytes > 0
                    {
                        runner_saved_checkpoint_bytes = Some(ck_bytes);
                    }
                    if let Some(sid) = st.slot_id {
                        runner_saved_slot_id = Some(sid);
                    }
                    if let Some(dsa) = st.dsa_kpool_saved {
                        runner_saved_dsa_kpool = dsa;
                    }
                    if let Some(sc) = st.spec_compatible {
                        runner_saved_spec_compat = sc;
                    }
                    telemetry.record_spec_step_stats(st.draft_k, st.accepted_drafts, st.step_ms);
                    if let Some(dk) = st.draft_k
                        && adaptive_curve_k_enabled
                        && let (Some(acc), Some(ms)) = (st.accepted_drafts, st.step_ms)
                        && let Ok(mut ck) = curve_k.lock()
                    {
                        let active_b = (bridge.snapshot().inflight as usize).max(1);
                        let regime = ContextRegime::classify(input_tokens + output_tokens);
                        ck.record_with_regime(active_b, regime, dk, acc, ms);
                    }
                    if let Some(b) = st.free_hbm_bytes {
                        telemetry.set_reported_free_hbm_bytes(b);
                    } else if let Some(g) = st.free_hbm_gib
                        && g.is_finite()
                        && g >= 0.0
                    {
                        telemetry.set_reported_free_hbm_bytes((g * 1_073_741_824.0) as u64);
                    }
                }
                got_trailing_done = true;
                break 'trailing_done;
            }
        }
        if !got_trailing_done {
            stream.cancel();
        }
    }

    if let Ok(mut a) = paged_kv.lock() {
        if stream_err.is_none() && !cancelled_by_client && aligned_prefix > 0 {
            a.commit_prefix_blocks(req_num, &prompt_tokens);
        }
        let _ = a.release_request(req_num);
    }
    if let Ok(mut r) = dp_router.lock() {
        r.complete(routed_dp);
    }

    if cancelled_by_client {
        sync_dp_telemetry_from(&dp_router, &telemetry);
        let _ = metrics.publish(vec![telemetry.encode_prometheus_snapshot()]);
        return;
    }

    if let Some(message) = stream_err {
        sync_dp_telemetry_from(&dp_router, &telemetry);
        let _ = metrics.publish(vec![telemetry.encode_prometheus_snapshot()]);
        let _ = send_client_event(
            &job.events,
            GenerationEvent::Error { message },
            client_send_timeout,
        )
        .await;
        return;
    }

    if !saw_done {
        sync_dp_telemetry_from(&dp_router, &telemetry);
        let _ = metrics.publish(vec![telemetry.encode_prometheus_snapshot()]);
        let _ = send_client_event(
            &job.events,
            GenerationEvent::Error {
                message: "runner stream ended prematurely without done=true".to_owned(),
            },
            client_send_timeout,
        )
        .await;
        return;
    }

    if !sent_first_token {
        ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
        let _ = send_client_event(&job.events, GenerationEvent::FirstToken, client_send_timeout)
            .await;
        metrics.observe_first_token(start.elapsed().as_secs_f64());
    }

    let mut had_incomplete_tool = false;
    if matched_stop_seq.is_none() {
        let mut final_deltas = Vec::new();
        if let Some(dec) = opt_decoder.as_mut()
            && let Ok(decoded_tail) = dec.finish()
            && !decoded_tail.is_empty()
        {
            final_deltas.extend(tag_parser.push(&decoded_tail));
        }
        // P1-3: capture whether a <tool_call> block remained open/incomplete before finish().
        had_incomplete_tool = tag_parser.has_incomplete_tool_call();
        final_deltas.extend(tag_parser.finish());
        for d in final_deltas {
            match d {
                ParsedStreamDelta::Reasoning(r) => {
                    let step = reasoning_stop_filter.push_text(&r);
                    if !step.emit.is_empty()
                        && !send_client_event(
                            &job.events,
                            GenerationEvent::ReasoningDelta(step.emit),
                            client_send_timeout,
                        )
                        .await
                    {
                        return;
                    }
                }
                ParsedStreamDelta::Text(txt) => {
                    // When truncated mid-<tool_call> (by max_tokens or early EOS) before ToolCallStart
                    // emitted, do not leak an unclosed raw `<tool_call>...` prefix into visible prose (P1-3 / NIT 2).
                    if had_incomplete_tool && txt.starts_with("<tool_call>") {
                        continue;
                    }
                    let r_tail = reasoning_stop_filter.finish();
                    if !r_tail.is_empty()
                        && !send_client_event(
                            &job.events,
                            GenerationEvent::ReasoningDelta(r_tail),
                            client_send_timeout,
                        )
                        .await
                    {
                        return;
                    }
                    let step = stop_filter.push_text(&txt);
                    if !step.emit.is_empty()
                        && !send_client_event(
                            &job.events,
                            GenerationEvent::TextDelta {
                                delta: step.emit,
                                logprobs: Vec::new(),
                            },
                            client_send_timeout,
                        )
                        .await
                    {
                        return;
                    }
                    if let Some(StopReason::StopString(seq)) = step.stopped {
                        matched_stop_seq = Some(seq);
                        telemetry.stop_string_halts.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                }
                ParsedStreamDelta::ToolCallStart { index, id, name } => {
                    let r_tail = reasoning_stop_filter.finish();
                    if !r_tail.is_empty()
                        && !send_client_event(
                            &job.events,
                            GenerationEvent::ReasoningDelta(r_tail),
                            client_send_timeout,
                        )
                        .await
                    {
                        return;
                    }
                    let t_tail = stop_filter.finish();
                    if !t_tail.is_empty()
                        && !send_client_event(
                            &job.events,
                            GenerationEvent::TextDelta {
                                delta: t_tail,
                                logprobs: Vec::new(),
                            },
                            client_send_timeout,
                        )
                        .await
                    {
                        return;
                    }
                    if !send_client_event(
                        &job.events,
                        GenerationEvent::ToolCallStart { index, id, name },
                        client_send_timeout,
                    )
                    .await
                    {
                        return;
                    }
                }
                ParsedStreamDelta::ToolCallArgumentsDelta { index, delta } => {
                    if !delta.is_empty()
                        && !send_client_event(
                            &job.events,
                            GenerationEvent::ToolCallArgumentsDelta { index, delta },
                            client_send_timeout,
                        )
                        .await
                    {
                        return;
                    }
                }
                ParsedStreamDelta::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                } => {
                    if !send_client_event(
                        &job.events,
                        GenerationEvent::ToolCallStart { index, id, name },
                        client_send_timeout,
                    )
                    .await
                        || !send_client_event(
                            &job.events,
                            GenerationEvent::ToolCallArgumentsDelta {
                                index,
                                delta: arguments,
                            },
                            client_send_timeout,
                        )
                        .await
                    {
                        return;
                    }
                }
            }
        }
        if matched_stop_seq.is_none() {
            let r_tail = reasoning_stop_filter.finish();
            if !r_tail.is_empty()
                && !send_client_event(
                    &job.events,
                    GenerationEvent::ReasoningDelta(r_tail),
                    client_send_timeout,
                )
                .await
            {
                return;
            }
            let tail = stop_filter.finish();
            if !tail.is_empty()
                && !send_client_event(
                    &job.events,
                    GenerationEvent::TextDelta {
                        delta: tail,
                        logprobs: Vec::new(),
                    },
                    client_send_timeout,
                )
                .await
            {
                return;
            }
        }
    }

    if aligned_prefix > 0
        && let Ok(mut pc) = prefix_cache.lock()
    {
        let blk_id = next_kv_block_id.fetch_add(1, Ordering::Relaxed);
        pc.insert_prefix_tokens(session_id, &prompt_tokens, blk_id, blk_id, false);
        telemetry
            .prefix_cache_entries
            .store(pc.len() as u64, Ordering::Relaxed);
        telemetry
            .prefix_cache_supersedes
            .store(pc.total_supersedes, Ordering::Relaxed);
    }

    // P6-18 / P1-1 / P1-2 / P1-3 / P2-6 / P2-8: Release pin before inserting so LRU can evict if
    // needed. Refuse oversized `checkpoint_tokens > prompt_tokens.len()`. Disarm `runner_ck_guard`
    // ONLY if `insert_for_gen` returns `checkpoint_id == Some(saved_ck_id)`; otherwise Drop emits
    // `evict_slot_for_gen(saved_ck_id, admitted_gen)` automatically with zero HBM leak!
    drop(_radix_pin_guard);
    let caps = bridge.protocol_caps();
    if caps.continuous_batching
        && caps.prefix_checkpoints
        && bridge.generation() == admitted_gen
        && let Some(saved_ck_id) = runner_saved_checkpoint_id
        && !prompt_tokens.is_empty()
    {
        let ck_len_opt = match runner_saved_checkpoint_tokens {
            Some(t) if t > prompt_tokens.len() => None, // P2-6: never clamp output-contaminated checkpoint!
            Some(t) => Some(t),
            None => Some(prompt_tokens.len()),
        };
        if let Some(ck_len) = ck_len_opt {
            enum RadixInsertOutcome {
                AlreadyEvictedByRunner,
                Attempted {
                    res: RadixInsertResult,
                    still_indexed: bool,
                },
            }
            let ck_slice = &prompt_tokens[..ck_len];
            let est_bytes = runner_saved_checkpoint_bytes.unwrap_or_else(|| {
                (ck_slice.len() as u64)
                    .saturating_mul(estimate_model_kv_bytes_per_token(&spec))
                    .max(256)
            });
            // Check `was_checkpoint_evicted_for_gen` strictly INSIDE the
            // `radix_prefix` mutex! Because the stdout thread inserts into `recent_runner_evictions`
            // and releases that mutex BEFORE invoking the callback that acquires `radix_prefix`,
            // lock order is strictly acyclic (`radix_prefix` -> `recent_runner_evictions`) and a
            // concurrent `checkpoint_evicted` either causes this insert to skip cleanly OR acquires
            // `radix_prefix` after this insert and removes the entry (zero dead entries).
            let insert_outcome = telemetry.radix_prefix.lock().ok().map(|mut rt| {
                if bridge.was_checkpoint_evicted_for_gen(saved_ck_id, admitted_gen) {
                    return RadixInsertOutcome::AlreadyEvictedByRunner;
                }
                let res = rt.insert_for_gen(
                    RadixInsertRequest {
                        tokens: ck_slice,
                        checkpoint_id: Some(saved_ck_id),
                        slot_affinity: runner_saved_slot_id,
                        estimated_bytes: est_bytes,
                        session_id,
                        now_ms: unix_now_ms(),
                        spec_compatible: runner_saved_spec_compat,
                        dsa_kpool_saved: runner_saved_dsa_kpool,
                    },
                    admitted_gen,
                );
                let still_indexed = rt.contains_checkpoint_for_gen(saved_ck_id, admitted_gen);
                RadixInsertOutcome::Attempted { res, still_indexed }
            });
            match insert_outcome {
                Some(RadixInsertOutcome::AlreadyEvictedByRunner) => {
                    runner_ck_guard.disarm();
                }
                Some(RadixInsertOutcome::Attempted { res, still_indexed }) => {
                    // P2-N2: Disarm if inserted OR if the tree still indexes `saved_ck_id` at another path.
                    if res.checkpoint_id == Some(saved_ck_id) || still_indexed {
                        runner_ck_guard.disarm();
                    }
                    if let Some(old_id) = res.replaced_checkpoint_id {
                        let _ = bridge.evict_slot_for_gen(old_id, admitted_gen);
                    }
                    for victim in res.evicted {
                        let _ = bridge.evict_slot_for_gen(victim.checkpoint_id, admitted_gen);
                    }
                }
                None => {}
            }
        }
    }
    drop(runner_ck_guard);

    // P1-3: Never report stop_reason="tool_use" / finish_reason="tool_calls" when a tool call
    // ended incomplete/truncated (report FinishReason::Length -> "max_tokens" / "length").
    let reason = if matched_stop_seq.is_some() {
        FinishReason::Stop
    } else if hit_length || had_incomplete_tool || output_tokens >= max_out {
        FinishReason::Length
    } else {
        FinishReason::Stop
    };
    if let Some(seq) = matched_stop_seq {
        let _ = send_client_event(
            &job.events,
            GenerationEvent::StopSequence(seq),
            client_send_timeout,
        )
        .await;
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let uncached_runner_tokens = input_tokens.saturating_sub(actual_cached_tokens).max(1);
    telemetry.record_prefill_observation(uncached_runner_tokens, ttft_ms);
    telemetry.requests_completed.fetch_add(1, Ordering::Relaxed);
    metrics.observe_completed(start.elapsed().as_secs_f64());
    sync_dp_telemetry_from(&dp_router, &telemetry);
    let _ = metrics.publish(vec![telemetry.encode_prometheus_snapshot()]);

    let _ = send_client_event(
        &job.events,
        GenerationEvent::Finished {
            reason,
            input_tokens,
            cached_tokens: actual_cached_tokens,
            output_tokens,
            elapsed_ms,
            generation_elapsed_ms: (elapsed_ms - ttft_ms).max(0.01),
            time_to_first_token_ms: ttft_ms,
        },
        client_send_timeout,
    )
    .await;
}

struct BanzEngineWorker {
    spec: ModelSpec,
    reasoning_policy: ReasoningPolicy,
    base_levers: Arc<SpeedLevers>,
    strict_levers: bool,
    allow_request_levers: bool,
    client_send_timeout: Duration,
    engine: Arc<Mutex<BanzEngineHandle>>,
    runner_bridge: Option<RunnerBridge>,
    tokenizer: Arc<PromptTokenizer>,
    eos_token_ids: Vec<u32>,
    default_max_output_tokens: usize,
    enable_demo: bool,
    enable_prefix_prefill_skip: bool,
    adaptive_curve_k_enabled: bool,
    max_repeat_window: usize,
    min_free_hbm_bytes: u64,
    prompt_lookup: Option<PromptLookupDrafter>,
    scheduler: GaudiScheduler,
    continuous_sched: ContinuousBatchScheduler,
    curve_k: Arc<Mutex<CurveKEstimator>>,
    prefix_cache: Arc<Mutex<JointPrefixCache>>,
    paged_kv: Arc<Mutex<PagedKvBlockAllocator>>,
    host_kv_offload: HostKvOffloadCache,
    dp_router: Arc<Mutex<DpPrefixRouter>>,
    engram_layout: Option<ServerEngramLayout>,
    telemetry: Arc<EngineTelemetry>,
    metrics: MetricsEndpoint,
    next_req_num: u64,
    next_kv_block_id: Arc<AtomicU64>,
}

impl BanzEngineWorker {
    async fn run(mut self, mut jobs_rx: mpsc::Receiver<GenerationJob>) {
        while let Some(job) = jobs_rx.recv().await {
            self.metrics.set_queue_size(jobs_rx.len());
            if let Some(bridge) = self.runner_bridge.clone() {
                let req_num = self.next_req_num;
                self.next_req_num += 1;
                tokio::spawn(handle_runner_job(
                    req_num,
                    job,
                    bridge,
                    self.spec.clone(),
                    self.reasoning_policy.clone(),
                    Arc::clone(&self.base_levers),
                    self.strict_levers,
                    self.allow_request_levers,
                    self.client_send_timeout,
                    Arc::clone(&self.tokenizer),
                    self.eos_token_ids.clone(),
                    self.default_max_output_tokens,
                    self.enable_prefix_prefill_skip,
                    self.adaptive_curve_k_enabled,
                    self.max_repeat_window,
                    self.min_free_hbm_bytes,
                    Arc::clone(&self.curve_k),
                    Arc::clone(&self.prefix_cache),
                    Arc::clone(&self.paged_kv),
                    self.host_kv_offload.clone(),
                    Arc::clone(&self.dp_router),
                    Arc::clone(&self.telemetry),
                    self.metrics.clone(),
                    Arc::clone(&self.next_kv_block_id),
                ));
                continue;
            }
            self.handle_job(job).await;
            if let Ok(pc) = self.prefix_cache.lock() {
                self.telemetry
                    .prefix_cache_entries
                    .store(pc.len() as u64, Ordering::Relaxed);
                self.telemetry
                    .prefix_cache_supersedes
                    .store(pc.total_supersedes, Ordering::Relaxed);
            }
            self.sync_dp_telemetry();
            let _ = self
                .metrics
                .publish(vec![self.telemetry.encode_prometheus_snapshot()]);
        }
        self.telemetry.worker_alive.store(false, Ordering::Relaxed);
    }

    fn sync_dp_telemetry(&self) {
        sync_dp_telemetry_from(&self.dp_router, &self.telemetry);
    }

    async fn handle_job(&mut self, job: GenerationJob) {
        let start = Instant::now();
        let queue_s = start.saturating_duration_since(job.enqueued_at).as_secs_f64();
        self.metrics.observe_queue_time(queue_s);

        let req_num = self.next_req_num;
        self.next_req_num += 1;

        if let Err(message) = enforce_hbm_reserve(
            &self.telemetry,
            self.min_free_hbm_bytes,
            &self.paged_kv,
            &self.host_kv_offload,
        ) {
            let _ = job.events.send(GenerationEvent::Error { message }).await;
            return;
        }

        // Validate structured-output / strict tool-call fields before prompt render.
        let constraint = match StructuredOutputConstraint::from_request_fields(
            &job.request.tools,
            &job.request.extra,
        ) {
            Ok(c) => c,
            Err(message) => {
                let _ = job.events.send(GenerationEvent::Error { message }).await;
                return;
            }
        };

        // P0-6: Render model-appropriate chat template preserving system/role turns & reasoning policy.
        let rendered_prompt =
            match render_chat_prompt_with_policy(&self.spec, &job.request, &self.reasoning_policy) {
                Ok(p) => p,
                Err(message) => {
                    let _ = job.events.send(GenerationEvent::Error { message }).await;
                    return;
                }
            };
        if let Some(constraint) = constraint {
            let allow_think = self.reasoning_policy.force_thinking
                || self.reasoning_policy.default_effort != ReasoningEffortLevel::Off;
            let starts_in_thinking =
                prompt_opens_unclosed_thinking(&rendered_prompt.rendered_text());
            let bm = self.tokenizer.build_initial_vocab_bitmask_with_thinking(
                self.spec.vocab_size,
                constraint,
                &self.eos_token_ids,
                allow_think,
                starts_in_thinking,
            );
            self.telemetry
                .bitmask_requests_total
                .fetch_add(1, Ordering::Relaxed);
            self.telemetry
                .bitmask_words_emitted_total
                .fetch_add(u64::from(bm.mask_words), Ordering::Relaxed);
        }
        // P0-5: Propagate tokenizer encode errors as request errors (never silent `[16]`).
        let prompt_tokens = match self.tokenizer.encode_prompt(&rendered_prompt) {
            Ok(ids) => ids,
            Err(message) => {
                let _ = job.events.send(GenerationEvent::Error { message }).await;
                return;
            }
        };
        let input_tokens = prompt_tokens.len().max(1);

        // P1-16 & P1-17: Rolling per-128-block prefix hashes + stable session_id (NOT req_num!).
        let aligned_prefix = JointPrefixCache::align_prefix_tokens(input_tokens);
        let rolling_hashes = compute_rolling_block_hashes(&prompt_tokens);
        let session_id = derive_session_id(&job.request, &prompt_tokens);
        // Anchor DP replica affinity on the first canonical block so multi-turn follow-ups land on the warm replica.
        let dp_affinity_key = rolling_hashes.first().map(|d| d.derive_u64_key());

        // Route via DpPrefixRouter (affinity on rolling 128-token prefix hash or explicit DP rank)
        let dp_route_res = {
            let guard = self
                .dp_router
                .lock()
                .map_err(|_| "dp_router mutex poisoned".to_owned());
            guard.and_then(|mut r| {
                r.route(dp_affinity_key, job.request.routed_dp_rank)
                    .map_err(|e| e.to_string())
            })
        };
        let routed_dp = match dp_route_res {
            Ok(dp) => dp,
            Err(message) => {
                let _ = job.events.send(GenerationEvent::Error { message }).await;
                return;
            }
        };

        // Longest-prefix match with exact token equality verification (eliminates follow-up misses & collision aliasing).
        let lookup_cached_tokens = self
            .prefix_cache
            .lock()
            .ok()
            .and_then(|mut pc| {
                pc.lookup_longest_prefix(&prompt_tokens)
                    .map(|hit| hit.aligned_tokens)
            })
            .unwrap_or(0);
        self.telemetry
            .record_prefix_cache_lookup(input_tokens, lookup_cached_tokens);
        let max_out = resolve_max_output_tokens(
            job.request.max_output_tokens,
            self.default_max_output_tokens,
            self.spec.max_context_tokens,
            input_tokens,
        );
        self.telemetry
            .last_resolved_max_output_tokens
            .store(max_out as u64, Ordering::Relaxed);

        let allocated_kv = self.paged_kv.lock().ok().and_then(|mut alloc| {
            alloc
                .allocate_for_request(
                    req_num,
                    &prompt_tokens,
                    input_tokens.saturating_add(max_out),
                    self.enable_prefix_prefill_skip,
                    Some(&self.host_kv_offload),
                )
                .ok()
        });

        // Track C R1 (HIGH): default `enable_prefix_prefill_skip` stays `false` so lookup hits
        // are tracked for telemetry only unless explicitly opted in (`prefix_prefill_skip=on`).
        let cached_prefix_tokens = if self.enable_prefix_prefill_skip {
            let paged_cached = allocated_kv
                .as_ref()
                .map_or(0, |k| k.cached_prefix_tokens);
            if let Some(ref k) = allocated_kv
                && k.shared_prefix_blocks > 0
            {
                self.telemetry
                    .paged_kv_prefix_block_hits
                    .fetch_add(k.shared_prefix_blocks as u64, Ordering::Relaxed);
            }
            lookup_cached_tokens.max(paged_cached)
        } else {
            0
        };
        let uncached_tokens = input_tokens.saturating_sub(cached_prefix_tokens).max(1);
        // P2-11: Apply `AutoProfileLookup` / heuristic fallback on the FFI job path too.
        let topo_label = format!("tp{}", self.telemetry.world_size.max(1));
        let auto_sel = resolve_auto_profile_or_fallback(
            self.telemetry.auto_profile_lookup.as_deref(),
            &self.spec.model_id,
            &topo_label,
            self.telemetry.world_size.max(1),
            1,
            input_tokens,
            Some(&self.base_levers),
        );
        let resolved_chunk = match self.telemetry.auto_profile_lookup.as_deref() {
            Some(tbl) => {
                tbl.resolve_prefill_chunk(
                    &self.spec.model_id,
                    &topo_label,
                    self.telemetry.world_size.max(1),
                    1,
                    uncached_tokens,
                    cached_prefix_tokens > 0,
                )
                .0
            }
            None => auto_sel.chunk,
        };
        // P2-N4: Record recommendations strictly in `last_auto_profile_*` without overwriting
        // runner-measured `last_draft_k`!
        self.telemetry
            .last_auto_profile_k
            .store(auto_sel.k as u32, Ordering::Relaxed);
        self.telemetry
            .last_auto_profile_chunk
            .store(resolved_chunk as u64, Ordering::Relaxed);

        let now_ms = unix_now_ms();
        self.scheduler.enqueue(PendingRequest {
            req_id: req_num,
            prompt_tokens: input_tokens,
            uncached_tokens,
            arrival_ms: now_ms,
        });
        let _ = self.continuous_sched.enqueue_request(
            req_num,
            input_tokens,
            cached_prefix_tokens,
            now_ms,
        );
        let _ = self.continuous_sched.plan_next_step(now_ms);

        let _ = job
            .events
            .send(GenerationEvent::Started {
                input_tokens,
                cached_tokens: cached_prefix_tokens,
            })
            .await;

        let temperature = if job.request.temperature.is_finite() && job.request.temperature >= 0.0 {
            job.request.temperature as f32
        } else {
            0.0
        };
        let seed = job.request.seed.map_or(req_num, |s| s as u64);

        let execution_result = match self.spec.decode_loop {
            DecodeLoopMode::BlockDiffusion => {
                self.execute_block_diffusion(&prompt_tokens, max_out, now_ms)
                    .await
            }
            DecodeLoopMode::Autoregressive | DecodeLoopMode::Speculative { .. } => {
                if self.enable_demo {
                    self.execute_ar_or_spec_demo(&prompt_tokens, uncached_tokens, max_out, now_ms)
                        .await
                } else {
                    self.execute_ar_or_spec_v2(
                        req_num,
                        allocated_kv.as_ref(),
                        &prompt_tokens,
                        uncached_tokens,
                        max_out,
                        now_ms,
                        temperature,
                        seed,
                        &job.request.stop,
                        &job.events,
                        start,
                    )
                    .await
                }
            }
        };

        let _ = self.continuous_sched.finish_request(req_num);
        let _ = self.continuous_sched.cancel_request(req_num);
        if let Ok(mut alloc) = self.paged_kv.lock() {
            if execution_result.is_ok() && aligned_prefix > 0 {
                alloc.commit_prefix_blocks(req_num, &prompt_tokens);
            }
            let _ = alloc.release_request(req_num);
        }
        if let Ok(mut r) = self.dp_router.lock() {
            r.complete(routed_dp);
        }

        match execution_result {
            Ok(gen_out) => {
                if aligned_prefix > 0
                    && let Ok(mut pc) = self.prefix_cache.lock()
                {
                    let blk_id = self.next_kv_block_id.fetch_add(1, Ordering::Relaxed);
                    pc.insert_prefix_tokens(
                        session_id,
                        &prompt_tokens,
                        blk_id,
                        blk_id,
                        false,
                    );
                }

                let (matched_stop_seq, hit_eos, reported_output_tokens) = if gen_out.already_streamed
                {
                    (
                        gen_out.matched_stop_seq,
                        gen_out.eos_hit,
                        gen_out.output_tokens,
                    )
                } else {
                    let _ = job.events.send(GenerationEvent::FirstToken).await;
                    self.metrics
                        .observe_first_token(start.elapsed().as_secs_f64());

                    // GAP-3: Stream demo chunks through StopHoldbackFilter (UTF-8 holdback + EOS guard)
                    let mut stop_filter = StopHoldbackFilter::new(
                        job.request.stop.clone(),
                        self.eos_token_ids.clone(),
                    );
                    let mut matched: Option<String> = None;
                    let mut eos = gen_out.eos_hit;
                    let mut emitted_chunk_tokens = 0usize;

                    for (tok_id, chunk_text) in gen_out.token_chunks {
                        let step = stop_filter.push_token_and_text(tok_id, &chunk_text);
                        if !step.emit.is_empty() {
                            emitted_chunk_tokens += 1;
                            let _ = job
                                .events
                                .send(GenerationEvent::TextDelta {
                                    delta: step.emit,
                                    logprobs: Vec::new(),
                                })
                                .await;
                        }
                        if let Some(reason) = step.stopped {
                            match reason {
                                StopReason::StopString(seq) => {
                                    matched = Some(seq);
                                    self.telemetry
                                        .stop_string_halts
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                StopReason::EosToken(_) => {
                                    eos = true;
                                    self.telemetry
                                        .eos_token_halts
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            break;
                        }
                    }

                    let tail = stop_filter.finish();
                    if !tail.is_empty() {
                        emitted_chunk_tokens += 1;
                        let _ = job
                            .events
                            .send(GenerationEvent::TextDelta {
                                delta: tail,
                                logprobs: Vec::new(),
                            })
                            .await;
                    }
                    if eos && matched.is_none() && stop_filter.stop_reason().is_none() {
                        self.telemetry
                            .eos_token_halts
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    let reported = if matched.is_some() || eos {
                        emitted_chunk_tokens.min(gen_out.output_tokens)
                    } else {
                        gen_out.output_tokens
                    };
                    (matched, eos, reported)
                };

                let finish_reason = if matched_stop_seq.is_some() || hit_eos {
                    FinishReason::Stop
                } else if gen_out.hit_length_limit {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                };

                if let Some(seq) = matched_stop_seq {
                    let _ = job.events.send(GenerationEvent::StopSequence(seq)).await;
                }

                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                self.telemetry
                    .record_prefill_observation(uncached_tokens, gen_out.ttft_ms);
                self.telemetry
                    .requests_completed
                    .fetch_add(1, Ordering::Relaxed);
                self.metrics
                    .observe_completed(start.elapsed().as_secs_f64());

                let _ = job
                    .events
                    .send(GenerationEvent::Finished {
                        reason: finish_reason,
                        input_tokens,
                        cached_tokens: cached_prefix_tokens,
                        output_tokens: reported_output_tokens,
                        elapsed_ms,
                        generation_elapsed_ms: (elapsed_ms - gen_out.ttft_ms).max(0.01),
                        time_to_first_token_ms: gen_out.ttft_ms,
                    })
                    .await;
            }
            Err(message) => {
                let _ = job.events.send(GenerationEvent::Error { message }).await;
            }
        }
    }

    fn try_prompt_lookup_draft(
        &mut self,
        context_tail: &[u32],
        max_k: usize,
    ) -> Option<DraftMatch> {
        if self.prompt_lookup.is_none() || max_k == 0 {
            return None;
        }
        self.telemetry
            .prompt_lookup_lookups
            .fetch_add(1, Ordering::Relaxed);
        let hit = try_prompt_lookup_draft(self.prompt_lookup.as_mut(), context_tail, max_k)?;
        self.telemetry
            .prompt_lookup_hits
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .prompt_lookup_tokens_drafted
            .fetch_add(hit.tokens.len() as u64, Ordering::Relaxed);
        Some(hit)
    }

    fn record_engram_prefetch(&self, step_id: u64, history_tail: &[u32], step_tokens: &[u32]) {
        if let Some(layout) = &self.engram_layout {
            let (xfers, bytes) = layout.plan_pdma_counts(step_id, history_tail, step_tokens);
            self.telemetry
                .engram_pdma_transfers
                .fetch_add(xfers, Ordering::Relaxed);
            self.telemetry
                .engram_pdma_bytes
                .fetch_add(bytes, Ordering::Relaxed);
        }
    }

    fn record_step_telemetry(&self, res: &GeStepResult) {
        self.telemetry
            .steps_executed
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .total_rows_executed
            .fetch_add(u64::from(res.total_rows_executed), Ordering::Relaxed);
        if res.used_fast_ar_shm != 0 {
            self.telemetry
                .fast_ar_shm_steps
                .fetch_add(1, Ordering::Relaxed);
        }
        if res.used_rmw_sram_moe != 0 {
            self.telemetry
                .rmw_sram_moe_steps
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    async fn select_engine_draft_k(&self, active_decode_seqs: u32) -> Result<u32, String> {
        let eng = Arc::clone(&self.engine);
        tokio::task::spawn_blocking(move || {
            let guard = eng
                .lock()
                .map_err(|_| "engine mutex poisoned".to_string())?;
            let draft_k = guard.select_draft_k(active_decode_seqs);
            drop(guard);
            Ok(draft_k)
        })
        .await
        .map_err(|e| format!("engine blocking task failed: {e}"))?
    }

    /// Runs blocking V1 FFI `submit_step` + `wait_flight` off the Tokio async worker pool (`P1-13`).
    async fn submit_and_wait_step_v1(&self, step: OwnedV1Step) -> Result<u32, String> {
        let eng = Arc::clone(&self.engine);
        let res = tokio::task::spawn_blocking(move || {
            let mut guard = eng
                .lock()
                .map_err(|_| "engine mutex poisoned".to_string())?;
            let batch = GeStepBatch {
                step_id: step.step_id,
                flight_slot: step.flight_slot,
                num_decode_seqs: step.num_decode_seqs,
                num_prefill_prompts: step.num_prefill_prompts,
                total_prefill_tokens: step.total_prefill_tokens,
                draft_k: step.draft_k,
                seq_ids: if step.seq_ids.is_empty() {
                    ptr::null()
                } else {
                    step.seq_ids.as_ptr()
                },
                active_state_slots: if step.active_state_slots.is_empty() {
                    ptr::null()
                } else {
                    step.active_state_slots.as_ptr()
                },
                per_seq_draft_k: if step.per_seq_draft_k.is_empty() {
                    ptr::null()
                } else {
                    step.per_seq_draft_k.as_ptr()
                },
                tree_mask_bits: ptr::null(),
                shared_indexer_topk_va: 0,
            };
            let r = guard
                .submit_step(&batch)
                .map_err(|st| format!("ge_engine_submit_step failed: {st}"))?;
            guard
                .wait_flight(step.flight_slot)
                .map_err(|st| format!("ge_engine_wait_flight failed: {st}"))?;
            Ok::<GeStepResult, String>(r)
        })
        .await
        .map_err(|e| format!("engine blocking task failed: {e}"))??;
        self.record_step_telemetry(&res);
        Ok(res.total_rows_executed)
    }

    /// Runs blocking C ABI v2 `submit_step_v2` + `wait_flight` via `tokio::task::spawn_blocking` (`P0-4`, `P1-13`).
    async fn submit_and_wait_step_v2(
        &self,
        step: OwnedV2Step,
    ) -> Result<(GeStepResult, Vec<i32>, Vec<u32>), String> {
        let eng = Arc::clone(&self.engine);
        let (res, out_tokens, out_accepted) = tokio::task::spawn_blocking(move || {
            let mut guard = eng
                .lock()
                .map_err(|_| "engine mutex poisoned".to_string())?;
            let stride = (1usize).saturating_add(step.max_draft_k as usize);
            let out_len = (step.num_seqs as usize).saturating_mul(stride).max(1);
            let mut out_token_ids = vec![-1i32; out_len];
            let mut out_accepted = vec![0u32; (step.num_seqs as usize).max(1)];
            let batch = GeStepBatch {
                step_id: step.step_id,
                flight_slot: step.flight_slot,
                num_decode_seqs: step.num_decode_seqs,
                num_prefill_prompts: step.num_prefill_prompts,
                total_prefill_tokens: step.total_prefill_tokens,
                draft_k: step.draft_k,
                seq_ids: if step.seq_ids.is_empty() {
                    ptr::null()
                } else {
                    step.seq_ids.as_ptr()
                },
                active_state_slots: if step.active_state_slots.is_empty() {
                    ptr::null()
                } else {
                    step.active_state_slots.as_ptr()
                },
                per_seq_draft_k: if step.per_seq_draft_k.is_empty() {
                    ptr::null()
                } else {
                    step.per_seq_draft_k.as_ptr()
                },
                tree_mask_bits: ptr::null(),
                shared_indexer_topk_va: 0,
            };
            let io = GeTokenIo {
                input_ids: if step.input_ids.is_empty() {
                    ptr::null()
                } else {
                    step.input_ids.as_ptr()
                },
                positions: if step.positions.is_empty() {
                    ptr::null()
                } else {
                    step.positions.as_ptr()
                },
                query_start_loc: step.query_start_loc.as_ptr(),
                kv_block_table: if step.kv_block_table.is_empty() {
                    ptr::null()
                } else {
                    step.kv_block_table.as_ptr()
                },
                context_lens: step.context_lens.as_ptr(),
                temperature: step.temperature.as_ptr(),
                seeds: step.seeds.as_ptr(),
                out_token_ids: out_token_ids.as_mut_ptr(),
                out_accepted: out_accepted.as_mut_ptr(),
                num_tokens: step.input_ids.len() as u32,
                num_seqs: step.num_seqs,
                max_blocks_per_seq: step.max_blocks_per_seq,
                max_draft_k: step.max_draft_k,
            };
            let r = guard.submit_step_v2(&batch, &io).map_err(|st| {
                match guard.last_error() {
                    Some(detail) => format!("ge_engine_submit_step_v2 failed ({st}): {detail}"),
                    None => format!(
                        "ge_engine_submit_step_v2 failed ({st}); rebuild libbanz_f1.so with ABI v2 or pass --demo"
                    ),
                }
            })?;
            guard
                .wait_flight(step.flight_slot)
                .map_err(|st| format!("ge_engine_wait_flight failed: {st}"))?;
            Ok::<(GeStepResult, Vec<i32>, Vec<u32>), String>((r, out_token_ids, out_accepted))
        })
        .await
        .map_err(|e| format!("engine blocking task failed: {e}"))??;
        self.record_step_telemetry(&res);
        Ok((res, out_tokens, out_accepted))
    }

    /// Real production C ABI v2 prefill + autoregressive/speculative decode loop (`P0-4`).
    ///
    /// Keeps one stateful [`RequestStreamDecoder`] per request to preserve split multi-byte UTF-8,
    /// streams through [`StopHoldbackFilter`], stops on `spec.eos_token_ids` / stop-string / `max_out`,
    /// and feeds only measured verifier acceptance into regime-keyed [`CurveKEstimator`].
    #[allow(clippy::too_many_arguments)]
    async fn execute_ar_or_spec_v2(
        &mut self,
        req_num: u64,
        allocated_kv: Option<&crate::host_kv_offload::AllocatedSeqKv>,
        prompt_tokens: &[u32],
        uncached_tokens: usize,
        max_out: usize,
        now_ms: u64,
        temperature: f32,
        seed: u64,
        stop_strings: &[String],
        events: &mpsc::Sender<GenerationEvent>,
        req_start: Instant,
    ) -> Result<GenerationOutput, String> {
        let mut decoder = self
            .tokenizer
            .new_stream_decoder()?
            .ok_or_else(|| "real decode loop requires a HuggingFace tokenizer (pass --tokenizer or --model-dir)".to_string())?;
        let mut stop_filter =
            StopHoldbackFilter::new(stop_strings.to_vec(), self.eos_token_ids.clone());
        let mut token_guard = TokenStreamGuard::new(self.spec.vocab_size, self.max_repeat_window);

        let step_t0 = Instant::now();
        let total_max_len = prompt_tokens.len().saturating_add(max_out);
        let (seq_id_u32, state_slot_u32, kv_blocks) = if let Some(akv) = allocated_kv {
            (
                (req_num.max(1) & 0xFFFF_FFFF) as u32,
                akv.state_slot,
                akv.block_table.clone(),
            )
        } else {
            let mb = total_max_len.div_ceil(KV_GRAIN_TOKENS).max(1);
            (1u32, 0u32, (0..mb).map(|b| b as u32).collect())
        };
        let max_blocks = kv_blocks.len().max(1);

        // 1) Drain all chunked prefill steps through `ge_engine_submit_step_v2`.
        // Track C R1 defense-in-depth: never skip prefill when `enable_prefix_prefill_skip == false`.
        let effective_uncached = if self.enable_prefix_prefill_skip {
            uncached_tokens
        } else {
            prompt_tokens.len()
        };
        let mut prefill_step_idx = 0u64;
        let mut prefill_cursor = prompt_tokens.len().saturating_sub(effective_uncached);
        let mut last_token: u32 = *prompt_tokens.last().unwrap_or(&0);
        let mut first_sampled_from_prefill: Option<i32> = None;

        loop {
            let prefill_plan =
                self.scheduler
                    .plan_step(now_ms + prefill_step_idx, 0, prompt_tokens.len());
            if prefill_plan.prefill_tokens == 0 {
                break;
            }
            let chunk_start = prefill_cursor.min(prompt_tokens.len());
            let chunk_end = (chunk_start + prefill_plan.prefill_tokens).min(prompt_tokens.len());
            let slice = &prompt_tokens[chunk_start..chunk_end];
            if slice.is_empty() {
                break;
            }
            let hist_start = chunk_start.saturating_sub(3);
            self.record_engram_prefetch(
                prefill_plan.step_id,
                &prompt_tokens[hist_start..chunk_start],
                slice,
            );

            let input_ids: Vec<i32> = slice
                .iter()
                .map(|&t| i32::try_from(t).map_err(|_| format!("token id {t} overflows i32")))
                .collect::<Result<Vec<_>, _>>()?;
            let positions: Vec<i32> = (chunk_start..chunk_end).map(|p| p as i32).collect();
            let step = OwnedV2Step {
                step_id: prefill_plan.step_id,
                flight_slot: prefill_plan.flight_slot,
                num_decode_seqs: 0,
                num_prefill_prompts: prefill_plan.prefill_reqs.len().clamp(1, 8) as u32,
                total_prefill_tokens: slice.len() as u32,
                draft_k: 0,
                seq_ids: vec![seq_id_u32],
                active_state_slots: vec![state_slot_u32],
                per_seq_draft_k: Vec::new(),
                input_ids,
                positions,
                query_start_loc: vec![0, slice.len() as u32],
                kv_block_table: kv_blocks.clone(),
                context_lens: vec![chunk_end as u32],
                temperature: vec![temperature],
                seeds: vec![seed],
                num_seqs: 1,
                max_blocks_per_seq: max_blocks as u32,
                max_draft_k: 0,
            };
            let (_res, out_ids, _out_acc) = self.submit_and_wait_step_v2(step).await?;
            prefill_cursor = chunk_end;
            prefill_step_idx += 1;
            if self.scheduler.waiting_len() == 0 {
                if let Some(&tok) = out_ids.first()
                    && tok >= 0
                {
                    first_sampled_from_prefill = Some(tok);
                }
                break;
            }
        }

        // Track C R2: never re-feed the last prompt token at its own KV position if prefill
        // failed to produce a valid sampled token.
        if first_sampled_from_prefill.is_none() && max_out > 0 {
            return Err(
                "prefill finished without a valid sampled token from submit_step_v2 \
                 (refusing to overwrite last prompt KV slot)"
                    .to_string(),
            );
        }

        let mut context_len = prompt_tokens.len();
        let mut history = prompt_tokens.to_vec();
        if let Some(pl) = self.prompt_lookup.as_mut() {
            pl.ingest_prompt(prompt_tokens);
        }
        let mut generated_tokens = 0usize;
        let mut sent_first_token = false;
        let mut ttft_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
        let mut eos_hit = false;
        let mut matched_stop_seq: Option<String> = None;

        // Emit first token if prefill returned a valid sampled token.
        if let Some(raw_tok) = first_sampled_from_prefill {
            let tok_u32 = u32::try_from(raw_tok)
                .map_err(|_| format!("engine sampled invalid negative token id {raw_tok}"))?;
            if tok_u32 >= self.spec.vocab_size {
                return Err(format!(
                    "engine sampled out-of-vocab token id {tok_u32} >= vocab_size {}",
                    self.spec.vocab_size
                ));
            }
            if !sent_first_token {
                sent_first_token = true;
                ttft_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                let _ = events.send(GenerationEvent::FirstToken).await;
                self.metrics
                    .observe_first_token(req_start.elapsed().as_secs_f64());
            }
            if self.eos_token_ids.contains(&tok_u32) {
                eos_hit = true;
                self.telemetry
                    .eos_token_halts
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                if let Err(abort) = token_guard.check_token(Some(i64::from(tok_u32)), None, None, None)
                {
                    match abort {
                        TokenGuardAbort::RepetitionLoop { .. } => {
                            self.telemetry.repeat_loop_aborts.fetch_add(1, Ordering::Relaxed);
                        }
                        _ => {
                            self.telemetry.nan_guard_aborts.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    return Err(abort.to_string());
                }
                let text = decoder.push_text_only(tok_u32)?;
                let filtered = stop_filter.push_token_and_text(tok_u32, &text);
                generated_tokens += 1;
                last_token = tok_u32;
                history.push(tok_u32);
                if let Some(pl) = self.prompt_lookup.as_mut() {
                    pl.push_token(tok_u32);
                }
                context_len += 1;
                if !filtered.emit.is_empty() {
                    let _ = events
                        .send(GenerationEvent::TextDelta {
                            delta: filtered.emit,
                            logprobs: Vec::new(),
                        })
                        .await;
                }
                if let Some(reason) = filtered.stopped {
                    match reason {
                        StopReason::StopString(seq) => {
                            matched_stop_seq = Some(seq);
                            self.telemetry
                                .stop_string_halts
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        StopReason::EosToken(_) => {
                            eos_hit = true;
                            self.telemetry
                                .eos_token_halts
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }

        // 2) Iterative decode loop until EOS, stop string, or `max_out` tokens (`P0-4`).
        let mut decode_iter = 0u64;
        while !eos_hit && matched_stop_seq.is_none() && generated_tokens < max_out {
            let regime = ContextRegime::classify(context_len);
            let decode_plan = self
                .scheduler
                .plan_step(now_ms + prefill_step_idx + decode_iter + 1, 1, context_len);
            let engine_k = self.select_engine_draft_k(1).await?;
            let remaining = max_out.saturating_sub(generated_tokens).saturating_sub(1);
            let max_k = self
                .spec
                .max_draft_k()
                .min(engine_k)
                .min(u32::try_from(remaining).unwrap_or(u32::MAX));
            let prior_k = decode_plan.draft_k.min(max_k);
            let is_prompt_lookup_loop = matches!(
                self.spec.decode_loop,
                DecodeLoopMode::Speculative {
                    drafter: DrafterKind::PromptLookup,
                    ..
                }
            );
            let (chosen_k, step_draft_tokens) = if is_prompt_lookup_loop {
                if let Some(hit) = self.try_prompt_lookup_draft(&history, max_k as usize) {
                    (hit.tokens.len() as u32, hit.tokens)
                } else {
                    (0u32, Vec::new())
                }
            } else {
                let k = if self.adaptive_curve_k_enabled {
                    self.curve_k
                        .lock()
                        .map_or(prior_k, |ck| ck.select_k_with_regime(1, regime, max_k, prior_k))
                } else {
                    prior_k
                };
                (k, Vec::new())
            };
            self.telemetry
                .last_draft_k
                .store(chosen_k, Ordering::Relaxed);

            let hist_start = history.len().saturating_sub(4);
            let hist_tail = if history.len() > 1 {
                &history[hist_start..history.len() - 1]
            } else {
                &[]
            };
            self.record_engram_prefetch(decode_plan.step_id, hist_tail, &[last_token]);

            let decode_t0 = Instant::now();
            let last_i32 = i32::try_from(last_token)
                .map_err(|_| format!("token id {last_token} overflows i32"))?;
            let mut step_input_ids = Vec::with_capacity(1 + step_draft_tokens.len());
            step_input_ids.push(last_i32);
            for &dt in &step_draft_tokens {
                step_input_ids.push(
                    i32::try_from(dt)
                        .map_err(|_| format!("draft token id {dt} overflows i32"))?,
                );
            }
            let base_pos = context_len.saturating_sub(1);
            let step_positions: Vec<i32> = (0..step_input_ids.len())
                .map(|off| (base_pos + off) as i32)
                .collect();
            let step_q_end = step_input_ids.len() as u32;
            let step = OwnedV2Step {
                step_id: decode_plan.step_id,
                flight_slot: decode_plan.flight_slot,
                num_decode_seqs: 1,
                num_prefill_prompts: 0,
                total_prefill_tokens: 0,
                draft_k: chosen_k,
                seq_ids: vec![seq_id_u32],
                active_state_slots: vec![state_slot_u32],
                per_seq_draft_k: if chosen_k > 0 {
                    vec![chosen_k]
                } else {
                    Vec::new()
                },
                input_ids: step_input_ids,
                positions: step_positions,
                query_start_loc: vec![0, step_q_end],
                kv_block_table: kv_blocks.clone(),
                context_lens: vec![context_len as u32],
                temperature: vec![temperature],
                seeds: vec![seed.wrapping_add(decode_iter + 1)],
                num_seqs: 1,
                max_blocks_per_seq: max_blocks as u32,
                max_draft_k: chosen_k,
            };
            let (_res, out_ids, out_acc) = self.submit_and_wait_step_v2(step).await?;
            let step_ms = (decode_t0.elapsed().as_secs_f64() * 1000.0).max(0.001);

            // c_abi.h: out_accepted[s] is the total accepted token count in 1..=(1 + K).
            let total_accepted = out_acc
                .first()
                .copied()
                .unwrap_or(1)
                .clamp(1, 1u32.saturating_add(chosen_k));
            let accepted_drafts = total_accepted.saturating_sub(1);
            if !step_draft_tokens.is_empty()
                && let Some(pl) = self.prompt_lookup.as_mut()
            {
                pl.record_verification(step_draft_tokens.len(), accepted_drafts as usize);
            }
            if self.adaptive_curve_k_enabled
                && let Ok(mut ck) = self.curve_k.lock()
            {
                ck.record_with_regime(1, regime, chosen_k, f64::from(accepted_drafts), step_ms);
            }

            let produced = (total_accepted as usize).min(out_ids.len());
            for &raw_tok in &out_ids[..produced] {
                if generated_tokens >= max_out {
                    break;
                }
                if raw_tok < 0 {
                    return Err(format!(
                        "engine returned uninitialized/negative token id {raw_tok} from submit_step_v2"
                    ));
                }
                let tok_u32 = raw_tok as u32;
                if tok_u32 >= self.spec.vocab_size {
                    return Err(format!(
                        "engine sampled out-of-vocab token id {tok_u32} >= vocab_size {}",
                        self.spec.vocab_size
                    ));
                }
                if !sent_first_token {
                    sent_first_token = true;
                    ttft_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                    let _ = events.send(GenerationEvent::FirstToken).await;
                    self.metrics
                        .observe_first_token(req_start.elapsed().as_secs_f64());
                }
                if self.eos_token_ids.contains(&tok_u32) {
                    eos_hit = true;
                    self.telemetry
                        .eos_token_halts
                        .fetch_add(1, Ordering::Relaxed);
                    break;
                }
                if let Err(abort) =
                    token_guard.check_token(Some(i64::from(tok_u32)), None, None, None)
                {
                    match abort {
                        TokenGuardAbort::RepetitionLoop { .. } => {
                            self.telemetry
                                .repeat_loop_aborts
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        _ => {
                            self.telemetry
                                .nan_guard_aborts
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    return Err(abort.to_string());
                }
                let piece = decoder.push_text_only(tok_u32)?;
                let filtered = stop_filter.push_token_and_text(tok_u32, &piece);
                generated_tokens += 1;
                last_token = tok_u32;
                history.push(tok_u32);
                if let Some(pl) = self.prompt_lookup.as_mut() {
                    pl.push_token(tok_u32);
                }
                context_len += 1;
                if !filtered.emit.is_empty() {
                    let _ = events
                        .send(GenerationEvent::TextDelta {
                            delta: filtered.emit,
                            logprobs: Vec::new(),
                        })
                        .await;
                }
                if let Some(reason) = filtered.stopped {
                    match reason {
                        StopReason::StopString(seq) => {
                            matched_stop_seq = Some(seq);
                            self.telemetry
                                .stop_string_halts
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        StopReason::EosToken(_) => {
                            eos_hit = true;
                            self.telemetry
                                .eos_token_halts
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    break;
                }
            }
            decode_iter += 1;
        }

        if !sent_first_token {
            let _ = events.send(GenerationEvent::FirstToken).await;
            self.metrics
                .observe_first_token(req_start.elapsed().as_secs_f64());
        }
        // Flush any buffered UTF-8 suffix from the single per-request decoder, then stop holdback tail.
        if matched_stop_seq.is_none() {
            let dec_tail = decoder.finish()?;
            if !dec_tail.is_empty() {
                let step = stop_filter.push_text(&dec_tail);
                if !step.emit.is_empty() {
                    let _ = events
                        .send(GenerationEvent::TextDelta {
                            delta: step.emit,
                            logprobs: Vec::new(),
                        })
                        .await;
                }
                if let Some(StopReason::StopString(seq)) = step.stopped {
                    matched_stop_seq = Some(seq);
                    self.telemetry
                        .stop_string_halts
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let holdback_tail = stop_filter.finish();
        if !holdback_tail.is_empty() && matched_stop_seq.is_none() {
            let _ = events
                .send(GenerationEvent::TextDelta {
                    delta: holdback_tail,
                    logprobs: Vec::new(),
                })
                .await;
        }

        if let Some(pl) = self.prompt_lookup.as_mut()
            && history.len() > prompt_tokens.len()
        {
            pl.commit_turn_to_session(&history[prompt_tokens.len()..]);
        }

        Ok(GenerationOutput {
            token_chunks: Vec::new(),
            output_tokens: generated_tokens,
            ttft_ms,
            eos_hit,
            hit_length_limit: !eos_hit && matched_stop_seq.is_none() && generated_tokens >= max_out,
            already_streamed: true,
            matched_stop_seq,
        })
    }

    /// Synthetic CPU dry-run demo path strictly gated behind `cfg.enable_demo == true` (`--demo`).
    async fn execute_ar_or_spec_demo(
        &mut self,
        prompt_tokens: &[u32],
        uncached_tokens: usize,
        max_out: usize,
        now_ms: u64,
    ) -> Result<GenerationOutput, String> {
        let step_t0 = Instant::now();
        // 1) Drain ALL chunked prefill steps via GaudiScheduler (never leak >4096-tok chunks!)
        let mut prefill_step_idx = 0u64;
        let mut prefill_cursor = prompt_tokens.len().saturating_sub(uncached_tokens);
        loop {
            let prefill_plan =
                self.scheduler
                    .plan_step(now_ms + prefill_step_idx, 0, prompt_tokens.len());
            if prefill_plan.prefill_tokens == 0 {
                break;
            }
            let chunk_toks = prefill_plan.prefill_tokens;
            let slice_end = (prefill_cursor + chunk_toks).min(prompt_tokens.len());
            let hist_start = prefill_cursor.saturating_sub(3);
            self.record_engram_prefetch(
                prefill_plan.step_id,
                &prompt_tokens[hist_start..prefill_cursor.min(prompt_tokens.len())],
                &prompt_tokens[prefill_cursor.min(prompt_tokens.len())..slice_end],
            );

            self.submit_and_wait_step_v1(OwnedV1Step {
                step_id: prefill_plan.step_id,
                flight_slot: prefill_plan.flight_slot,
                num_decode_seqs: 0,
                num_prefill_prompts: prefill_plan.prefill_reqs.len().min(8) as u32,
                total_prefill_tokens: chunk_toks as u32,
                draft_k: 0,
                seq_ids: Vec::new(),
                active_state_slots: Vec::new(),
                per_seq_draft_k: Vec::new(),
            })
            .await?;
            prefill_cursor = slice_end;
            prefill_step_idx += 1;
            if self.scheduler.waiting_len() == 0 {
                break;
            }
        }
        let ttft_ms = step_t0.elapsed().as_secs_f64() * 1000.0;

        // 2) Demo decode step(s) with CurveK + Adaptive K(B) (never feeds fake acceptance into CurveK!)
        let regime = ContextRegime::classify(prompt_tokens.len() + max_out);
        let engine_k = self.select_engine_draft_k(1).await?;
        let demo_steps = if max_out <= 4 { max_out } else { 1 };
        let mut total_demo_rows = 0u32;
        let mut chosen_k = 0u32;
        let mut decode_toks = Vec::new();
        let mut history = prompt_tokens.to_vec();
        if let Some(pl) = self.prompt_lookup.as_mut() {
            pl.ingest_prompt(prompt_tokens);
        }
        let is_prompt_lookup_loop = matches!(
            self.spec.decode_loop,
            DecodeLoopMode::Speculative {
                drafter: DrafterKind::PromptLookup,
                ..
            }
        );

        for d in 0..demo_steps {
            let decode_plan = self.scheduler.plan_step(
                now_ms + prefill_step_idx + d as u64 + 1,
                1,
                history.len() + max_out,
            );
            let max_k = self.spec.max_draft_k().min(engine_k);
            let prior_k = decode_plan.draft_k.min(engine_k);
            let step_toks: Vec<u32> = if is_prompt_lookup_loop {
                let lead = ((history.len() + 17) as u32) % self.spec.vocab_size.max(1);
                if let Some(hit) = self.try_prompt_lookup_draft(&history, max_k as usize) {
                    chosen_k = hit.tokens.len() as u32;
                    let mut toks = Vec::with_capacity(1 + hit.tokens.len());
                    toks.push(lead);
                    toks.extend_from_slice(&hit.tokens);
                    toks
                } else {
                    chosen_k = 0;
                    vec![lead]
                }
            } else {
                chosen_k = if self.adaptive_curve_k_enabled {
                    self.curve_k
                        .lock()
                        .map_or(prior_k, |ck| ck.select_k_with_regime(1, regime, max_k, prior_k))
                } else {
                    prior_k
                };
                (0..(1 + chosen_k as usize))
                    .map(|i| ((history.len() + i + 17) as u32) % self.spec.vocab_size.max(1))
                    .collect()
            };
            self.telemetry
                .last_draft_k
                .store(chosen_k, Ordering::Relaxed);
            self.record_engram_prefetch(decode_plan.step_id, &history, &step_toks);

            let rows = self
                .submit_and_wait_step_v1(OwnedV1Step {
                    step_id: decode_plan.step_id,
                    flight_slot: decode_plan.flight_slot,
                    num_decode_seqs: 1,
                    num_prefill_prompts: 0,
                    total_prefill_tokens: 0,
                    draft_k: chosen_k,
                    seq_ids: vec![1],
                    active_state_slots: vec![0],
                    per_seq_draft_k: if chosen_k > 0 {
                        vec![chosen_k]
                    } else {
                        Vec::new()
                    },
                })
                .await?;
            total_demo_rows = total_demo_rows.saturating_add(rows);
            history.extend_from_slice(&step_toks);
            if let Some(pl) = self.prompt_lookup.as_mut() {
                pl.push_tokens(&step_toks);
            }
            decode_toks.extend_from_slice(&step_toks);
            if (total_demo_rows as usize) >= max_out {
                break;
            }
        }
        if let Some(pl) = self.prompt_lookup.as_mut() {
            pl.commit_turn_to_session(&history);
        }

        let mut eos_hit = false;
        let mut emitted_tok_count = 0usize;
        for &t in &decode_toks {
            if self.eos_token_ids.contains(&t) {
                eos_hit = true;
                break;
            }
            emitted_tok_count += 1;
        }

        let out_tokens = (total_demo_rows as usize)
            .min(max_out)
            .max(emitted_tok_count.min(1))
            .max(1);
        let hit_length_limit = !eos_hit && (total_demo_rows as usize) >= max_out;
        let text = format!(
            "[banz-f1:{} TP{} mode={} K={} rows={} engram={}] ready",
            self.spec.model_id,
            self.telemetry.world_size,
            self.telemetry.decode_loop,
            chosen_k,
            total_demo_rows,
            self.telemetry.has_engram,
        );

        let token_chunks = split_into_stream_chunks(&text, &decode_toks, &self.eos_token_ids);

        Ok(GenerationOutput {
            token_chunks,
            output_tokens: out_tokens,
            ttft_ms,
            eos_hit,
            hit_length_limit,
            already_streamed: false,
            matched_stop_seq: None,
        })
    }

    async fn execute_block_diffusion(
        &mut self,
        prompt_tokens: &[u32],
        max_out: usize,
        now_ms: u64,
    ) -> Result<GenerationOutput, String> {
        if !self.enable_demo {
            // Drain any queued prompt entry before returning a fail-closed error in non-demo mode.
            let mut drain_i = 0u64;
            while self.scheduler.waiting_len() > 0 {
                let p = self
                    .scheduler
                    .plan_step(now_ms + drain_i, 0, prompt_tokens.len());
                if p.prefill_tokens == 0 {
                    break;
                }
                drain_i += 1;
            }
            return Err(
                "block_diffusion live token logits ABI is not yet wired; pass --demo for CPU dry-run verification"
                    .to_string(),
            );
        }

        // Drain any chunked prompt prefill entries enqueued in GaudiScheduler so waiting never leaks.
        let mut prefill_steps = 0u64;
        while self.scheduler.waiting_len() > 0 {
            let p = self
                .scheduler
                .plan_step(now_ms + prefill_steps, 0, prompt_tokens.len());
            if p.prefill_tokens == 0 {
                break;
            }
            prefill_steps += 1;
        }

        let diff_cfg = self
            .spec
            .diffusion
            .clone()
            .ok_or_else(|| "BlockDiffusion model missing DiffusionConfig".to_string())?;
        let mut state = BlockDiffusionState::new(diff_cfg.clone(), prompt_tokens.len())
            .map_err(|e| e.to_string())?;

        let t0 = Instant::now();
        let mut ttft_ms = 0.0;
        let blocks_needed = max_out.div_ceil(diff_cfg.block_size).clamp(1, 2);
        let mut total_steps = 0usize;
        let mut eos_hit = false;

        for blk in 0..blocks_needed {
            while !state.is_block_finalized() {
                let plan = state.plan_next_step().map_err(|e| e.to_string())?;
                let sched_plan = self.scheduler.plan_step(
                    now_ms + total_steps as u64,
                    0,
                    plan.attn_window_end,
                );

                self.record_engram_prefetch(sched_plan.step_id, prompt_tokens, &plan.input_tokens);

                // Reuse the exact MME R=16..128 execution path via total_prefill_tokens = B_diff!
                self.submit_and_wait_step_v1(OwnedV1Step {
                    step_id: sched_plan.step_id,
                    flight_slot: sched_plan.flight_slot,
                    num_decode_seqs: 0,
                    num_prefill_prompts: 1,
                    total_prefill_tokens: plan.mme_rows as u32,
                    draft_k: 0,
                    seq_ids: Vec::new(),
                    active_state_slots: Vec::new(),
                    per_seq_draft_k: Vec::new(),
                })
                .await?;
                if total_steps == 0 {
                    ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                }

                // Deterministic CPU-ref confidence ramp so block completes in 2 steps (early exit!)
                let predicted: Vec<u32> = (0..plan.block_size)
                    .map(|i| ((blk * 1000 + i + 500) as u32) % self.spec.vocab_size.max(600))
                    .collect();
                let confidences: Vec<f32> = (0..plan.block_size)
                    .map(|i| {
                        if plan.denoise_step == 0 && i >= plan.block_size / 2 {
                            0.40
                        } else {
                            0.95
                        }
                    })
                    .collect();

                let outcome = state
                    .apply_step_cpu_ref(&predicted, &confidences)
                    .map_err(|e| e.to_string())?;
                self.telemetry
                    .diffusion_denoise_steps
                    .fetch_add(1, Ordering::Relaxed);
                total_steps += 1;
                if outcome.block_finalized {
                    break;
                }
            }
            let commit = state.commit_finalized_block().map_err(|e| e.to_string())?;
            self.telemetry
                .diffusion_blocks_committed
                .fetch_add(1, Ordering::Relaxed);
            if commit.eos_reached
                || state
                    .committed_tokens()
                    .iter()
                    .any(|t| self.eos_token_ids.contains(t))
            {
                eos_hit = true;
                break;
            }
        }

        let out_tokens = state.committed_tokens().len().min(max_out).max(1);
        let hit_length_limit = !eos_hit && state.committed_tokens().len() >= max_out;
        let text = format!(
            "[banz-f1:{} TP{} mode=block_diffusion B_diff={} blocks={} denoise_steps={} kv_len={}] ready",
            self.spec.model_id,
            self.telemetry.world_size,
            diff_cfg.block_size,
            state.total_blocks_committed(),
            total_steps,
            state.prefix_kv_len(),
        );
        let token_chunks =
            split_into_stream_chunks(&text, state.committed_tokens(), &self.eos_token_ids);

        Ok(GenerationOutput {
            token_chunks,
            output_tokens: out_tokens,
            ttft_ms,
            eos_hit,
            hit_length_limit,
            already_streamed: false,
            matched_stop_seq: None,
        })
    }
}

/// Splits output text into small UTF-8-safe streaming chunks paired with non-EOS token IDs
/// so `StopHoldbackFilter` processes realistic multi-chunk boundaries.
fn split_into_stream_chunks(
    text: &str,
    generated_ids: &[u32],
    eos_token_ids: &[u32],
) -> Vec<(u32, String)> {
    const CHUNK_CHARS: usize = 4;
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut char_count = 0usize;
    let mut idx = 0usize;

    let safe_tok_id = |i: usize| -> u32 {
        let candidate = generated_ids
            .get(i)
            .copied()
            .unwrap_or(10_000u32.saturating_add(i as u32));
        if eos_token_ids.contains(&candidate) {
            // Avoid spurious EOS from synthetic dry-run IDs when building non-EOS text chunks
            u32::MAX - (i as u32)
        } else {
            candidate
        }
    };

    for ch in text.chars() {
        current.push(ch);
        char_count += 1;
        if char_count >= CHUNK_CHARS {
            chunks.push((safe_tok_id(idx), std::mem::take(&mut current)));
            char_count = 0;
            idx += 1;
        }
    }
    if !current.is_empty() {
        chunks.push((safe_tok_id(idx), current));
    }
    chunks
}

fn message_text_content(msg: &Value) -> String {
    let mut out = String::new();
    if let Some(content) = msg.get("content") {
        match content {
            Value::String(s) => out.push_str(s),
            Value::Array(parts) => {
                for p in parts {
                    if let Some(t) = p.as_str().or_else(|| p.get("text").and_then(Value::as_str)) {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(t);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn build_recipe_value(req: &ConversationRequest, map_developer_to_system: bool) -> Value {
    let messages: Vec<Value> = if map_developer_to_system {
        req.messages
            .iter()
            .map(|m| {
                if m.get("role").and_then(Value::as_str) == Some("developer")
                    && let Some(mut obj) = m.as_object().cloned()
                {
                    obj.insert("role".into(), Value::String("system".into()));
                    return Value::Object(obj);
                }
                m.clone()
            })
            .collect()
    } else {
        req.messages.clone()
    };
    let mut obj = Map::new();
    obj.insert("messages".into(), Value::Array(messages));
    if !req.tools.is_empty() {
        obj.insert("tools".into(), Value::Array(req.tools.clone()));
    }
    if let Some(ref effort) = req.reasoning_effort {
        obj.insert("reasoning_effort".into(), Value::String(effort.clone()));
    }
    if let Some(ref kwargs) = req.chat_template_kwargs {
        obj.insert("extra".into(), Value::Object(kwargs.clone()));
    }
    Value::Object(obj)
}

fn prepend_system_header(messages: &mut Vec<Value>, header: &str) {
    if let Some(first) = messages.first_mut()
        && first.get("role").and_then(Value::as_str) == Some("system")
        && let Some(obj) = first.as_object_mut()
    {
        match obj.get_mut("content") {
            Some(Value::String(existing)) => {
                if !existing.starts_with(header) {
                    if existing.is_empty() {
                        *existing = header.to_string();
                    } else {
                        *existing = format!("{header}\n\n{existing}");
                    }
                }
            }
            Some(Value::Array(parts)) => {
                let already = parts.first().is_some_and(|p| {
                    p.as_str()
                        .or_else(|| p.get("text").and_then(Value::as_str))
                        .is_some_and(|t| t.starts_with(header))
                });
                if !already {
                    let mut prefix = Map::new();
                    prefix.insert("type".into(), Value::String("text".into()));
                    prefix.insert("text".into(), Value::String(format!("{header}\n\n")));
                    parts.insert(0, Value::Object(prefix));
                }
            }
            _ => {
                obj.insert("content".into(), Value::String(header.to_string()));
            }
        }
        return;
    }
    let mut sys = Map::new();
    sys.insert("role".into(), Value::String("system".into()));
    sys.insert("content".into(), Value::String(header.to_string()));
    messages.insert(0, Value::Object(sys));
}

/// Renders a full model-specific chat template using the model's default [`ReasoningPolicy`] (`P0-6`).
///
/// Keyed strictly on `spec.hf_model_type` (with fail-closed error on unknown types):
/// - GLM (`glm5_next_text`): `resin-recipe` `Glm53FlashRecipe` defaulting explicitly to `high`
///   (`Reasoning Effort: High`) and `clear_thinking = false` (NEVER silent template `'max'`)
/// - Qwen4 (`qwen4*`): `Qwen35Recipe` with `preserve_thinking = true`, default `high` effort,
///   and system header `Reasoning effort is set to <effort>.`
/// - Qwen / MiMo / MiniMax / ERNIE (`qwen*`, `mimo*`, `minimax*`, `ernie*`): `Qwen35Recipe` ChatML
/// - Gemma (`gemma*`): `<start_of_turn>role\n...<end_of_turn>`
/// - DeepSeek (`deepseek*`): `<｜begin▁of▁sentence｜><｜System｜>...<｜User｜>...<｜Assistant｜>`
pub fn render_chat_prompt(spec: &ModelSpec, req: &ConversationRequest) -> Result<Prompt, String> {
    let policy = ReasoningPolicy::for_spec(spec);
    render_chat_prompt_with_policy(spec, req, &policy)
}

/// Renders a model-specific chat template enforcing an explicit [`ReasoningPolicy`].
pub fn render_chat_prompt_with_policy(
    spec: &ModelSpec,
    req: &ConversationRequest,
    policy: &ReasoningPolicy,
) -> Result<Prompt, String> {
    if req.messages.is_empty() {
        return Err("conversation request must contain at least one message".to_string());
    }
    let mt = spec
        .hf_model_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            format!(
                "model {:?} missing hf_reference.model_type; cannot select chat template",
                spec.model_id
            )
        })?
        .to_ascii_lowercase();

    // Bug #8: Reinforce forced `tool_choice` ("required" / "any" / "tool" / "function") with a
    // post-</think> system instruction (leaves "auto" / "none" / omitted prompts untouched!).
    let forced_tool_directive =
        StructuredOutputConstraint::from_request_fields(&req.tools, &req.extra)
            .ok()
            .flatten()
            .as_ref()
            .and_then(forced_tool_choice_system_directive);

    if mt.starts_with("glm") {
        let effort = policy.resolve_for_request(spec, req)?;
        let glm_effort = effort.glm_wire_str().ok_or_else(|| {
            format!(
                "GLM-5.3-Flash always opens a reasoning segment at high or max effort; reasoning_effort={:?} (off/low) is not supported",
                effort.as_str()
            )
        })?;
        let mut payload = build_recipe_value(req, true);
        if let Some(obj) = payload.as_object_mut() {
            if let Some(ref dir) = forced_tool_directive
                && let Some(Value::Array(msgs)) = obj.get_mut("messages")
            {
                prepend_system_header(msgs, dir);
            }
            obj.insert("reasoning_effort".into(), Value::String(glm_effort.into()));
            if let Some(Value::Object(extra)) = obj.get_mut("extra") {
                extra.remove("enable_thinking");
                extra.insert("reasoning_effort".into(), Value::String(glm_effort.into()));
            }
        }
        let recipe = Glm53FlashRecipe {
            add_generation_prompt: None,
            reasoning_effort: Some(glm_effort.into()),
            clear_thinking: Some(policy.clear_thinking),
            ..Glm53FlashRecipe::default()
        };
        recipe
            .render(&payload)
            .map_err(|e| format!("GLM chat template render failed: {e}"))
    } else if is_qwen4_spec(spec) {
        let effort = policy.resolve_for_request(spec, req)?;
        let thinking_enabled = effort != ReasoningEffortLevel::Off;
        let mut payload = build_recipe_value(req, true);
        if let Some(obj) = payload.as_object_mut() {
            if let Some(ref dir) = forced_tool_directive
                && let Some(Value::Array(msgs)) = obj.get_mut("messages")
            {
                prepend_system_header(msgs, dir);
            }
            if let Some(header) = effort.qwen4_system_header()
                && let Some(Value::Array(msgs)) = obj.get_mut("messages")
            {
                prepend_system_header(msgs, header);
            }
            obj.insert(
                "reasoning_effort".into(),
                Value::String(effort.as_str().into()),
            );
            let extra = obj
                .entry("extra".to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            if let Some(extra_map) = extra.as_object_mut() {
                extra_map.insert("enable_thinking".into(), Value::Bool(thinking_enabled));
                extra_map
                    .entry("preserve_thinking".to_string())
                    .or_insert_with(|| Value::Bool(policy.preserve_thinking));
                extra_map.insert(
                    "reasoning_effort".into(),
                    Value::String(effort.as_str().into()),
                );
            }
        }
        let recipe = Qwen35Recipe::new(QwenRecipeParams {
            enable_thinking: Some(thinking_enabled),
            preserve_thinking: Some(policy.preserve_thinking),
            reasoning_effort: Some(effort.as_str().into()),
            ..QwenRecipeParams::default()
        });
        recipe
            .render(&payload)
            .map_err(|e| format!("Qwen4 chat template render failed: {e}"))
    } else if mt.starts_with("qwen")
        || mt.starts_with("mimo")
        || mt.starts_with("minimax")
        || mt.starts_with("ernie")
    {
        if policy.force_thinking {
            let _ = policy.resolve_for_request(spec, req)?;
        }
        let mut payload = build_recipe_value(req, true);
        if let Some(ref dir) = forced_tool_directive
            && let Some(obj) = payload.as_object_mut()
            && let Some(Value::Array(msgs)) = obj.get_mut("messages")
        {
            prepend_system_header(msgs, dir);
        }
        Qwen35Recipe::default()
            .render(&payload)
            .map_err(|e| format!("Qwen/ChatML chat template render failed: {e}"))
    } else if mt.starts_with("gemma") {
        if policy.force_thinking {
            let _ = policy.resolve_for_request(spec, req)?;
        }
        let mut prompt = Prompt::new();
        for msg in &req.messages {
            let role = match msg.get("role").and_then(Value::as_str).unwrap_or("user") {
                "assistant" => "model",
                "developer" => "system",
                other => other,
            };
            prompt
                .special("<start_of_turn>")
                .text(role)
                .text("\n")
                .text(message_text_content(msg))
                .special("<end_of_turn>")
                .text("\n");
        }
        prompt
            .special("<start_of_turn>")
            .text("model")
            .text("\n");
        Ok(prompt)
    } else if mt.starts_with(crate::dsv41_serve::MODEL_TYPE_PREFIX) {
        crate::dsv41_serve::render(req)
    } else if mt.starts_with("deepseek") {
        let mut prompt = Prompt::new();
        prompt.special(resin_recipe::deepseek::BOS);
        for msg in &req.messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            let text = message_text_content(msg);
            match role {
                "system" | "developer" => {
                    prompt.special("<｜System｜>").text(text);
                }
                "user" | "tool" => {
                    prompt.special("<｜User｜>").text(text);
                }
                "assistant" => {
                    prompt
                        .special("<｜Assistant｜>")
                        .text(text)
                        .special(resin_recipe::deepseek::EOS);
                }
                other => {
                    return Err(format!("unsupported DeepSeek message role {other:?}"));
                }
            }
        }
        prompt.special("<｜Assistant｜>");
        Ok(prompt)
    } else {
        Err(format!(
            "unsupported chat template for hf_model_type {:?} (model_id={:?}); fail-closed",
            mt, spec.model_id
        ))
    }
}

/// Minimum token depth for `ckpt1` and minimum gap between `ckpt1` and `ckpt2` (Wave 8.1 `P1-2`).
const MIN_SYS_CKPT_TOKS: usize = 128;
/// Minimum trailing user+generation tokens remaining after a secondary checkpoint.
const MIN_SYS_CKPT_TAIL_TOKS: usize = 2;

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn find_first_user_turn_span(
    spec: &ModelSpec,
    spans: &[PromptSpan],
) -> Option<(usize, Option<(usize, usize)>)> {
    let mt = spec
        .hf_model_type
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .to_ascii_lowercase();
    if mt.starts_with("glm") {
        let u_idx = spans
            .iter()
            .position(|s| matches!(s, PromptSpan::Special(tok) if tok == "<|user|>"))?;
        let text_info = matches!(spans.get(u_idx + 1), Some(PromptSpan::Text(_)))
            .then_some((u_idx + 1, 0usize));
        Some((u_idx, text_info))
    } else if mt.starts_with("qwen")
        || mt.starts_with("mimo")
        || mt.starts_with("minimax")
        || mt.starts_with("ernie")
    {
        for (idx, span) in spans.iter().enumerate() {
            if matches!(span, PromptSpan::Special(tok) if tok == "<|im_start|>")
                && let Some(PromptSpan::Text(txt)) = spans.get(idx + 1)
                && txt.starts_with("user\n")
            {
                return Some((idx, Some((idx + 1, "user\n".len()))));
            }
        }
        None
    } else if mt.starts_with("deepseek") {
        let u_idx = spans
            .iter()
            .position(|s| matches!(s, PromptSpan::Special(tok) if tok == "<｜User｜>"))?;
        let text_info = matches!(spans.get(u_idx + 1), Some(PromptSpan::Text(_)))
            .then_some((u_idx + 1, 0usize));
        Some((u_idx, text_info))
    } else if mt.starts_with("gemma") {
        for (idx, span) in spans.iter().enumerate() {
            if matches!(span, PromptSpan::Special(tok) if tok == "<start_of_turn>")
                && let Some(PromptSpan::Text(txt)) = spans.get(idx + 1)
                && txt.starts_with("user\n")
            {
                return Some((idx, Some((idx + 1, "user\n".len()))));
            }
        }
        None
    } else {
        None
    }
}

fn leading_user_raw_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => {
            let mut out = String::new();
            for block in blocks {
                if let Some(s) = block.as_str() {
                    out.push_str(s);
                } else if let Some(obj) = block.as_object() {
                    match obj.get("type").and_then(Value::as_str) {
                        Some("text") | Some("input_text") => {
                            if let Some(s) = obj.get("text").and_then(Value::as_str) {
                                out.push_str(s);
                            }
                        }
                        _ => break,
                    }
                } else {
                    break;
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn find_flattened_reminder_prefix_end(user_body: &str) -> Option<usize> {
    const OPEN_TAG: &str = "<system-reminder>";
    const CLOSE_TAG: &str = "</system-reminder>";
    let close_idx = user_body.rfind(CLOSE_TAG)?;
    if !user_body[..close_idx].contains(OPEN_TAG) {
        return None;
    }
    let end = close_idx + CLOSE_TAG.len();
    if end == 0 || user_body[end..].trim().is_empty() {
        return None;
    }
    Some(end)
}

fn resolve_first_user_boilerplate_byte_end(
    req: &ConversationRequest,
    user_body: &str,
) -> Option<usize> {
    if let Some(first_user) = req
        .messages
        .iter()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
    {
        let content = first_user.get("content").unwrap_or(&Value::Null);
        let raw_text = leading_user_raw_text(content);
        let explicit_raw_end = req
            .extra
            .get(FIRST_USER_PREFIX_BYTES_KEY)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&end| end > 0 && end <= raw_text.len() && raw_text.is_char_boundary(end))
            .or_else(|| {
                content
                    .as_array()
                    .and_then(|blocks| first_user_array_prefix_bytes(blocks))
                    .filter(|&end| {
                        end > 0 && end <= raw_text.len() && raw_text.is_char_boundary(end)
                    })
            });
        if let Some(raw_end) = explicit_raw_end {
            // Account for recipes (such as Qwen35Recipe) that call `.trim()` on user content.
            let lead_ws = if raw_text.starts_with(user_body) {
                0
            } else {
                raw_text.len().saturating_sub(raw_text.trim_start().len())
            };
            if raw_end > lead_ws {
                let adj = raw_end - lead_ws;
                if adj <= user_body.len()
                    && user_body.is_char_boundary(adj)
                    && raw_text[lead_ws..raw_end] == user_body[..adj]
                    && !user_body[adj..].trim().is_empty()
                {
                    return Some(adj);
                }
            }
        }
    }
    find_flattened_reminder_prefix_end(user_body)
}

fn bpe_boundary_unstable_tokens(encoder: &dyn Encoder, span_prefix: &str) -> usize {
    const MAX_WINDOW: usize = 192;
    const MAX_WALKBACK: usize = 4;
    if span_prefix.is_empty() {
        return 0;
    }
    let mut start = span_prefix.len().saturating_sub(MAX_WINDOW);
    while start < span_prefix.len() && !span_prefix.is_char_boundary(start) {
        start += 1;
    }
    // Prefer starting on a newline inside the leading half of the window so pre-tokenization matches.
    let window = &span_prefix[start..];
    let mut mid = window.len() / 2;
    while mid > 0 && !window.is_char_boundary(mid) {
        mid -= 1;
    }
    if let Some(nl_rel) = window[..mid].find('\n') {
        let candidate = start + nl_rel + 1;
        if candidate < span_prefix.len() {
            start = candidate;
        }
    }
    let tail = &span_prefix[start..];
    let Ok(base_ids) = encoder.encode_text(tail) else {
        return 0;
    };
    if base_ids.is_empty() {
        return 0;
    }
    let mut min_stable = base_ids.len();
    for suffix in ["A", "\nZ", " Z", "0"] {
        let mut probed = String::with_capacity(tail.len() + suffix.len());
        probed.push_str(tail);
        probed.push_str(suffix);
        if let Ok(pids) = encoder.encode_text(&probed) {
            min_stable = min_stable.min(common_prefix_len(&base_ids, &pids));
        }
    }
    base_ids.len().saturating_sub(min_stable).min(MAX_WALKBACK)
}

/// Computes up to 2 exact monotonic token-offset secondary prefix checkpoints (`[ckpt1, ckpt2]`)
/// for Wave 8.1 `P1-2` cross-session prefix reuse:
/// - `ckpt1`: exact token offset at the end of `system + tools` (right before the first user turn).
/// - `ckpt2`: exact BPE-boundary-verified token offset inside the first user turn right after the
///   last leading boilerplate block (`<system-reminder>...</system-reminder>` or `cache_control`
///   block, with flattened-string `</system-reminder>` fallback) before the user's actual prompt.
pub fn compute_sys_ckpt_ends(
    spec: &ModelSpec,
    req: &ConversationRequest,
    prompt: &Prompt,
    prompt_tokens: &[u32],
    span_offsets: &[(usize, usize)],
    tokenizer: &PromptTokenizer,
) -> Vec<usize> {
    let n = prompt_tokens.len();
    if n < MIN_SYS_CKPT_TOKS + MIN_SYS_CKPT_TAIL_TOKS {
        return Vec::new();
    }
    let Some((user_open_idx, text_info)) = find_first_user_turn_span(spec, &prompt.spans) else {
        return Vec::new();
    };

    let mut ckpt1_cand: Option<usize> = None;
    let mut ckpt2_cand: Option<usize> = None;

    match tokenizer {
        PromptTokenizer::HuggingFace {
            encoder,
            ordinary,
            prefix_tok_cache,
            ..
        } => {
            if let Some(&(u_start, _)) = span_offsets.get(user_open_idx) {
                ckpt1_cand = Some(u_start);
            }
            if let Some((text_span_idx, body_start)) = text_info
                && let Some(PromptSpan::Text(span_text)) = prompt.spans.get(text_span_idx)
                && let Some(&(stok, etok)) = span_offsets.get(text_span_idx)
                && body_start <= span_text.len()
                && etok <= n
                && stok <= etok
            {
                let user_body = &span_text[body_start..];
                if let Some(rel_end) = resolve_first_user_boilerplate_byte_end(req, user_body) {
                    // Trim trailing whitespace (e.g. final `\n` after `</system-reminder>`) so
                    // BPE cannot merge `\n` with a leading newline or whitespace in a new session's prompt.
                    let trimmed = user_body[..rel_end].trim_end().len();
                    let use_end = if trimmed > 0 { trimmed } else { rel_end };
                    let span_prefix = &span_text[..body_start + use_end];
                    if !span_prefix.is_empty()
                        && let Ok(prefix_ids) = PromptTokenizer::encode_hf_text(
                            encoder.as_ref(),
                            ordinary.as_ref(),
                            prefix_tok_cache.as_ref(),
                            span_prefix,
                        )
                    {
                        let span_ids = &prompt_tokens[stok..etok];
                        let lcp = common_prefix_len(&prefix_ids, span_ids);
                        let unstable = bpe_boundary_unstable_tokens(encoder.as_ref(), span_prefix);
                        let stable = lcp.min(prefix_ids.len().saturating_sub(unstable));
                        if stable > 0 && span_ids[..stable] == prefix_ids[..stable] {
                            ckpt2_cand = Some(stok + stable);
                        }
                    }
                }
            }
        }
        PromptTokenizer::DeterministicFallback { vocab_size } => {
            let rendered = prompt.rendered_text();
            let span_byte_start = |target_idx: usize| -> usize {
                prompt
                    .spans
                    .iter()
                    .take(target_idx)
                    .map(|sp| match sp {
                        PromptSpan::Text(t) | PromptSpan::Special(t) => t.len(),
                    })
                    .sum()
            };
            let u_byte = span_byte_start(user_open_idx);
            if u_byte > 0 && u_byte <= rendered.len() && rendered.is_char_boundary(u_byte) {
                let p_ids = tokenize_deterministic(&rendered[..u_byte], *vocab_size);
                let lcp = common_prefix_len(&p_ids, prompt_tokens);
                let ends_ws = rendered[..u_byte]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace);
                let stable = if ends_ws {
                    lcp
                } else {
                    lcp.min(p_ids.len().saturating_sub(1))
                };
                if stable > 0 && prompt_tokens[..stable] == p_ids[..stable] {
                    ckpt1_cand = Some(stable);
                }
            }
            if let Some((text_span_idx, body_start)) = text_info
                && let Some(PromptSpan::Text(span_text)) = prompt.spans.get(text_span_idx)
                && body_start <= span_text.len()
            {
                let user_body = &span_text[body_start..];
                if let Some(rel_end) = resolve_first_user_boilerplate_byte_end(req, user_body) {
                    let trimmed = user_body[..rel_end].trim_end().len();
                    let use_end = if trimmed > 0 { trimmed } else { rel_end };
                    let abs_end = span_byte_start(text_span_idx) + body_start + use_end;
                    if abs_end > 0
                        && abs_end <= rendered.len()
                        && rendered.is_char_boundary(abs_end)
                    {
                        let p_ids = tokenize_deterministic(&rendered[..abs_end], *vocab_size);
                        let lcp = common_prefix_len(&p_ids, prompt_tokens);
                        let ends_ws = rendered[..abs_end]
                            .chars()
                            .next_back()
                            .is_some_and(char::is_whitespace);
                        let stable = if ends_ws {
                            lcp
                        } else {
                            lcp.min(p_ids.len().saturating_sub(1))
                        };
                        if stable > 0 && prompt_tokens[..stable] == p_ids[..stable] {
                            ckpt2_cand = Some(stable);
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(2);
    let mut ckpt1 = 0usize;
    if let Some(c1) = ckpt1_cand
        && c1 >= MIN_SYS_CKPT_TOKS
        && n >= c1.saturating_add(MIN_SYS_CKPT_TAIL_TOKS)
    {
        out.push(c1);
        ckpt1 = c1;
    }
    if let Some(c2) = ckpt2_cand
        && c2 >= ckpt1.saturating_add(MIN_SYS_CKPT_TOKS)
        && n >= c2.saturating_add(MIN_SYS_CKPT_TAIL_TOKS)
    {
        out.push(c2);
    }
    out
}

/// Derives a stable session identifier from `x-session-id` / `x-conversation-id` / `session_id` /
/// `conversation_id` / `cache_salt`, or falls back to hashing the first two canonical 128-token
/// prompt blocks (256 tokens), NEVER using `req_num` (`P1-17`).
pub fn derive_session_id(req: &ConversationRequest, prompt_tokens: &[u32]) -> u64 {
    let explicit = req
        .extra
        .get("x-session-id")
        .or_else(|| req.extra.get("x-conversation-id"))
        .or_else(|| req.extra.get("session_id"))
        .or_else(|| req.extra.get("conversation_id"))
        .and_then(Value::as_str)
        .or(req.cache_salt.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if let Some(key) = explicit {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for b in key.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
        return h ^ 0x9E37_79B9_7F4A_7C15;
    }
    hash_session_prefix(prompt_tokens)
}

fn tokenize_deterministic(text: &str, vocab_size: u32) -> Vec<u32> {
    let v = vocab_size.max(256);
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return vec![16];
    }
    words
        .into_iter()
        .map(|w| {
            let mut h: u64 = 0xCBF2_9CE4_8422_2325;
            for b in w.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            ((h % u64::from(v - 16)) + 16) as u32
        })
        .collect()
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        http::{Request, StatusCode, header},
    };
    use http_body_util::BodyExt;
    use serde_json::json;
    use tower::ServiceExt;

    async fn send_request(app: Router, req: Request<Body>) -> (StatusCode, String) {
        let resp = app.oneshot(req).await.expect("oneshot response");
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    // e2 C3e9c: the boot probe waits at the slot gate for a starting runner; a gate shorter than the startup budget
    // failed the DeepSeek 1214 boot check (engram pin plus setup past 300 s, startup budget 900 s).
    #[test]
    fn runner_slot_gate_waits_as_long_as_the_runner_may_start() {
        let slow = ServerConfig {
            runner_bin: Some("runner".into()),
            runner_startup_timeout_secs: Some(900),
            ..ServerConfig::default()
        };
        let rcfg = runner_bridge_config(&slow, 1).expect("bridge config");
        assert_eq!(rcfg.startup_timeout, Duration::from_secs(900));
        assert!(rcfg.slot_wait_timeout >= rcfg.startup_timeout, "slot gate {:?}", rcfg.slot_wait_timeout);
        let quick = ServerConfig {
            runner_bin: Some("runner".into()),
            runner_startup_timeout_secs: Some(60),
            ..ServerConfig::default()
        };
        let rcfg = runner_bridge_config(&quick, 1).expect("bridge config");
        assert_eq!(
            rcfg.slot_wait_timeout,
            Duration::from_secs(crate::runner_bridge::DEFAULT_RUNNER_STARTUP_TIMEOUT_SECS),
            "a quick startup keeps the default gate"
        );
    }

    #[tokio::test]
    async fn serves_health_models_openai_anthropic_and_metrics_for_glm53_flash() {
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build app").router;

        // 1) /health
        let (st, body) = send_request(
            app.clone(),
            Request::get("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(body.contains("ok"));

        // 2) /v1/models
        let (st, body) = send_request(
            app.clone(),
            Request::get("/v1/models").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let models_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(models_json["data"][0]["id"], "glm53_flash");

        // 3) POST /v1/chat/completions (OpenAI)
        let chat_req = json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "Explain Gaudi 2 Direct-SCAL async pipelines"}],
            "max_tokens": 32
        });
        let (st, body) = send_request(
            app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(chat_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "chat completions body: {body}");
        let chat_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(chat_json["object"], "chat.completion");
        assert!(
            chat_json["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .contains("glm53_flash")
        );

        // 4) POST /v1/messages (Anthropic)
        let anth_req = json!({
            "model": "glm53_flash",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Hello from Anthropic client"}]
        });
        let (st, body) = send_request(
            app.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(anth_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "anthropic body: {body}");
        let anth_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(anth_json["type"], "message");
        assert_eq!(anth_json["model"], "glm53_flash");

        // 5) GET /metrics (Prometheus text exposition)
        let (st, metrics_body) = send_request(
            app.clone(),
            Request::get("/metrics").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(metrics_body.contains("banz_steps_executed_total"));
        assert!(metrics_body.contains("banz_requests_completed_total"));
    }

    #[tokio::test]
    async fn serves_deepseek_engram_and_records_pdma_prefetch_telemetry() {
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "deepseek_v4_engram".into(),
            world_size: 8,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build engram app").router;

        let req = json!({
            "model": "deepseek_v4_engram",
            "messages": [{"role": "user", "content": "Engram conditional memory host prefetch test"}],
            "max_tokens": 16
        });
        let (st, _) = send_request(
            app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        let (st, status_body) = send_request(
            app.clone(),
            Request::get("/v1/engine/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status_json: Value = serde_json::from_str(&status_body).unwrap();
        assert_eq!(status_json["has_engram"], true);
        assert!(status_json["engram_pdma_transfers"].as_u64().unwrap() > 0);
        assert!(status_json["engram_pdma_bytes"].as_u64().unwrap() > 0);
    }

    #[tokio::test]
    async fn serves_diffusion_gemma_and_commits_block_causal_kv() {
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "diffusion_gemma".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build diffusion app").router;

        let req = json!({
            "model": "diffusion_gemma",
            "messages": [{"role": "user", "content": "Generate with block diffusion"}],
            "max_tokens": 64
        });
        let (st, body) = send_request(
            app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "diffusion response: {body}");
        assert!(body.contains("mode=block_diffusion"));

        let (st, status_body) = send_request(
            app.clone(),
            Request::get("/v1/engine/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status_json: Value = serde_json::from_str(&status_body).unwrap();
        assert_eq!(status_json["decode_loop"], "block_diffusion");
        assert!(status_json["diffusion_blocks_committed"].as_u64().unwrap() >= 1);
        assert!(status_json["diffusion_denoise_steps"].as_u64().unwrap() >= 2);
        // Each diffusion step executed B_diff=64 MME rows
        assert!(status_json["total_rows_executed"].as_u64().unwrap() >= 128);
    }

    #[tokio::test]
    async fn enforces_stop_holdback_filter_and_configurable_max_output_tokens() {
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            dp_replicas: 2,
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build app").router;

        // 1) Stop string split across chunk boundaries ("mode=") must halt cleanly with zero leak
        let chat_req = json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "Test stop holdback across chunks"}],
            "max_tokens": 2048,
            "stop": ["mode="]
        });
        let (st, body) = send_request(
            app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(chat_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "stop body: {body}");
        let chat_json: Value = serde_json::from_str(&body).unwrap();
        let content = chat_json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap();
        assert!(content.contains("glm53_flash"));
        assert!(!content.contains("mode="), "stop string leaked: {content:?}");
        assert!(!content.contains("ready"), "trailing text leaked: {content:?}");

        // 2) Verify max_output_tokens > 256 (2048) was respected and DP + stop telemetry updated
        let (st, status_body) = send_request(
            app.clone(),
            Request::get("/v1/engine/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status_json: Value = serde_json::from_str(&status_body).unwrap();
        assert_eq!(status_json["default_max_output_tokens"], 4096);
        assert_eq!(status_json["last_resolved_max_output_tokens"], 2048);
        assert_eq!(status_json["stop_string_halts"], 1);
        assert_eq!(status_json["dp_router"]["dp_replicas"], 2);
        assert_eq!(status_json["dp_router"]["total_routed"], 1);
        // Canonical GLM-5.3 Flash EOS IDs wired from model spec defaults
        let eos_arr = status_json["eos_token_ids"].as_array().unwrap();
        assert!(eos_arr.iter().any(|v| v.as_u64() == Some(154_820)));

        // 3) Send two long identical >128-token prompts to verify DP prefix-affinity routing
        let long_prompt = (0..160)
            .map(|i| format!("tok{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        for _ in 0..2 {
            let p_req = json!({
                "model": "glm53_flash",
                "messages": [{"role": "user", "content": long_prompt}],
            });
            let (st, _) = send_request(
                app.clone(),
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(p_req.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::OK);
        }
        let (st, status_body2) = send_request(
            app.clone(),
            Request::get("/v1/engine/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status_json2: Value = serde_json::from_str(&status_body2).unwrap();
        // Omitted max_tokens defaulted to 4096 (no longer capped at 256!)
        assert_eq!(status_json2["last_resolved_max_output_tokens"], 4096);
        assert_eq!(status_json2["dp_router"]["total_routed"], 3);
        assert!(status_json2["dp_router"]["prefix_affinity_hits"].as_u64().unwrap() >= 1);
    }

    #[tokio::test]
    async fn loads_real_hf_tokenizer_via_resin_recipe_and_counts_tokens() {
        // Minimal valid HuggingFace WordLevel tokenizer.json (no temp files required)
        let minimal_hf_tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {
                    "id": 0,
                    "content": "<unk>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                },
                {
                    "id": 2,
                    "content": "<|im_end|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                },
                {
                    "id": 5,
                    "content": "<|im_start|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                },
                {
                    "id": 6,
                    "content": "<think>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                },
                {
                    "id": 7,
                    "content": "</think>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }
            ],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false },
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "hello": 1,
                    "<|im_end|>": 2,
                    "gaudi": 3,
                    "banz": 4,
                    "<|im_start|>": 5,
                    "<think>": 6,
                    "</think>": 7,
                    "user": 8,
                    "assistant": 9
                },
                "unk_token": "<unk>"
            }
        });

        let tok = Arc::new(
            PromptTokenizer::from_json_bytes(
                minimal_hf_tokenizer_json.to_string().as_bytes(),
                "embedded_test_tokenizer.json",
            )
            .expect("load real HF tokenizer via resin-recipe"),
        );
        assert_eq!(tok.mode_name(), "hf_resin_recipe");
        assert_eq!(tok.encode("hello gaudi banz").unwrap(), vec![1, 3, 4]);
        // P0-5: Empty input returns Err rather than silent [16]!
        assert!(tok.encode("").is_err());
        assert_eq!(tok.probe_eos_token_ids(), vec![2]);
        assert!(tok.decode_tokens(&[1, 3]).unwrap().contains("hello"));

        let reg = ModelRegistry::with_builtin_presets();
        let spec = reg.get("qwen_engram").unwrap().clone();
        let cfg = ServerConfig {
            model_id: "qwen_engram".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            ..ServerConfig::default()
        };
        let app = build_http_app_with_tokenizer(&cfg, spec, tok)
            .expect("build app with HF tokenizer")
            .router;

        // Check /v1/engine/status reports hf_resin_recipe & probed EOS token ID 2
        let (st, status_body) = send_request(
            app.clone(),
            Request::get("/v1/engine/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status_json: Value = serde_json::from_str(&status_body).unwrap();
        assert_eq!(status_json["tokenizer_mode"], "hf_resin_recipe");
        let eos_arr = status_json["eos_token_ids"].as_array().unwrap();
        assert!(eos_arr.iter().any(|v| v.as_u64() == Some(2)));
        assert!(eos_arr.iter().any(|v| v.as_u64() == Some(151_645)));

        // Check Anthropic /v1/messages/count_tokens uses the real HF tokenizer
        let count_req = json!({
            "model": "qwen_engram",
            "messages": [{"role": "user", "content": "hello gaudi banz"}]
        });
        let (st, count_body) = send_request(
            app.clone(),
            Request::post("/v1/messages/count_tokens")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(count_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "count_tokens body: {count_body}");
        let count_json: Value = serde_json::from_str(&count_body).unwrap();
        // Includes Qwen chat template control tokens (<|im_start|>, user, hello, gaudi, banz, <|im_end|>, <|im_start|>, assistant, <think>)!
        assert_eq!(count_json["input_tokens"], 9);

        // P0-4: With enable_demo == false and V1 libbanz_f1.so, server MUST NOT return canned "[banz-f1:...] ready" text!
        if !crate::ffi::has_v2_abi() {
            let chat_req = json!({
                "model": "qwen_engram",
                "messages": [{"role": "user", "content": "hello gaudi banz"}],
                "max_tokens": 4
            });
            let (st, err_body) = send_request(
                app.clone(),
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(chat_req.to_string()))
                    .unwrap(),
            )
            .await;
            assert_ne!(st, StatusCode::OK);
            assert!(!err_body.contains("ready"));
        }
    }

    #[test]
    fn resolve_max_output_tokens_respects_default_and_context_cap() {
        // Default 4096 when omitted
        assert_eq!(resolve_max_output_tokens(None, 4096, 131_072, 100), 4096);
        // Values > 256 are no longer clamped to 256!
        assert_eq!(
            resolve_max_output_tokens(Some(16_384), 4096, 131_072, 100),
            16_384
        );
        // Capped cleanly at remaining context budget
        assert_eq!(
            resolve_max_output_tokens(Some(50_000), 4096, 8_192, 8_000),
            192
        );
    }

    #[tokio::test]
    async fn drains_over_4096_prefill_emits_length_reason_and_avoids_eos_fallback_collision() {
        // 1) Empty prompt fallback must NOT return token 1 (collides with Gemma/DeepSeek EOS!)
        assert_eq!(tokenize_deterministic("", 151_936), vec![16]);

        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let app_bundle = build_http_app(&cfg, &reg).expect("build app");
        let app = app_bundle.router;

        // 2) >4096-token prompt (5000 tokens -> 2 prefill chunks: 4096 + 904) drains all chunks!
        let huge_prompt = (0..5_000)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let long_req = json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": huge_prompt}],
            "max_tokens": 2
        });
        let (st, body) = send_request(
            app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(long_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "long prompt body: {body}");
        let resp_json: Value = serde_json::from_str(&body).unwrap();
        // max_tokens=2 <= executed decode rows -> FinishReason::Length!
        assert_eq!(resp_json["choices"][0]["finish_reason"], "length");

        // Verify all 5000 prefill tokens + decode rows were executed across multiple steps (>= 3 steps!)
        let steps = app_bundle.telemetry.steps_executed.load(Ordering::Relaxed);
        let total_rows = app_bundle.telemetry.total_rows_executed.load(Ordering::Relaxed);
        assert!(steps >= 3, "expected >=3 steps for 5000-tok prefill + decode, got {steps}");
        assert!(total_rows >= 5_001, "expected >=5001 rows, got {total_rows}");

        // 3) Stop-string reports actual emitted tokens (< full decode output) & finish_reason="stop"
        let stop_req = json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "short prompt"}],
            "max_tokens": 64,
            "stop": ["banz"]
        });
        let (st, stop_body) = send_request(
            app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(stop_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "stop body: {stop_body}");
        let stop_json: Value = serde_json::from_str(&stop_body).unwrap();
        assert_eq!(stop_json["choices"][0]["finish_reason"], "stop");
        assert!(stop_json["usage"]["completion_tokens"].as_u64().unwrap() <= 2);
    }

    #[tokio::test]
    async fn engine_status_exposes_ridge_buckets_grain_dual_step_and_mtp_cutoff() {
        let reg = ModelRegistry::with_builtin_presets();

        // 1) GLM-5.3 Flash: honest dual_step_ab telemetry, 128-tok KV / 4096-tok STATE grains, AR default
        let glm_cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let glm_app = build_http_app(&glm_cfg, &reg).expect("build glm app").router;
        let (st, body) = send_request(
            glm_app,
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            status_json["prefill_ridge_buckets"],
            json!([64, 128, 256, 512, 1024, 1536, 2048])
        );
        assert_eq!(status_json["prefix_block_grain_tokens"], 128);
        assert_eq!(status_json["state_checkpoint_grain_tokens"], 4096);
        // P1-15: Honestly report false until live dual-stream is wired.
        assert_eq!(status_json["dual_step_ab_enabled"], false);
        assert_eq!(status_json["dual_step_ab_planned"], true);
        assert_eq!(
            status_json["decode_interleave_budget"]["max_prefill_chunk_with_decode"],
            1024
        );
        assert_eq!(
            status_json["decode_interleave_budget"]["max_prefill_chunk_idle"],
            2048
        );
        assert_eq!(
            status_json["decode_interleave_budget"]["snap_chunks_to_ridge"],
            true
        );
        // Shipped `models/glm53_flash.json` now arms Speculative decode (DFlash2/MTP validated).
        assert_eq!(status_json["decode_loop"], "speculative");
        assert_eq!(status_json["mtp_cutoff_table"]["model_id"], "glm53_flash");
        assert_eq!(status_json["mtp_cutoff_table"]["speculation_enabled"], true);

        // Armed GLM-5.3-Flash MTP exposes conservative validated max_k = 1 cap (`P1-20`).
        let glm_armed_spec = reg
            .get("glm53_flash")
            .unwrap()
            .clone()
            .with_armed_speculation(crate::model_registry::DrafterKind::Mtp, 1);
        let demo_tok = Arc::new(PromptTokenizer::DeterministicFallback {
            vocab_size: glm_armed_spec.vocab_size,
        });
        let glm_armed_app = build_http_app_with_tokenizer(&glm_cfg, glm_armed_spec, demo_tok)
            .expect("build armed glm app")
            .router;
        let (st, armed_body) = send_request(
            glm_armed_app,
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let armed_json: Value = serde_json::from_str(&armed_body).unwrap();
        assert_eq!(armed_json["decode_loop"], "speculative");
        assert_eq!(armed_json["mtp_cutoff_table"]["speculation_enabled"], true);
        assert_eq!(armed_json["mtp_cutoff_table"]["cutoff_batch"], 32);
        assert_eq!(armed_json["mtp_cutoff_table"]["k3_max_batch"], 0);
        assert_eq!(armed_json["mtp_cutoff_table"]["k2_max_batch"], 0);
        assert_eq!(armed_json["mtp_cutoff_table"]["k1_max_batch"], 31);
        assert_eq!(
            armed_json["mtp_cutoff_table"]["ladder"],
            "K=1(B<=31) -> K=0(B>=32)"
        );

        // 2) Qwen4-35B-A3B: exact spec EOS [248044, 248046] (NO stale Qwen2/3 151645/151643!)
        let qwen_cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let qwen_app = build_http_app(&qwen_cfg, &reg).expect("build qwen app").router;
        let (st, qbody) = send_request(
            qwen_app,
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let q_json: Value = serde_json::from_str(&qbody).unwrap();
        assert_eq!(q_json["eos_token_ids"], json!([248_044, 248_046]));

        // 3) Block-Diffusion model: speculation_enabled=false, cutoff=0
        let diff_cfg = ServerConfig {
            model_id: "diffusion_gemma".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let diff_app = build_http_app(&diff_cfg, &reg).expect("build diff app").router;
        let (st, dbody) = send_request(
            diff_app,
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let d_json: Value = serde_json::from_str(&dbody).unwrap();
        assert_eq!(d_json["mtp_cutoff_table"]["speculation_enabled"], false);
        assert_eq!(d_json["mtp_cutoff_table"]["cutoff_batch"], 0);
    }

    #[tokio::test]
    async fn fails_closed_without_tokenizer_unless_demo_enabled() {
        let reg = ModelRegistry::with_builtin_presets();
        let prod_cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: false,
            ..ServerConfig::default()
        };
        let err = match build_http_app(&prod_cfg, &reg) {
            Ok(_) => panic!("expected fail-closed missing tokenizer error"),
            Err(e) => e,
        };
        assert!(err.contains("--tokenizer") || err.contains("--model-dir"));
    }

    #[test]
    fn renders_real_chat_templates_and_fails_closed_on_unknown_model_type() {
        let req = ConversationRequest {
            id: "req_1".into(),
            model: "test".into(),
            priority: None,
            messages: vec![
                json!({"role": "system", "content": "Be concise."}),
                json!({"role": "user", "content": "Hello Gaudi"}),
            ],
            tools: Vec::new(),
            max_output_tokens: Some(16),
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            seed: None,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: false,
            routed_dp_rank: None,
            stop: Vec::new(),
            reasoning_effort: None,
            cache_salt: None,
            chat_template_kwargs: None,
            extra: Default::default(),
        };

        let glm = render_chat_prompt(&ModelSpec::preset_glm53_flash(), &req)
            .expect("glm render")
            .rendered_text();
        assert!(
            glm.starts_with("[gMASK]<sop><|system|>Reasoning Effort: High"),
            "GLM must default explicitly to High (never silent Max), got: {glm:?}"
        );
        assert!(glm.contains("Be concise."));
        assert!(glm.contains("<|user|>Hello Gaudi"));

        let qwen = render_chat_prompt(&ModelSpec::preset_qwen4_35b_a3b(), &req)
            .expect("qwen render")
            .rendered_text();
        assert!(
            qwen.contains("<|im_start|>system\nReasoning effort is set to high.\n\nBe concise.<|im_end|>"),
            "got: {qwen:?}"
        );
        assert!(qwen.contains("<|im_start|>user\nHello Gaudi<|im_end|>"), "got: {qwen:?}");

        let gemma = render_chat_prompt(&ModelSpec::preset_diffusion_gemma(), &req)
            .expect("gemma render")
            .rendered_text();
        assert!(gemma.contains("<start_of_turn>system\nBe concise.<end_of_turn>"), "got: {gemma:?}");
        assert!(gemma.contains("<start_of_turn>user\nHello Gaudi<end_of_turn>"), "got: {gemma:?}");
        assert!(gemma.ends_with("<start_of_turn>model\n"));

        let mut unknown = ModelSpec::preset_glm53_flash();
        unknown.hf_model_type = Some("totally_unknown_arch".into());
        assert!(render_chat_prompt(&unknown, &req).is_err());
    }

    #[tokio::test]
    async fn multiturn_followup_hits_longest_prefix_and_supersedes_same_session() {
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let app_bundle = build_http_app(&cfg, &reg).expect("build app");
        let app = app_bundle.router;

        let shared_sys = (0..180)
            .map(|i| format!("sys{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let turn1 = json!({
            "model": "qwen4_35b_a3b",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "first question here"}
            ],
            "max_tokens": 8
        });
        let (st, _) = send_request(
            app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "conv-alpha-42")
                .body(Body::from(turn1.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        // Turn 2 grows longer (>256 tokens) sharing Turn 1's prefix under the same x-session-id!
        let extra_turn = (0..160)
            .map(|i| format!("follow{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let turn2 = json!({
            "model": "qwen4_35b_a3b",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "first question here"},
                {"role": "assistant", "content": "prior answer"},
                {"role": "user", "content": extra_turn}
            ],
            "max_tokens": 8
        });
        let (st, _) = send_request(
            app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "conv-alpha-42")
                .body(Body::from(turn2.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        assert!(
            app_bundle.telemetry.prefix_cache_hits.load(Ordering::Relaxed) >= 1,
            "growing turn 2 must hit longest prefix from turn 1"
        );
        assert!(
            app_bundle
                .telemetry
                .prefix_cache_supersedes
                .load(Ordering::Relaxed)
                >= 1,
            "turn 2 in same session must supersede turn 1's snapshot"
        );
    }

    #[tokio::test]
    async fn prefix_hit_does_not_skip_prefill_while_skip_disabled() {
        // Track C R1 regression: default `enable_prefix_prefill_skip` MUST be `false`.
        assert!(!ServerConfig::default().enable_prefix_prefill_skip);

        let reg = ModelRegistry::with_builtin_presets();
        let shared_prefix = (0..160)
            .map(|i| format!("pfx{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let unrelated_prompt = (0..160)
            .map(|i| format!("other{i}"))
            .collect::<Vec<_>>()
            .join(" ");

        // Build server with default `enable_prefix_prefill_skip == false`.
        let cfg_safe = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let safe_bundle = build_http_app(&cfg_safe, &reg).expect("build safe app");
        let safe_app = safe_bundle.router;

        let make_body = |msg: &str| {
            json!({
                "model": "glm53_flash",
                "messages": [{"role": "user", "content": msg}],
                "max_tokens": 2
            })
            .to_string()
        };

        // Request A populates prefix cache (>128 tokens).
        let (st, body_a) = send_request(
            safe_app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "sess-a")
                .body(Body::from(make_body(&format!("{shared_prefix} tailA"))))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "req A: {body_a}");
        let resp_a: Value = serde_json::from_str(&body_a).unwrap();
        let prompt_toks_a = resp_a["usage"]["prompt_tokens"].as_u64().unwrap();
        assert!(prompt_toks_a >= 160);

        // Request B is an unrelated request (would overwrite shared identity KV blocks 0..N).
        let (st, _) = send_request(
            safe_app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "sess-b")
                .body(Body::from(make_body(&unrelated_prompt)))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        // Request C (second unrelated session) hits A's 128-token prefix in telemetry,
        // but MUST execute the FULL prompt prefill (`rows_delta >= prompt_toks_c`)!
        let rows_before_c = safe_bundle
            .telemetry
            .total_rows_executed
            .load(Ordering::Relaxed);
        let hits_before_c = safe_bundle
            .telemetry
            .prefix_cache_hits
            .load(Ordering::Relaxed);
        let (st, body_c) = send_request(
            safe_app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "sess-c")
                .body(Body::from(make_body(&format!("{shared_prefix} tailC"))))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "req C: {body_c}");
        let resp_c: Value = serde_json::from_str(&body_c).unwrap();
        let prompt_toks_c = resp_c["usage"]["prompt_tokens"].as_u64().unwrap();
        let rows_after_c = safe_bundle
            .telemetry
            .total_rows_executed
            .load(Ordering::Relaxed);
        let hits_after_c = safe_bundle
            .telemetry
            .prefix_cache_hits
            .load(Ordering::Relaxed);

        assert!(
            hits_after_c > hits_before_c,
            "prefix cache lookup hit must still be recorded for telemetry"
        );
        let rows_delta_c = rows_after_c - rows_before_c;
        assert!(
            rows_delta_c >= prompt_toks_c,
            "prefill must NOT be skipped while enable_prefix_prefill_skip=false: \
             executed {rows_delta_c} rows < prompt_tokens {prompt_toks_c}"
        );

        // Also exercise the real C ABI v2 decode path when ABI v2 `libbanz_f1.so` is linked.
        if crate::ffi::has_v2_abi() {
            let mut vocab = serde_json::Map::new();
            vocab.insert("<unk>".into(), json!(0));
            vocab.insert("<|im_start|>".into(), json!(1));
            vocab.insert("<|im_end|>".into(), json!(2));
            vocab.insert("hello".into(), json!(3));
            vocab.insert("alpha".into(), json!(4));
            vocab.insert("beta".into(), json!(5));
            vocab.insert("<think>".into(), json!(6));
            vocab.insert("</think>".into(), json!(7));
            vocab.insert("user".into(), json!(8));
            vocab.insert("assistant".into(), json!(9));
            let tok_json = json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [
                    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 6, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 7, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ],
                "normalizer": null,
                "pre_tokenizer": {"type": "WhitespaceSplit"},
                "post_processor": null,
                "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
            });
            let tok = Arc::new(
                PromptTokenizer::from_json_bytes(
                    tok_json.to_string().as_bytes(),
                    "v2_prefix_test_tok.json",
                )
                .expect("load test tokenizer"),
            );
            let spec = ModelSpec::preset_qwen4_35b_a3b();
            let v2_cfg = ServerConfig {
                model_id: "qwen4_35b_a3b".into(),
                world_size: 1,
                dry_run_cpu_only: true,
                enable_demo: false,
                ..ServerConfig::default()
            };
            let v2_bundle =
                build_http_app_with_tokenizer(&v2_cfg, spec, tok).expect("build v2 app");
            let v2_app = v2_bundle.router;
            let long_hello = std::iter::repeat_n("hello", 150)
                .collect::<Vec<_>>()
                .join(" ");
            let v2_req = |tail: &str| {
                json!({
                    "model": "qwen4_35b_a3b",
                    "messages": [{"role": "user", "content": format!("{long_hello} {tail}")}],
                    "max_tokens": 1
                })
                .to_string()
            };
            let (st1, b1) = send_request(
                v2_app.clone(),
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-session-id", "v2-a")
                    .body(Body::from(v2_req("alpha")))
                    .unwrap(),
            )
            .await;
            assert_eq!(st1, StatusCode::OK, "v2 req 1: {b1}");
            let rows_before = v2_bundle
                .telemetry
                .total_rows_executed
                .load(Ordering::Relaxed);
            let (st2, b2) = send_request(
                v2_app.clone(),
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-session-id", "v2-b")
                    .body(Body::from(v2_req("beta")))
                    .unwrap(),
            )
            .await;
            assert_eq!(st2, StatusCode::OK, "v2 req 2: {b2}");
            let rows_after = v2_bundle
                .telemetry
                .total_rows_executed
                .load(Ordering::Relaxed);
            let j2: Value = serde_json::from_str(&b2).unwrap();
            let p2 = j2["usage"]["prompt_tokens"].as_u64().unwrap();
            assert!(v2_bundle.telemetry.prefix_cache_hits.load(Ordering::Relaxed) >= 1);
            assert!(
                rows_after - rows_before >= p2,
                "v2 path skipped prefill despite enable_prefix_prefill_skip=false: delta={} < p2={}",
                rows_after - rows_before,
                p2
            );
        }
    }

    #[tokio::test]
    async fn qwen4_uses_ple_prime_layout_and_records_prime_pdma_telemetry() {
        // Track C P0-12: Qwen4 selects consecutive-prime `PlePrimeLayout`, DeepSeek uses uniform, GLM none.
        let qwen_spec = ModelSpec::preset_qwen4_35b_a3b();
        let qwen_layout = ServerEngramLayout::from_spec(&qwen_spec)
            .expect("build qwen4 PLE layout")
            .expect("qwen4 has PLE layout");
        assert_eq!(qwen_layout.kind_name(), "ple_prime");
        match &qwen_layout {
            ServerEngramLayout::PlePrime { layouts } => {
                assert_eq!(layouts.len(), 1);
                let ple = &layouts[0];
                assert_eq!(ple.layer_id, 1);
                assert_eq!(ple.hash_cols(), 16);
                assert_eq!(ple.packed_row_bytes, 128);
                assert_eq!(ple.pad_token_id, 248_044);
                assert!(ple.head_table_sizes.iter().all(|&p| p >= 10_000_000));
                assert!(
                    ple.head_table_sizes
                        .iter()
                        .all(|&p| crate::engram_prefetch::is_prime_u64(p))
                );
            }
            ServerEngramLayout::Uniform(_) => panic!("qwen4 must use PlePrimeLayout, not Uniform"),
        }

        let ds_layout = ServerEngramLayout::from_spec(&ModelSpec::preset_deepseek_v4_engram())
            .expect("build deepseek layout")
            .expect("deepseek has engram");
        assert_eq!(ds_layout.kind_name(), "uniform_engram");
        assert!(
            ServerEngramLayout::from_spec(&ModelSpec::preset_glm53_flash())
                .expect("glm layout")
                .is_none()
        );

        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            ..ServerConfig::default()
        };
        let app_bundle = build_http_app(&cfg, &reg).expect("build qwen4 app");
        let app = app_bundle.router;

        let req = json!({
            "model": "qwen4_35b_a3b",
            "messages": [{"role": "user", "content": "Qwen4 prime PLE host prefetch test"}],
            "max_tokens": 4
        });
        let (st, body) = send_request(
            app.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "qwen4 chat: {body}");

        let (st, status_body) = send_request(
            app,
            Request::get("/v1/engine/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status: Value = serde_json::from_str(&status_body).unwrap();
        assert_eq!(status["engram_layout_kind"], "ple_prime");
        assert_eq!(status["prefix_prefill_skip_enabled"], false);
        let xfers = status["engram_pdma_transfers"].as_u64().unwrap();
        let bytes = status["engram_pdma_bytes"].as_u64().unwrap();
        assert!(xfers >= 16, "expected >= 16 PLE row transfers, got {xfers}");
        assert_eq!(bytes, xfers * 128, "expected 128B F8_E4M3 PLE rows");
    }

    #[test]
    fn reasoning_policy_qwen4_efforts_preserve_thinking_and_force_conflicts() {
        let qwen_spec = ModelSpec::preset_qwen4_35b_a3b();
        let make_req = |effort: Option<&str>, extra: Option<Map<String, Value>>| {
            ConversationRequest {
                id: "rp_1".into(),
                model: "qwen4_35b_a3b".into(),
                priority: None,
                messages: vec![
                    json!({"role": "user", "content": "Turn 1"}),
                    json!({
                        "role": "assistant",
                        "reasoning_content": "prior chain of thought",
                        "content": "Answer 1"
                    }),
                    json!({"role": "user", "content": "Turn 2"}),
                ],
                tools: Vec::new(),
                max_output_tokens: Some(32),
                temperature: 0.0,
                top_p: 1.0,
                top_k: None,
                seed: None,
                logprobs: false,
                top_logprobs: 0,
                prompt_logprobs: false,
                routed_dp_rank: None,
                stop: Vec::new(),
                reasoning_effort: effort.map(str::to_string),
                cache_salt: None,
                chat_template_kwargs: extra,
                extra: Default::default(),
            }
        };

        // 1) Default Qwen4 policy: `high`, `preserve_thinking = true`, opens `<think>\n`.
        let def_policy = ReasoningPolicy::for_spec(&qwen_spec);
        assert_eq!(def_policy.default_effort, ReasoningEffortLevel::High);
        assert!(def_policy.preserve_thinking);
        let rendered_high = render_chat_prompt_with_policy(&qwen_spec, &make_req(None, None), &def_policy)
            .expect("qwen4 high")
            .rendered_text();
        assert!(
            rendered_high.contains("<|im_start|>system\nReasoning effort is set to high.<|im_end|>"),
            "got: {rendered_high:?}"
        );
        assert!(
            rendered_high.contains("prior chain of thought"),
            "preserve_thinking=true must keep prior assistant reasoning: {rendered_high:?}"
        );
        assert!(rendered_high.ends_with("<|im_start|>assistant\n<think>\n"));

        // 2) Server override `--reasoning-effort xhigh` -> `Reasoning effort is set to xhigh.`.
        let xhigh_cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            reasoning_effort: Some("xhigh".into()),
            ..ServerConfig::default()
        };
        let xhigh_policy = ReasoningPolicy::from_server_config(&xhigh_cfg, &qwen_spec)
            .expect("xhigh policy");
        assert_eq!(xhigh_policy.default_effort, ReasoningEffortLevel::XHigh);
        let rendered_xhigh =
            render_chat_prompt_with_policy(&qwen_spec, &make_req(None, None), &xhigh_policy)
                .expect("qwen4 xhigh")
                .rendered_text();
        assert!(
            rendered_xhigh.contains("Reasoning effort is set to xhigh."),
            "got: {rendered_xhigh:?}"
        );

        // 3) Low & Off (when force_thinking == false).
        let rendered_low =
            render_chat_prompt_with_policy(&qwen_spec, &make_req(Some("low"), None), &def_policy)
                .expect("qwen4 low")
                .rendered_text();
        assert!(rendered_low.contains("Reasoning effort is set to low."));
        let rendered_off =
            render_chat_prompt_with_policy(&qwen_spec, &make_req(Some("off"), None), &def_policy)
                .expect("qwen4 off")
                .rendered_text();
        assert!(!rendered_off.contains("Reasoning effort is set to"));
        assert!(rendered_off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // 4) `--force-thinking` (Reject): rejects server `--reasoning-effort off` AND per-request `off` / `enable_thinking=false`.
        let bad_cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            reasoning_effort: Some("off".into()),
            force_thinking: true,
            force_thinking_action: ForceThinkingAction::Reject,
            ..ServerConfig::default()
        };
        assert!(ReasoningPolicy::from_server_config(&bad_cfg, &qwen_spec).is_err());

        let force_reject = ReasoningPolicy {
            default_effort: ReasoningEffortLevel::XHigh,
            force_thinking: true,
            force_action: ForceThinkingAction::Reject,
            preserve_thinking: true,
            clear_thinking: false,
        };
        assert!(
            render_chat_prompt_with_policy(&qwen_spec, &make_req(Some("off"), None), &force_reject)
                .is_err()
        );
        let mut disable_kw = Map::new();
        disable_kw.insert("enable_thinking".into(), Value::Bool(false));
        assert!(
            render_chat_prompt_with_policy(&qwen_spec, &make_req(None, Some(disable_kw.clone())), &force_reject)
                .is_err()
        );

        // 5) `--force-thinking` (UpgradeToDefault): upgrades `off` / `enable_thinking=false` to `default_effort` (`xhigh`).
        let force_upgrade = ReasoningPolicy {
            default_effort: ReasoningEffortLevel::XHigh,
            force_thinking: true,
            force_action: ForceThinkingAction::UpgradeToDefault,
            preserve_thinking: true,
            clear_thinking: false,
        };
        let upgraded =
            render_chat_prompt_with_policy(&qwen_spec, &make_req(Some("off"), None), &force_upgrade)
                .expect("upgraded off -> xhigh")
                .rendered_text();
        assert!(upgraded.contains("Reasoning effort is set to xhigh."));
        assert!(upgraded.ends_with("<|im_start|>assistant\n<think>\n"));
        let upgraded_kw = render_chat_prompt_with_policy(
            &qwen_spec,
            &make_req(None, Some(disable_kw.clone())),
            &force_upgrade,
        )
        .expect("upgraded enable_thinking=false -> xhigh")
        .rendered_text();
        assert!(upgraded_kw.contains("Reasoning effort is set to xhigh."));

        // 6) Per-request conflict (`enable_thinking=false` + `reasoning_effort=high`) rejected when not upgrading.
        assert!(
            render_chat_prompt_with_policy(&qwen_spec, &make_req(Some("high"), Some(disable_kw)), &def_policy)
                .is_err()
        );

        // 7) Qwen4 stale EOS [151645, 151643] is normalized to canonical [248046, 248044]!
        let mut stale_qwen4 = qwen_spec;
        stale_qwen4.eos_token_ids = vec![151_645, 151_643];
        let tok = PromptTokenizer::DeterministicFallback {
            vocab_size: stale_qwen4.vocab_size,
        };
        let resolved = resolve_eos_token_ids(&ServerConfig::default(), &stale_qwen4, &tok);
        assert_eq!(resolved, vec![248_044, 248_046]);
    }

    #[test]
    fn reasoning_policy_glm53_defaults_explicitly_to_high_never_silent_max() {
        let glm_spec = ModelSpec::preset_glm53_flash();
        let policy = ReasoningPolicy::for_spec(&glm_spec);
        assert_eq!(policy.default_effort, ReasoningEffortLevel::High);
        assert!(!policy.clear_thinking);

        let req = ConversationRequest {
            id: "glm_rp".into(),
            model: "glm53_flash".into(),
            priority: None,
            messages: vec![
                json!({"role": "user", "content": "First"}),
                json!({
                    "role": "assistant",
                    "reasoning_content": "retained glm thought",
                    "content": "Done"
                }),
                json!({"role": "user", "content": "Second"}),
            ],
            tools: Vec::new(),
            max_output_tokens: Some(32),
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            seed: None,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: false,
            routed_dp_rank: None,
            stop: Vec::new(),
            reasoning_effort: None,
            cache_salt: None,
            chat_template_kwargs: None,
            extra: Default::default(),
        };

        let rendered = render_chat_prompt_with_policy(&glm_spec, &req, &policy)
            .expect("glm default render")
            .rendered_text();
        assert!(
            rendered.starts_with("[gMASK]<sop><|system|>Reasoning Effort: High"),
            "GLM must NEVER fall through to silent Max, got: {rendered:?}"
        );
        assert!(!rendered.contains("Reasoning Effort: Max"));
        assert!(
            rendered.contains("retained glm thought"),
            "clear_thinking=false must preserve prior GLM reasoning: {rendered:?}"
        );

        // Explicit `xhigh` or `max` opts into `Reasoning Effort: Max`; `off` is rejected.
        let mut req_max = req.clone();
        req_max.reasoning_effort = Some("max".into());
        let rendered_max = render_chat_prompt_with_policy(&glm_spec, &req_max, &policy)
            .expect("glm explicit max")
            .rendered_text();
        assert!(rendered_max.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Max"));

        let mut req_off = req;
        req_off.reasoning_effort = Some("off".into());
        assert!(render_chat_prompt_with_policy(&glm_spec, &req_off, &policy).is_err());

        // `clear_thinking = true` override clears pre-latest-user reasoning when requested.
        let glm_clear_cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            clear_thinking: Some(true),
            ..ServerConfig::default()
        };
        let clear_policy = ReasoningPolicy::from_server_config(&glm_clear_cfg, &glm_spec).unwrap();
        assert!(clear_policy.clear_thinking);
        assert_eq!(clear_policy.default_effort, ReasoningEffortLevel::High);
    }

    #[tokio::test]
    async fn get_engine_levers_returns_76_levers_and_all_specs_pass_strict_production() {
        let reg = ModelRegistry::with_builtin_presets();

        // 1) All 8 embedded models/*.json specs merge cleanly under strict_production().
        for (name, raw) in [
            ("glm53_flash.json", BUILTIN_GLM53_FLASH_JSON),
            ("qwen4_35b_a3b.json", BUILTIN_QWEN4_35B_A3B_JSON),
            ("deepseek_v4_engram.json", BUILTIN_DEEPSEEK_V4_ENGRAM_JSON),
            ("minimax_m3.json", BUILTIN_MINIMAX_M3_JSON),
            ("qwen_engram.json", BUILTIN_QWEN_ENGRAM_JSON),
            ("diffusion_gemma.json", BUILTIN_DIFFUSION_GEMMA_JSON),
            ("ernie55_flash.json", BUILTIN_ERNIE55_FLASH_JSON),
            ("mimo_v26_flash.json", BUILTIN_MIMO_V26_FLASH_JSON),
        ] {
            let mut l = SpeedLevers::default();
            l.merge_model_spec_json(raw, ApplyOptions::strict_production())
                .unwrap_or_else(|e| panic!("{name} failed strict_production merge: {e}"));
            l.validate(ApplyOptions::strict_production())
                .unwrap_or_else(|e| panic!("{name} failed strict_production validate: {e}"));
        }

        // 2) GLM-5.3-Flash GET /v1/engine/levers returns 200 application/json with all 76 levers,
        //    plus explicit --lever reasoning_effort=xhigh maps wire effort to "max" and syncs policy.
        let glm_cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            strict_levers: true,
            apply_env_levers: false,
            lever_overrides: vec!["reasoning_effort=xhigh".into()],
            ..ServerConfig::default()
        };
        let glm_bundle = build_http_app(&glm_cfg, &reg).expect("build glm app with levers");
        assert_eq!(glm_bundle.levers.drafter_mode, DrafterMode::DFlash2);
        let resp = glm_bundle
            .router
            .clone()
            .oneshot(Request::get("/v1/engine/levers").body(Body::empty()).unwrap())
            .await
            .expect("levers response");
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(ct.contains("application/json"), "unexpected content-type: {ct:?}");
        let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(body_bytes.to_vec()).unwrap();
        let levers_json: Value = serde_json::from_str(&body).expect("valid levers JSON");
        assert_eq!(levers_json["schema_version"], 1);
        assert_eq!(levers_json["lever_count"], 78);
        assert_eq!(levers_json["levers"].as_array().unwrap().len(), 78);
        assert_eq!(levers_json["model_id"], "glm-5.3-flash");
        assert_eq!(levers_json["resolved_reasoning_effort"], "max");
        assert_eq!(levers_json["summary"]["safe"], 63);
        assert_eq!(levers_json["summary"]["experimental"], 12);
        assert_eq!(levers_json["summary"]["experimental_enabled"], 0);
        assert_eq!(levers_json["summary"]["hw_fault_gated"], 3);

        let (st, status_body) = send_request(
            glm_bundle.router,
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status_json: Value = serde_json::from_str(&status_body).unwrap();
        assert_eq!(status_json["active_levers_count"], 78);
        assert!(status_json["overridden_levers_count"].as_u64().unwrap() > 0);
        assert_eq!(status_json["active_drafter_mode"], "dflash2");
        assert_eq!(status_json["reasoning_policy"]["default_effort"], "xhigh");
        assert_eq!(status_json["decode_loop"], "speculative");

        // 3) Qwen4-35B-A3B declarative levers pass strict_production with expected safe knobs.
        let qwen_cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            strict_levers: true,
            apply_env_levers: false,
            ..ServerConfig::default()
        };
        let qwen_bundle = build_http_app(&qwen_cfg, &reg).expect("build qwen4 strict app");
        assert_eq!(qwen_bundle.levers.drafter_mode, DrafterMode::DFlash2);
        assert_eq!(qwen_bundle.levers.kv_mode, crate::speed_levers::KvMode::Int4);
        assert!(qwen_bundle.levers.ocp_fp8_div2);
        assert!(!qwen_bundle.levers.prmoe_swz_f8);
        assert!(qwen_bundle.levers.fused_hc_post_norm);
        assert_eq!(
            qwen_bundle.telemetry.reasoning_policy.default_effort,
            ReasoningEffortLevel::High
        );
    }

    #[tokio::test]
    async fn rejects_hw_fault_gated_edma_and_bf16_kv_policy_levers() {
        let reg = ModelRegistry::with_builtin_presets();

        // 1) Hardware-fault-gated dynamic_edma_wd_ctxt=on MUST fail closed even in permissive mode.
        let edma_cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            strict_levers: false,
            apply_env_levers: false,
            lever_overrides: vec!["dynamic_edma_wd_ctxt=on".into()],
            ..ServerConfig::default()
        };
        let edma_err = match build_http_app(&edma_cfg, &reg) {
            Ok(_) => panic!("expected fail-closed HwFaultGated error"),
            Err(e) => e,
        };
        assert!(
            edma_err.contains("dynamic_edma_wd_ctxt")
                && edma_err.contains("SILICON_GATES_PASS3_RECEIPT.md"),
            "unexpected edma error: {edma_err}"
        );

        // 2) Permanent <= 4-bit KV policy MUST reject bf16, fp8_e4m3, and bit3_qjl1_425.
        for bad_kv in ["kv_mode=bf16", "kv_mode=fp8_e4m3", "kv_mode=bit3_qjl1_425"] {
            let kv_cfg = ServerConfig {
                model_id: "qwen4_35b_a3b".into(),
                world_size: 1,
                dry_run_cpu_only: true,
                enable_demo: true,
                apply_env_levers: false,
                lever_overrides: vec![bad_kv.into()],
                ..ServerConfig::default()
            };
            let kv_err = match build_http_app(&kv_cfg, &reg) {
                Ok(_) => panic!("expected KV policy rejection for {bad_kv}"),
                Err(e) => e,
            };
            assert!(
                kv_err.contains("enforce_4bit_kv_policy"),
                "unexpected KV error for {bad_kv}: {kv_err}"
            );
        }

        // 3) Strict production mode permits promoted safe levers (prmoe_fp8_act, resident_hot_swap)
        //    and MUST reject experimental levers (both bool chained_step_ecb=on and enum expert_parallel_moe=ep4).
        let promoted_cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            strict_levers: true,
            apply_env_levers: false,
            lever_overrides: vec!["prmoe_fp8_act=on".into(), "resident_hot_swap=on".into()],
            ..ServerConfig::default()
        };
        assert!(build_http_app(&promoted_cfg, &reg).is_ok());

        for exp_override in ["chained_step_ecb=on", "expert_parallel_moe=ep4"] {
            let strict_cfg = ServerConfig {
                model_id: "qwen4_35b_a3b".into(),
                world_size: 1,
                dry_run_cpu_only: true,
                enable_demo: true,
                strict_levers: true,
                apply_env_levers: false,
                lever_overrides: vec![exp_override.into()],
                ..ServerConfig::default()
            };
            assert!(
                build_http_app(&strict_cfg, &reg).is_err(),
                "expected strict_levers to reject {exp_override}"
            );
        }

        // 4) Qwen4 still rejects reasoning_effort=max when supplied via --lever.
        let bad_effort_cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            lever_overrides: vec!["reasoning_effort=max".into()],
            ..ServerConfig::default()
        };
        assert!(build_http_app(&bad_effort_cfg, &reg).is_err());
    }

    #[tokio::test]
    async fn prompt_lookup_drafter_arms_and_drafts_continuations_smoke() {
        // 1) Direct control-plane helper smoke test (None -> None, repeated suffix -> exact continuation).
        assert!(try_prompt_lookup_draft(None, &[10, 20, 30], 4).is_none());
        let mut pl = PromptLookupDrafter::new(PromptLookupConfig::default());
        pl.ingest_prompt(&[10, 20, 30, 40, 50, 60, 10, 20, 30]);
        let hit = try_prompt_lookup_draft(Some(&mut pl), &[10, 20, 30], 3)
            .expect("expected exact 3-gram prompt_lookup hit");
        assert_eq!(hit.matched_ngram, 3);
        assert_eq!(hit.tokens, vec![40, 50, 60]);
        assert_eq!(pl.stats().hits, 1);

        // 2) Server creation with --lever drafter_mode=prompt_lookup arms GE_DRAFTER_PROMPT_LOOKUP (6),
        //    instantiates PromptLookupDrafter, and produces cross-turn suffix draft hits cleanly.
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            strict_levers: true,
            apply_env_levers: false,
            lever_overrides: vec!["drafter_mode=prompt_lookup".into()],
            ..ServerConfig::default()
        };
        let bundle = build_http_app(&cfg, &reg).expect("build prompt_lookup app");
        assert!(bundle.telemetry.prompt_lookup_enabled);
        assert_eq!(
            bundle.spec.decode_loop,
            DecodeLoopMode::Speculative {
                drafter: DrafterKind::PromptLookup,
                max_draft_k: 8,
            }
        );

        let repeated_req = json!({
            "model": "qwen4_35b_a3b",
            "messages": [{"role": "user", "content": "repeat alpha beta gamma delta epsilon"}],
            "max_tokens": 8
        });
        for _ in 0..2 {
            let (st, body) = send_request(
                bundle.router.clone(),
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(repeated_req.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "prompt_lookup chat body: {body}");
        }

        let (st, status_body) = send_request(
            bundle.router,
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status_json: Value = serde_json::from_str(&status_body).unwrap();
        assert_eq!(status_json["decode_loop"], "speculative");
        assert_eq!(status_json["active_drafter_mode"], "prompt_lookup");
        assert_eq!(status_json["prompt_lookup_enabled"], true);
        assert!(
            status_json["prompt_lookup_hits"].as_u64().unwrap() >= 1,
            "expected >= 1 prompt_lookup hit across repeated turns, status={status_body}"
        );
        assert!(
            status_json["prompt_lookup_tokens_drafted"].as_u64().unwrap() >= 1,
            "expected >= 1 drafted token, status={status_body}"
        );

        // 3) Explicitly armed PromptLookup spec also initializes cleanly via C ABI kind 6.
        let armed_spec = ModelSpec::preset_glm53_flash()
            .with_armed_speculation(DrafterKind::PromptLookup, 4);
        let tok = Arc::new(PromptTokenizer::DeterministicFallback {
            vocab_size: armed_spec.vocab_size,
        });
        let armed_cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            ..ServerConfig::default()
        };
        let armed_bundle = build_http_app_with_tokenizer(&armed_cfg, armed_spec, tok)
            .expect("build explicitly armed prompt_lookup app");
        assert!(armed_bundle.telemetry.prompt_lookup_enabled);
    }

    #[tokio::test]
    async fn mock_runner_sse_streams_reasoning_tool_calls_bitmask_cancel_and_errors() {
        let script = r#"
import json, sys, time
print(json.dumps({"event": "ready", "model": "mock-glm53"}), flush=True)
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        print(json.dumps({"event": "pong", "seq": msg.get("seq", 0)}), flush=True)
        continue
    if cmd == "shutdown":
        sys.exit(0)
    if cmd == "cancel":
        continue
    if cmd != "generate":
        continue
    rid = msg["id"]
    pids = msg.get("prompt_ids", [])
    if msg.get("max_tokens") == 1 and pids == [42]:
        print(json.dumps({"id": rid, "tok": 77, "text": "ok", "is_thinking": False, "prob": 0.99, "done": True, "stats": {"output_tokens": 1, "free_hbm_gib": 60.0}}), flush=True)
        continue
    bm = msg.get("vocab_bitmask")
    if bm is not None:
        assert bm["kernel"] == "apply_vocab_bitmask"
        print(json.dumps({"id": rid, "tok": 10, "text": "{\"mode\":\"" + bm["mode"] + "\"}", "is_thinking": False, "prob": 0.9, "done": True, "stats": {"output_tokens": 1, "cached_tokens": 128}}), flush=True)
        continue
    if msg.get("seed") == 666:
        print(json.dumps({"id": rid, "done": True, "error": "injected card fault"}), flush=True)
        continue
    if msg.get("seed") == 777:
        print(json.dumps({"id": rid, "tok": 12, "text": "x", "score_nan": True, "done": False}), flush=True)
        continue
    if msg.get("seed") == 888:
        for _ in range(16):
            print(json.dumps({"id": rid, "tok": 55, "text": "a", "prob": 0.9, "done": False}), flush=True)
        print(json.dumps({"id": rid, "done": True}), flush=True)
        continue
    if msg.get("seed") == 999:
        print(json.dumps({"id": rid, "tok": 1, "text": "begin", "prob": 0.8, "done": False}), flush=True)
        time.sleep(0.4)
        continue
    print(json.dumps({"id": rid, "tok": 1, "text": "chain ", "is_thinking": True, "prob": 0.8, "done": False}), flush=True)
    print(json.dumps({"id": rid, "tok": 2, "text": "of thought", "is_thinking": True, "prob": 0.8, "done": False}), flush=True)
    print(json.dumps({"id": rid, "tok": 3, "text": "hello ", "is_thinking": False, "prob": 0.9, "done": False}), flush=True)
    print(json.dumps({"id": rid, "tok": 4, "text": "<tool_call>{\"name\":\"ping\",\"arguments\":{\"n\":1}}</tool_call>", "is_thinking": False, "prob": 0.9, "done": True, "stats": {"output_tokens": 4, "draft_k": 3, "accepted_drafts": 2.0, "step_ms": 12.0, "free_hbm_gib": 58.0}}), flush=True)
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            host_kv_cache_gib: 1.0,
            min_free_hbm_gib: 2.0,
            max_repeat_window: 8,
            boot_check_prompt_id: Some(42),
            boot_check_expected_tok: Some(77),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build runner-backed app");

        // Wait for 1-token golden boot check to reach PASS so /ready returns 200.
        let mut ready_ok = false;
        for _ in 0..80 {
            let (st, body) = send_request(
                app.router.clone(),
                Request::get("/ready").body(Body::empty()).unwrap(),
            )
            .await;
            if st == StatusCode::OK {
                let v: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(v["boot_check"], "pass");
                ready_ok = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(ready_ok, "/ready never transitioned to pass");

        let (hst, hbody) = send_request(
            app.router.clone(),
            Request::get("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(hst, StatusCode::OK);
        let hv: Value = serde_json::from_str(&hbody).unwrap();
        assert_eq!(hv["status"], "ok");
        assert_eq!(hv["boot_check"], "pass");
        assert_eq!(hv["host_kv_offload"]["enabled"], true);

        // 1) Streaming SSE /v1/chat/completions with reasoning_content + tool call.
        let sse_body = serde_json::json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": 32,
            "temperature": 0.5,
            "top_k": 40,
            "top_p": 0.95,
            "min_p": 0.05
        });
        let (st, sse_text) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(sse_body.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(sse_text.contains("reasoning_content"), "missing reasoning_content: {sse_text}");
        assert!(sse_text.contains("of thought"), "missing thought text: {sse_text}");
        assert!(sse_text.contains("tool_calls"), "missing tool_calls: {sse_text}");
        assert!(sse_text.contains("[DONE]"), "missing SSE [DONE]: {sse_text}");

        // 2) Structured-output json_object passes apply_vocab_bitmask metadata to runner.
        let json_req = serde_json::json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "emit json"}],
            "response_format": {"type": "json_object"},
            "max_tokens": 16
        });
        let (jst, jbody) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(jst, StatusCode::OK);
        let jv: Value = serde_json::from_str(&jbody).unwrap();
        assert_eq!(jv["choices"][0]["message"]["content"], "{\"mode\":\"json_object\"}");
        assert_eq!(app.telemetry.bitmask_requests_total.load(Ordering::Relaxed), 1);

        // 3) Error propagation from runner.
        let err_req = serde_json::json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "fail"}],
            "seed": 666,
            "max_tokens": 8
        });
        let (est, ebody) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(err_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(est, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(ebody.contains("injected card fault"), "ebody={ebody}");

        // 4) Streaming NaN score guard & exact repetition-loop guard abort cleanly!
        let nan_req = serde_json::json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "nan"}],
            "seed": 777,
            "max_tokens": 8
        });
        let (nst, nbody) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(nan_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(nst, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(nbody.contains("non-finite"), "nbody={nbody}");
        assert_eq!(app.telemetry.nan_guard_aborts.load(Ordering::Relaxed), 1);

        let rep_req = serde_json::json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "loop"}],
            "seed": 888,
            "max_tokens": 32
        });
        let (rst, rbody) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(rep_req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(rst, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(rbody.contains("repetition loop"), "rbody={rbody}");
        assert_eq!(app.telemetry.repeat_loop_aborts.load(Ordering::Relaxed), 1);

        // 5) SSE disconnect cancels in-flight runner request.
        let cancel_req = serde_json::json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "slow"}],
            "stream": true,
            "seed": 999,
            "max_tokens": 16
        });
        let resp = app
            .router
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(cancel_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        drop(resp);
        for _ in 0..40 {
            if app
                .runner_bridge
                .as_ref()
                .unwrap()
                .snapshot()
                .requests_cancelled
                >= 1
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        }
        assert!(
            app.runner_bridge
                .as_ref()
                .unwrap()
                .snapshot()
                .requests_cancelled
                >= 1
        );

        // 6) Prometheus /metrics includes host KV offload & guard series.
        let (mst, mbody) = send_request(
            app.router.clone(),
            Request::get("/metrics").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(mst, StatusCode::OK);
        assert!(mbody.contains("banz_host_kv_offload_budget_bytes"));
        assert!(mbody.contains("banz_repeat_loop_aborts_total"));
        assert!(mbody.contains("banz_nan_guard_aborts_total"));

        app.shutdown_runner();
    }

    #[tokio::test]
    async fn boot_check_mismatch_keeps_ready_503_and_hbm_reserve_rejects_low_free_hbm() {
        let script = r#"
import json, sys
print(json.dumps({"event": "ready", "model": "mock-boot-mismatch"}), flush=True)
for raw in sys.stdin:
    msg = json.loads(raw)
    if msg.get("cmd") == "shutdown":
        sys.exit(0)
    if msg.get("cmd") == "generate":
        print(json.dumps({"id": msg["id"], "tok": 123, "text": "wrong", "prob": 1.0, "done": True}), flush=True)
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            boot_check_prompt_id: Some(1),
            boot_check_expected_tok: Some(999), // mismatch!
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build mismatch app");
        for _ in 0..80 {
            if app.telemetry.boot_check() == BootCheckState::Fail {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let (rst, rbody) = send_request(
            app.router.clone(),
            Request::get("/ready").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(rst, StatusCode::SERVICE_UNAVAILABLE);
        let rv: Value = serde_json::from_str(&rbody).unwrap();
        assert_eq!(rv["boot_check"], "fail");
        app.shutdown_runner();

        // HBM reserve test: default 2.0 GiB reserve rejects when free HBM reports 0.5 GiB.
        let ffi_cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            host_kv_cache_gib: 0.5,
            min_free_hbm_gib: 2.0,
            ..ServerConfig::default()
        };
        let ffi_app = build_http_app(&ffi_cfg, &reg).expect("build ffi app");
        ffi_app
            .telemetry
            .set_reported_free_hbm_bytes(BYTES_PER_GIB / 2);
        let req = serde_json::json!({
            "model": "glm53_flash",
            "messages": [{"role": "user", "content": "check hbm"}],
            "max_tokens": 4
        });
        let (st, body) = send_request(
            ffi_app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(body.contains("free HBM"), "body={body}");
        assert_eq!(
            ffi_app.telemetry.hbm_reserve_rejections.load(Ordering::Relaxed),
            1
        );

        // BackendMode::Runner without --runner-bin must fail closed.
        let missing_bin = ServerConfig {
            backend: BackendMode::Runner,
            runner_bin: None,
            enable_demo: true,
            apply_env_levers: false,
            ..ServerConfig::default()
        };
        assert!(build_http_app(&missing_bin, &reg).is_err());
    }

    #[tokio::test]
    async fn live_flag_with_runner_backend_skips_direct_ffi_card_open() {
        // Pure helper truth table covering all 4 (cfg_dry_run, use_runner_backend) combinations.
        let (dry_live_runner, warn_live_runner) = resolve_ffi_dry_run(false, true);
        assert!(dry_live_runner);
        assert!(
            warn_live_runner
                .expect("expected warning for --live + runner")
                .contains("EBUSY")
        );
        assert_eq!(resolve_ffi_dry_run(true, true), (true, None));
        assert_eq!(resolve_ffi_dry_run(false, false), (false, None));
        assert_eq!(resolve_ffi_dry_run(true, false), (true, None));

        // End-to-end: BackendMode::Runner AND BackendMode::Auto with runner_bin MUST stay dry-run
        // for the in-process FFI handle even when dry_run_cpu_only == false (--live), never opening /dev/accel*.
        let script = r#"
import json, sys
for raw in sys.stdin:
    msg = json.loads(raw)
    if msg.get("cmd") == "shutdown":
        sys.exit(0)
    if msg.get("cmd") == "generate":
        print(json.dumps({"id": msg["id"], "tok": 7, "text": "ok", "prob": 1.0, "done": True}), flush=True)
"#;
        let reg = ModelRegistry::with_builtin_presets();
        for mode in [BackendMode::Runner, BackendMode::Auto] {
            let cfg = ServerConfig {
                model_id: "qwen4_35b_a3b".into(),
                world_size: 1,
                dry_run_cpu_only: false, // simulates --live!
                enable_demo: true,
                apply_env_levers: false,
                backend: mode,
                runner_bin: Some("python3".into()),
                runner_args: vec!["-u".into(), "-c".into(), script.into()],
                ..ServerConfig::default()
            };
            let app = build_http_app(&cfg, &reg).expect("runner with --live must not open FFI card");
            assert_eq!(app.telemetry.backend_mode, "runner");
            assert!(
                app.telemetry.dry_run_cpu_only,
                "in-process FFI must remain dry-run for backend={mode:?}"
            );
            app.shutdown_runner();
        }
    }

    #[tokio::test]
    async fn force_thinking_reject_returns_http_400_for_openai_and_anthropic() {
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            force_thinking: true,
            force_thinking_action: ForceThinkingAction::Reject,
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build force-thinking reject app");

        // 1) OpenAI /v1/chat/completions: reasoning_effort="off", nested enable_thinking=false,
        //    bare top-level enable_thinking=false, and streaming stream=true must ALL return HTTP 400!
        let bad_openai_payloads = [
            json!({
                "model": "qwen4_35b_a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "off",
                "max_tokens": 8
            }),
            json!({
                "model": "qwen4_35b_a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": false},
                "max_tokens": 8
            }),
            json!({
                "model": "qwen4_35b_a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": false,
                "max_tokens": 8
            }),
            json!({
                "model": "qwen4_35b_a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": false,
                "stream": true,
                "max_tokens": 8
            }),
            json!({
                "model": "qwen4_35b_a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": "false",
                "max_tokens": 8
            }),
        ];
        for payload in &bad_openai_payloads {
            let (st, body) = send_request(
                app.router.clone(),
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "payload={payload}, body={body}");
            let v: Value = serde_json::from_str(&body).expect("valid JSON error body");
            assert_eq!(v["error"]["type"], "invalid_request_error");
            assert!(
                !v["error"]["message"].as_str().unwrap_or("").is_empty(),
                "empty error.message in {body}"
            );
        }

        // 2) OpenAI /v1/responses: reasoning.effort="off" returns HTTP 400.
        let bad_responses = json!({
            "model": "qwen4_35b_a3b",
            "input": "hello",
            "reasoning": {"effort": "off"},
            "max_output_tokens": 8
        });
        let (st, body) = send_request(
            app.router.clone(),
            Request::post("/v1/responses")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(bad_responses.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "responses body={body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");

        // 3) Anthropic /v1/messages: thinking: {"type": "disabled"} (and stream=true) returns HTTP 400!
        for stream in [false, true] {
            let bad_anth = json!({
                "model": "qwen4_35b_a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
                "stream": stream,
                "max_tokens": 8
            });
            let (st, body) = send_request(
                app.router.clone(),
                Request::post("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("anthropic-version", "2023-06-01")
                    .body(Body::from(bad_anth.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "anth stream={stream} body={body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["error"]["type"], "invalid_request_error");
            assert!(
                v["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("thinking is enforced"),
                "body={body}"
            );
        }

        // 4) Anthropic /v1/messages with thinking: {"type": "enabled"} succeeds with HTTP 200!
        let ok_anth = json!({
            "model": "qwen4_35b_a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "max_tokens": 8
        });
        let (st, body) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .header("anthropic-version", "2023-06-01")
                .body(Body::from(ok_anth.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "ok anth body={body}");

        // 5) Direct ReasoningPolicy: bare top-level enable_thinking=false disables thinking when
        //    force_thinking=false, and upgrades to default effort when force_action=UpgradeToDefault.
        let qwen_spec = ModelSpec::preset_qwen4_35b_a3b();
        let mut extra = std::collections::BTreeMap::new();
        extra.insert("enable_thinking".into(), Value::Bool(false));
        let top_off_req = ConversationRequest {
            id: "top_off".into(),
            model: "qwen4_35b_a3b".into(),
            priority: None,
            messages: vec![json!({"role": "user", "content": "hello"})],
            tools: vec![],
            max_output_tokens: Some(16),
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            seed: None,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: false,
            routed_dp_rank: None,
            stop: vec![],
            reasoning_effort: None,
            cache_salt: None,
            chat_template_kwargs: None,
            extra,
        };
        let permissive = ReasoningPolicy::for_spec(&qwen_spec);
        let rendered_off = render_chat_prompt_with_policy(&qwen_spec, &top_off_req, &permissive)
            .expect("bare enable_thinking=false honored on Qwen4 when unforced")
            .rendered_text();
        assert!(rendered_off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        let upgrade = ReasoningPolicy {
            default_effort: ReasoningEffortLevel::XHigh,
            force_thinking: true,
            force_action: ForceThinkingAction::UpgradeToDefault,
            preserve_thinking: true,
            clear_thinking: false,
        };
        assert_eq!(
            upgrade.resolve_for_request(&qwen_spec, &top_off_req).unwrap(),
            ReasoningEffortLevel::XHigh
        );
    }

    #[tokio::test]
    async fn prefix_cache_telemetry_and_adaptive_spec_exposed_in_status_and_metrics() {
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            strict_levers: true,
            apply_env_levers: false,
            lever_overrides: vec![
                "adaptive_spec_depth=on".into(),
                "prompt_lookup_spec=on".into(),
            ],
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build telemetry app");
        assert!(app.telemetry.prompt_lookup_enabled);

        // Long deterministic prompt (> 128 tokens) sent twice so request 2 hits prefix cache.
        let long_prefix: String = (0..180).map(|i| format!("tok{i} ")).collect();
        for suffix in ["question alpha", "question beta"] {
            let body = json!({
                "model": "qwen4_35b_a3b",
                "messages": [{"role": "user", "content": format!("{long_prefix}{suffix}")}],
                "max_tokens": 4
            });
            let (st, resp_body) = send_request(
                app.router.clone(),
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "resp={resp_body}");
        }

        let (st, status_body) = send_request(
            app.router.clone(),
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let sj: Value = serde_json::from_str(&status_body).unwrap();
        assert_eq!(sj["prefix_cache"]["lookups"], 2);
        assert_eq!(sj["prefix_cache"]["hits"], 1);
        assert_eq!(sj["prefix_cache"]["misses"], 1);
        assert!(sj["prefix_cache"]["matched_tokens"].as_u64().unwrap() >= 128);
        assert!((sj["prefix_cache"]["hit_rate"].as_f64().unwrap() - 0.5).abs() < 1e-9);
        assert!(sj["prefix_cache"]["token_hit_rate"].as_f64().unwrap() > 0.0);
        assert!(sj["prefix_cache"]["estimated_ttft_saved_ms"].as_f64().unwrap() > 0.0);

        // Verify canonical TP4 adaptive speculative block-size ladder (8 -> 4 -> 2 -> 0).
        assert_eq!(sj["adaptive_spec"]["enabled"], true);
        assert_eq!(sj["adaptive_spec"]["model_kind"], "qwen4");
        assert_eq!(sj["adaptive_spec"]["preferred_drafter"], "prompt_lookup");
        assert_eq!(sj["adaptive_spec"]["block_size_b1"], 8);
        assert_eq!(sj["adaptive_spec"]["block_size_b4"], 8);
        assert_eq!(sj["adaptive_spec"]["block_size_b8"], 4);
        assert_eq!(sj["adaptive_spec"]["block_size_b12"], 2);
        assert_eq!(sj["adaptive_spec"]["block_size_b16"], 0);

        let (mst, mbody) = send_request(
            app.router,
            Request::get("/metrics").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(mst, StatusCode::OK);
        assert!(mbody.contains("banz_prefix_cache_lookups_total"));
        assert!(mbody.contains("banz_prefix_cache_hits_total"));
        assert!(mbody.contains("banz_prefix_cache_matched_tokens_total"));
        assert!(mbody.contains("banz_prefix_cache_hit_rate"));
        assert!(mbody.contains("banz_prefix_cache_estimated_ttft_saved_ms"));
    }

    fn parse_sse_json_events(sse_body: &str) -> Vec<Value> {
        sse_body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str::<Value>(data).expect("valid SSE JSON payload"))
            .collect()
    }

    #[tokio::test]
    async fn ten_turn_mock_claude_code_and_opencode_integration_suite() {
        // Stateful Python3 mock runner speaking the exact --serve-stdio JSONL contract.
        // Tracks received `levers`, `cancel` IDs, and unseeded `seed` values so the test verifies
        // wire-exact server behavior across all 10 turns!
        let glm_script = r#"
import json, os, sys, threading, time

state_lock = threading.Lock()
seen_levers = []
seen_cancels = []
seen_seeds = []
cancel_set = set()
turn_counter = 0

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def reader():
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
        elif cmd == "cancel":
            cid = msg.get("id")
            with state_lock:
                seen_cancels.append(cid)
                cancel_set.add(cid)
        elif cmd == "generate":
            threading.Thread(target=handle_gen, args=(msg,), daemon=True).start()

def handle_gen(msg):
    global turn_counter
    rid = msg["id"]
    pids = msg.get("prompt_ids", [])
    if msg.get("max_tokens") == 1 and pids == [42]:
        with state_lock:
            seen_levers.append(msg.get("levers"))
        emit({"id": rid, "tok": 7, "text": "ok", "is_thinking": False, "done": True, "stats": {"output_tokens": 1}})
        return
    with state_lock:
        seen_levers.append(msg.get("levers"))
        seen_seeds.append(msg.get("seed"))
        seed = msg.get("seed")
    if seed == 101:
        # Turn 1 (Claude Code SSE): literal <think>/</think> with is_thinking=true + GLM-5.3 XML parallel tool calls split across chunks!
        for t in ["<think>", "check ", "repo", "</think>"]:
            emit({"id": rid, "tok": 10, "text": t, "is_thinking": True, "done": False})
        chunks = [
            "Running checks.",
            "<tool_call>Bash<arg_key>command</arg_key><arg_value>git ",
            "status</arg_value></tool_call>\n",
            "<tool_call>Write<arg_key>path</arg_key><arg_value>a.rs</arg_value>",
            "<arg_key>content</arg_key><arg_value>fn main() {}\n</tool_call></arg_value>",
            "<arg_key>line</arg_key><arg_value>12</arg_value></tool_call>\n",
        ]
        for i, c in enumerate(chunks):
            emit({"id": rid, "tok": 20 + i, "text": c, "is_thinking": False, "done": i == len(chunks) - 1,
                  "stats": {"output_tokens": 10, "cached_tokens": 999} if i == len(chunks) - 1 else None})
    elif seed == 102:
        # Turn 2 (Claude Code round-trip with signature + redacted_thinking + is_error + image tool_result)
        emit({"id": rid, "tok": 11, "text": "<thi", "is_thinking": True, "done": False})
        emit({"id": rid, "tok": 12, "text": "nk>recovering</think>", "is_thinking": True, "done": False})
        emit({"id": rid, "tok": 13, "text": "<tool_call>Read<arg_key>path</arg_key><arg_value>b.rs</arg_value></tool_call>",
              "is_thinking": False, "done": True,
              "stats": {"output_tokens": 3, "cached_tokens": 2, "prefix_prefill_skipped": True}})
    elif seed == 103:
        # Turn 3 (P2-12: stop_sequence inside ReasoningDelta does NOT halt; visible text DOES!)
        emit({"id": rid, "tok": 14, "text": "alpha HALT_REASON beta", "is_thinking": True, "done": False})
        emit({"id": rid, "tok": 15, "text": "visible HALT_REASON tail", "is_thinking": False, "done": True})
    elif seed == 104:
        # Turn 4 (OpenCode OpenAI SSE: GLM XML tool call -> finish_reason: tool_calls)
        emit({"id": rid, "tok": 16, "text": "<tool_call>Bash<arg_key>command</arg_key><arg_value>cargo test</arg_value></tool_call>",
              "is_thinking": False, "done": True, "stats": {"output_tokens": 1}})
    elif seed == 105:
        # Turn 5 (OpenCode JSON tool call fallback -> finish_reason: tool_calls)
        emit({"id": rid, "tok": 17, "text": "<tool_call>{\"name\":\"ping\",\"arguments\":{\"n\":7}}</tool_call>",
              "is_thinking": False, "done": True, "stats": {"output_tokens": 1}})
    elif seed == 106:
        # Turn 6 (Anthropic tool_choice: any sets vocab_bitmask)
        bm = msg.get("vocab_bitmask")
        assert bm is not None and bm["mode"] == "strict_tool_call", f"missing bitmask: {bm}"
        emit({"id": rid, "tok": 18, "text": "<tool_call>get_time</tool_call>", "is_thinking": False, "done": True,
              "stats": {"output_tokens": 1}})
    elif seed == 107:
        # Turn 7 (Explicit per-request lever override diff check)
        emit({"id": rid, "tok": 19, "text": json.dumps(msg.get("levers")), "is_thinking": False, "done": True,
              "stats": {"output_tokens": 1}})
    elif seed == 108:
        # Turn 8 (Slow prefill/decode stream cancelled by client SSE disconnect!)
        emit({"id": rid, "tok": 20, "text": "streaming...", "is_thinking": False, "done": False})
        for _ in range(100):
            with state_lock:
                if rid in cancel_set:
                    return
            time.sleep(0.01)
        emit({"id": rid, "tok": 21, "text": "late", "is_thinking": False, "done": True})
    elif seed == 109:
        # Turn 9 (Diagnostic turn verifying prior wire packets: levers omitted, cancel received, unseeded seeds non-zero!)
        with state_lock:
            snap = {
                "seen_levers": seen_levers[:-1],
                "cancel_count": len(seen_cancels),
                "seen_seeds": seen_seeds[:-1],
            }
        emit({"id": rid, "tok": 22, "text": json.dumps(snap), "is_thinking": False, "done": True,
              "stats": {"output_tokens": 1}})
    else:
        # Turn 10 (Unseeded temp > 0 call)
        emit({"id": rid, "tok": 23, "text": f"seed={seed}", "is_thinking": False, "done": True,
              "stats": {"output_tokens": 1}})

emit({"event": "ready", "model": "mock-glm53"})
reader()
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), glm_script.into()],
            boot_check_prompt_id: Some(42),
            boot_check_expected_tok: Some(7),
            runner_startup_timeout_secs: Some(30),
            runner_watchdog_timeout_secs: Some(15),
            runner_prefill_timeout_secs: Some(30),
            api_key: Some("f1-secret-token".into()),
            allow_request_levers: true,
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build GLM runner integration app");

        // Wait for /ready (unauthenticated probe must remain accessible even with --api-key!).
        let mut ready = false;
        for _ in 0..80 {
            let (st, _) = send_request(
                app.router.clone(),
                Request::get("/ready").body(Body::empty()).unwrap(),
            )
            .await;
            if st == StatusCode::OK {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ready, "GLM mock runner never became ready");

        // Verify --api-key rejects unauthenticated /v1/messages with Anthropic {"type":"error"}.
        let (unauth_st, unauth_body) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(unauth_st, StatusCode::UNAUTHORIZED);
        let uv: Value = serde_json::from_str(&unauth_body).unwrap();
        assert_eq!(uv["type"], "error");
        assert_eq!(uv["error"]["type"], "authentication_error");

        let tools = json!([
            {"name": "Bash", "description": "run cmd", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}},
            {"name": "Write", "description": "write file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "line": {"type": "integer"}}}},
            {"name": "Read", "description": "read file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
            {"name": "get_time", "description": "clock", "input_schema": {"type": "object", "properties": {}}}
        ]);

        // Turn 1: Anthropic SSE GLM-5.3 parallel XML tool calls + signature_delta + stripped <think>/</think> + honest cached_tokens=0!
        let (st1, sse1) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 64, "stream": true, "seed": 101,
                    "tools": tools,
                    "messages": [{"role": "user", "content": "check repo and write a.rs"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st1, StatusCode::OK, "sse1={sse1}");
        let evs1 = parse_sse_json_events(&sse1);
        let thinking1: String = evs1.iter().filter_map(|e| e["delta"]["thinking"].as_str()).collect();
        assert_eq!(thinking1, "check repo");
        assert!(!thinking1.contains("<think>") && !thinking1.contains("</think>"));
        let sig1 = evs1.iter()
            .find(|e| e["delta"]["type"] == "signature_delta")
            .and_then(|e| e["delta"]["signature"].as_str())
            .expect("missing signature_delta on turn 1")
            .to_owned();
        assert!(sig1.starts_with("banz_sig_v1_"));
        let starts1: Vec<&Value> = evs1.iter().filter(|e| e["type"] == "content_block_start" && e["content_block"]["type"] == "tool_use").collect();
        assert_eq!(starts1.len(), 2, "expected 2 parallel GLM XML tool_use blocks: {evs1:?}");
        let id1_a = starts1[0]["content_block"]["id"].as_str().unwrap().to_owned();
        let id1_b = starts1[1]["content_block"]["id"].as_str().unwrap().to_owned();
        assert_ne!(id1_a, id1_b);
        assert_eq!(starts1[0]["content_block"]["name"], "Bash");
        assert_eq!(starts1[1]["content_block"]["name"], "Write");
        let idx_write = starts1[1]["index"].as_u64().unwrap();
        let write_deltas: Vec<&str> = evs1.iter()
            .filter(|e| e["type"] == "content_block_delta" && e["index"].as_u64() == Some(idx_write) && e["delta"]["type"] == "input_json_delta")
            .filter_map(|e| e["delta"]["partial_json"].as_str())
            .collect();
        assert!(write_deltas.len() >= 3, "expected incremental input_json_delta chunks: {write_deltas:?}");
        let write_args: Value = serde_json::from_str(&write_deltas.concat()).expect("valid Write JSON");
        assert_eq!(write_args, json!({"path": "a.rs", "content": "fn main() {}\n</tool_call>", "line": 12}));
        let msg_delta1 = evs1.iter().find(|e| e["type"] == "message_delta").unwrap();
        assert_eq!(msg_delta1["delta"]["stop_reason"], "tool_use");
        // Runner emitted fake cached_tokens=999 without prefix_prefill_skipped=true -> server reports 0!
        assert_eq!(msg_delta1["usage"]["cache_read_input_tokens"], 0);
        assert_eq!(msg_delta1["usage"]["cache_creation_input_tokens"], 0);

        // Turn 2: Multi-turn round-trip with thinking+signature, redacted_thinking, tool_result.is_error + image + verified cached_tokens=2!
        let (st2, body2) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 64, "stream": false, "seed": 102,
                    "tools": tools,
                    "messages": [
                        {"role": "user", "content": "check repo"},
                        {"role": "assistant", "content": [
                            {"type": "thinking", "thinking": "check repo", "signature": sig1},
                            {"type": "redacted_thinking", "data": "opaque"},
                            {"type": "tool_use", "id": id1_a, "name": "Bash", "input": {"command": "git status"}},
                            {"type": "tool_use", "id": id1_b, "name": "Write", "input": write_args}
                        ]},
                        {"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": id1_a, "is_error": true, "content": [
                                {"type": "text", "text": "exit 128"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
                            ]},
                            {"type": "tool_result", "tool_use_id": id1_b, "content": "ok"}
                        ]}
                    ]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st2, StatusCode::OK, "body2={body2}");
        let v2: Value = serde_json::from_str(&body2).unwrap();
        assert_eq!(v2["stop_reason"], "tool_use");
        assert_eq!(v2["content"][0]["thinking"], "recovering");
        assert_eq!(v2["content"][1]["type"], "tool_use");
        assert_eq!(v2["content"][1]["name"], "Read");
        assert_ne!(v2["content"][1]["id"].as_str().unwrap(), id1_a, "tool IDs must stay unique across turns!");
        assert_eq!(v2["usage"]["cache_read_input_tokens"], 2);

        // Turn 3 (P2-12): stop_sequence mentioned in ReasoningDelta stays intact; halts only in visible text!
        let (st3, body3) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "wrong-stale-key")
                .header(header::AUTHORIZATION, "Bearer f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 64, "seed": 103,
                    "stop_sequences": ["HALT_REASON"],
                    "messages": [{"role": "user", "content": "think"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st3, StatusCode::OK, "body3={body3}");
        let v3: Value = serde_json::from_str(&body3).unwrap();
        assert_eq!(v3["stop_reason"], "stop_sequence");
        assert_eq!(v3["stop_sequence"], "HALT_REASON");
        assert_eq!(v3["content"][0]["thinking"], "alpha HALT_REASON beta");
        assert_eq!(v3["content"][1]["text"], "visible ");

        // Turn 4: OpenCode OpenAI SSE with GLM XML tool call -> finish_reason="tool_calls".
        let (st4, sse4) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "Bearer f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 64, "stream": true, "seed": 104,
                    "messages": [{"role": "user", "content": "run tests"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st4, StatusCode::OK, "sse4={sse4}");
        assert!(sse4.contains(r#""finish_reason":"tool_calls""#), "sse4={sse4}");
        assert!(sse4.contains(r#""name":"Bash""#), "sse4={sse4}");
        assert!(sse4.contains("cargo test"), "sse4={sse4}");

        // Turn 5: OpenCode OpenAI non-streaming JSON tool call fallback -> finish_reason="tool_calls".
        let (st5, body5) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "Bearer f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 64, "seed": 105,
                    "messages": [{"role": "user", "content": "ping"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st5, StatusCode::OK, "body5={body5}");
        let v5: Value = serde_json::from_str(&body5).unwrap();
        assert_eq!(v5["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(v5["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "ping");
        assert_eq!(v5["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], r#"{"n":7}"#);

        // Turn 6: Anthropic tool_choice: {"type": "any"} engages vocab_bitmask + zero-arg GLM XML call!
        let (st6, body6) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 32, "seed": 106,
                    "tools": tools,
                    "tool_choice": {"type": "any"},
                    "messages": [{"role": "user", "content": "what time is it?"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st6, StatusCode::OK, "body6={body6}");
        let v6: Value = serde_json::from_str(&body6).unwrap();
        assert_eq!(v6["stop_reason"], "tool_use");
        assert_eq!(v6["content"][0]["name"], "get_time");
        assert_eq!(v6["content"][0]["input"], json!({}));

        // Turn 7: Explicit per-request lever override sends ONLY changed delta keys (and rejects hw_fault_gated!).
        let flipped_icache = !app.levers.warm_tpc_icache;
        let same_crc = app.levers.skip_load_crc;
        let (st7, body7) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "Bearer f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 32, "seed": 107,
                    "levers": {"warm_tpc_icache": flipped_icache, "skip_load_crc": same_crc},
                    "messages": [{"role": "user", "content": "override one lever"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st7, StatusCode::OK, "body7={body7}");
        let v7: Value = serde_json::from_str(&body7).unwrap();
        let sent_diff: Value = serde_json::from_str(v7["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        assert_eq!(sent_diff, json!({"warm_tpc_icache": flipped_icache}));

        // Verify hw_fault_gated lever override is rejected fail-closed.
        let (st7_bad, body7_bad) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "Bearer f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 8,
                    "levers": {"dynamic_edma_wd_ctxt": true},
                    "messages": [{"role": "user", "content": "bad lever"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st7_bad, StatusCode::INTERNAL_SERVER_ERROR, "body7_bad={body7_bad}");
        assert!(body7_bad.contains("dynamic_edma_wd_ctxt"), "body7_bad={body7_bad}");

        // Turn 8: Client SSE disconnect forwards literal {"cmd":"cancel","id":N} to runner stdin!
        let resp8 = app.router.clone().oneshot(
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 32, "stream": true, "seed": 108,
                    "messages": [{"role": "user", "content": "hang"}]
                }).to_string()))
                .unwrap(),
        ).await.unwrap();
        assert_eq!(resp8.status(), StatusCode::OK);
        tokio::time::sleep(Duration::from_millis(50)).await;
        drop(resp8);
        for _ in 0..50 {
            if app.runner_bridge.as_ref().unwrap().snapshot().requests_cancelled >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(app.runner_bridge.as_ref().unwrap().snapshot().requests_cancelled >= 1);
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Turn 10a/10b (before diagnostic Turn 9): two unseeded temp > 0 calls receive distinct non-zero seeds!
        for _ in 0..2 {
            let (st_u, body_u) = send_request(
                app.router.clone(),
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::AUTHORIZATION, "Bearer f1-secret-token")
                    .body(Body::from(json!({
                        "model": "glm53_flash", "max_tokens": 8, "temperature": 0.7,
                        "messages": [{"role": "user", "content": "retry"}]
                    }).to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(st_u, StatusCode::OK, "body_u={body_u}");
        }

        // Turn 9: Verify runner saw `levers: null` (omitted) on every non-override request + received cancel cmd + distinct unseeded seeds!
        let (st9, body9) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "Bearer f1-secret-token")
                .body(Body::from(json!({
                    "model": "glm53_flash", "max_tokens": 32, "seed": 109,
                    "messages": [{"role": "user", "content": "inspect"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st9, StatusCode::OK, "body9={body9}");
        let v9: Value = serde_json::from_str(&body9).unwrap();
        let snap: Value = serde_json::from_str(v9["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        let levers_arr = snap["seen_levers"].as_array().unwrap();
        let non_null_levers: Vec<&Value> = levers_arr.iter().filter(|v| !v.is_null()).collect();
        assert_eq!(non_null_levers.len(), 1, "only explicit override turn 7 may send levers: {levers_arr:?}");
        assert!(snap["cancel_count"].as_u64().unwrap() >= 1, "runner never received cancel cmd: {snap}");
        let seeds = snap["seen_seeds"].as_array().unwrap();
        let s_a = seeds[seeds.len() - 2].as_u64().unwrap();
        let s_b = seeds[seeds.len() - 1].as_u64().unwrap();
        assert!(s_a > 0 && s_b > 0 && s_a != s_b, "unseeded temp>0 seeds collided: {s_a}, {s_b}");
        app.shutdown_runner();

        // Turn 10 (Qwen4 XML tool call + empty `"text":""` real HF token decode check!):
        let qwen_script = r#"
import json, sys
print(json.dumps({"event": "ready", "model": "mock-qwen4"}), flush=True)
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    if msg.get("cmd") == "shutdown":
        sys.exit(0)
    if msg.get("cmd") == "ping":
        print(json.dumps({"event": "pong", "seq": msg.get("seq", 0)}), flush=True)
        continue
    if msg.get("cmd") == "generate":
        rid = msg["id"]
        if msg.get("max_tokens") == 1 and msg.get("prompt_ids") == [1]:
            print(json.dumps({"id": rid, "tok": 2, "text": "", "done": True}), flush=True)
            continue
        # Emit token IDs with empty `"text":""` (exact banz_glm53_runner JSONL format!) OR raw Qwen4 XML!
        for tid in [4, 5]:
            print(json.dumps({"id": rid, "tok": tid, "text": "", "is_thinking": False, "done": False}), flush=True)
        print(json.dumps({"id": rid, "tok": 6, "text": "<tool_call>\n<function=Edit>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=code>\n  let x = 1;\n</parameter>\n</function>\n</tool_call>", "is_thinking": False, "done": True}), flush=True)
"#;
        let mini_tok_json = json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0, "<|im_start|>": 1, "ok": 2, "<|im_end|>": 3,
                    "Hello": 4, "world": 5, "x": 6,
                    "<think>": 7, "</think>": 8, "<tool_call>": 9, "</tool_call>": 10
                },
                "unk_token": "<unk>"
            },
            "added_tokens": [
                {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 7, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 8, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 9, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 10, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ]
        })
        .to_string();
        let qwen_tok = Arc::new(
            PromptTokenizer::from_json_bytes(mini_tok_json.as_bytes(), "test-mini-qwen")
                .expect("load mini WordLevel HF tokenizer"),
        );
        let qcfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: false,
            apply_env_levers: false,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), qwen_script.into()],
            ..ServerConfig::default()
        };
        let qapp = build_http_app_with_tokenizer(&qcfg, ModelSpec::preset_qwen4_35b_a3b(), qwen_tok)
            .expect("build Qwen4 runner app");
        let (st10, body10) = send_request(
            qapp.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({
                    "model": "qwen4_35b_a3b", "max_tokens": 32,
                    "tools": [{"name": "Edit", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "code": {"type": "string"}}}}],
                    "messages": [{"role": "user", "content": "edit lib.rs"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st10, StatusCode::OK, "body10={body10}");
        let v10: Value = serde_json::from_str(&body10).unwrap();
        assert_eq!(v10["stop_reason"], "tool_use");
        // Verify `"text":""` fell through to the HF stream decoder and produced "Hello world"!
        assert_eq!(v10["content"][0]["type"], "text");
        assert!(
            v10["content"][0]["text"].as_str().unwrap().contains("Hello"),
            "empty text field must trigger HF token decoding: {v10}"
        );
        assert_eq!(v10["content"][1]["type"], "tool_use");
        assert_eq!(v10["content"][1]["name"], "Edit");
        assert_eq!(v10["content"][1]["input"], json!({"path": "src/lib.rs", "code": "  let x = 1;"}));
        qapp.shutdown_runner();
    }

    #[tokio::test]
    async fn anthropic_force_thinking_reject_includes_top_level_error_type() {
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            force_thinking: true,
            force_thinking_action: ForceThinkingAction::Reject,
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build app");
        let (st, body) = send_request(
            app.router,
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({
                    "model": "qwen4_35b_a3b",
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "hi"}]
                }).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    #[test]
    fn accumulating_decoder_sliding_window_stays_bounded_and_exact() {
        let mini_tok_json = json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "a": 1, "b": 2},
                "unk_token": "<unk>"
            },
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false}
        })
        .to_string();
        let tok = Arc::new(Tokenizer::from_bytes(mini_tok_json.as_bytes()).expect("tokenizer"));
        let mut dec = RequestStreamDecoder::Accumulating {
            tokenizer: tok,
            ids: Vec::new(),
            emitted: String::new(),
        };
        let mut collected = String::new();
        for i in 0..120u32 {
            let tid = if i % 2 == 0 { 1 } else { 2 };
            collected.push_str(&dec.push(&[tid], i).expect("decode step"));
        }
        collected.push_str(&dec.finish().expect("finish decode"));
        assert!(collected.contains("a b a b"), "collected={collected}");
        assert_eq!(collected.split_whitespace().count(), 120);
    }

    #[tokio::test]
    async fn stalled_http_sse_client_times_out_while_sibling_finishes_and_runner_survives() {
        // Adversarial end-to-end HTTP test: one SSE client opens a stream and
        // NEVER pulls its body (and does not drop the Response!). The server's bounded
        // client_send_timeout + non-blocking try_send must cancel ONLY the stalled client
        // while a sibling request completes 200 OK with zero watchdog kills or restarts.
        let script = r#"
import json, os, sys, threading, time
out_mu = threading.Lock()
cancels = set()
def emit(obj):
    with out_mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def stream_many(rid):
    for i in range(400):
        if rid in cancels:
            return
        emit({"id": rid, "tok": 10 + (i % 7), "text": f"t{i} ", "is_thinking": False, "done": False})
        time.sleep(0.002)
    emit({"id": rid, "done": True})

emit({"event": "ready", "model": "mock-http-stall"})
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
    elif cmd == "cancel":
        cancels.add(msg.get("id"))
    elif cmd == "shutdown":
        sys.exit(0)
    elif cmd == "generate":
        rid = msg["id"]
        if msg.get("max_tokens") == 1:
            emit({"id": rid, "tok": 2, "text": "ok", "done": True})
        elif msg.get("seed") == 501:
            threading.Thread(target=stream_many, args=(rid,), daemon=True).start()
        else:
            emit({"id": rid, "tok": 3, "text": "healthy-sibling", "done": True, "stats": {"output_tokens": 1}})
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            client_send_timeout: Duration::from_millis(120),
            runner_watchdog_timeout_secs: Some(5),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build stall test app");
        for _ in 0..80 {
            let (st, _) = send_request(
                app.router.clone(),
                Request::get("/ready").body(Body::empty()).unwrap(),
            )
            .await;
            if st == StatusCode::OK {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        // Open stalled SSE response and intentionally hold it without pulling body bytes!
        let _stalled_resp = app
            .router
            .clone()
            .oneshot(
                Request::post("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "glm53_flash",
                            "max_tokens": 512,
                            "stream": true,
                            "seed": 501,
                            "messages": [{"role": "user", "content": "flood"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(_stalled_resp.status(), StatusCode::OK);

        // Give stalled stream time to fill the 64-slot SSE channel, then verify sibling succeeds!
        tokio::time::sleep(Duration::from_millis(200)).await;
        let (sib_st, sib_body) = tokio::time::timeout(
            Duration::from_secs(2),
            send_request(
                app.router.clone(),
                Request::post("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "glm53_flash",
                            "max_tokens": 16,
                            "seed": 502,
                            "messages": [{"role": "user", "content": "quick"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            ),
        )
        .await
        .expect("sibling request must complete without waiting on stalled SSE client");
        assert_eq!(sib_st, StatusCode::OK, "sib_body={sib_body}");
        assert!(sib_body.contains("healthy-sibling"), "sib_body={sib_body}");

        // Wait briefly for stalled client cancellation to be recorded while _stalled_resp is STILL held!
        let rb = app.runner_bridge.as_ref().unwrap();
        for _ in 0..40 {
            if rb.snapshot().requests_cancelled >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let snap = rb.snapshot();
        assert!(
            snap.requests_cancelled >= 1,
            "stalled SSE client must be auto-cancelled: {snap:?}"
        );
        assert_eq!(snap.watchdog_kills, 0, "runner must NOT be killed: {snap:?}");
        assert_eq!(snap.restarts, 0, "runner must NOT restart: {snap:?}");
        drop(_stalled_resp);
        app.shutdown_runner();
    }

    #[tokio::test]
    async fn truncated_tool_call_at_max_tokens_reports_length_and_enforces_p1_4_p2_guards() {
        // Adversarial test.
        let reg = ModelRegistry::with_builtin_presets();

        // P2-8: empty api_key rejected fail-closed at app construction.
        let empty_key_cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            enable_demo: true,
            apply_env_levers: false,
            api_key: Some("   ".into()),
            ..ServerConfig::default()
        };
        assert!(build_http_app(&empty_key_cfg, &reg).is_err());

        let script = r#"
import json, sys
print(json.dumps({"event": "ready", "model": "mock-trunc"}), flush=True)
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
        if msg.get("max_tokens") == 1:
            print(json.dumps({"id": rid, "tok": 2, "text": "ok", "done": True}), flush=True)
            continue
        seed = msg.get("seed")
        if seed == 201:
            # Truncated mid-argument GLM-5.3 XML tool call cut off by max_tokens (finish_reason=length)!
            print(json.dumps({"id": rid, "tok": 10, "text": "<tool_call>Write<arg_key>path</arg_key><arg_value>src/a.rs</arg_value><arg_key>content</arg_key><arg_value>half written code", "is_thinking": False, "done": True, "finish_reason": "length", "stats": {"output_tokens": 8}}), flush=True)
        elif seed == 202:
            # Unexpected early EOS while a tool call is still open (no </tool_call>)!
            print(json.dumps({"id": rid, "tok": 11, "text": "<tool_call>Write<arg_key>content</arg_key><arg_value>cut short", "is_thinking": False, "done": True, "finish_reason": "stop", "stats": {"output_tokens": 2}}), flush=True)
        elif seed == 203:
            # Full valid tool call when caller specifies tool_choice="none" (P2-3 must suppress tool_use!).
            print(json.dumps({"id": rid, "tok": 12, "text": "<tool_call>Bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>", "is_thinking": False, "done": True, "stats": {"output_tokens": 1}}), flush=True)
        elif seed == 204:
            # EOS token emitted inside is_thinking=true (P2-12 must halt cleanly without leaking EOS!).
            print(json.dumps({"id": rid, "tok": 13, "text": "brief thought", "is_thinking": True, "done": False}), flush=True)
            print(json.dumps({"id": rid, "tok": 154820, "text": "<|endoftext|>", "is_thinking": True, "done": True}), flush=True)
        else:
            print(json.dumps({"id": rid, "tok": 14, "text": json.dumps(msg.get("levers")), "is_thinking": False, "done": True, "stats": {"output_tokens": 1}}), flush=True)
"#;
        // Default config has allow_request_levers = false!
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            eos_token_ids: vec![154_820],
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build trunc app");
        for _ in 0..80 {
            let (st, _) = send_request(
                app.router.clone(),
                Request::get("/ready").body(Body::empty()).unwrap(),
            )
            .await;
            if st == StatusCode::OK {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        let tools = json!([
            {"name": "Write", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
            {"name": "Bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}
        ]);

        // 1) P1-4: per-request "levers" rejected with HTTP 403 by default (both Anthropic & OpenAI)!
        let (fst_a, fbody_a) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "glm53_flash", "max_tokens": 8,
                        "levers": {"warm_tpc_icache": false},
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(fst_a, StatusCode::FORBIDDEN, "fbody_a={fbody_a}");
        let fa: Value = serde_json::from_str(&fbody_a).unwrap();
        assert_eq!(fa["type"], "error");
        assert_eq!(fa["error"]["type"], "permission_error");

        let (fst_o, _) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "glm53_flash", "max_tokens": 8,
                        "levers": {"warm_tpc_icache": false},
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(fst_o, StatusCode::FORBIDDEN);

        // 2) P1-3: Anthropic non-streaming truncated tool call -> stop_reason="max_tokens", ZERO malformed tool_use!
        for seed in [201, 202] {
            let (st, body) = send_request(
                app.router.clone(),
                Request::post("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "glm53_flash", "max_tokens": 8, "seed": seed, "tools": tools,
                            "messages": [{"role": "user", "content": "write"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "seed={seed} body={body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["stop_reason"], "max_tokens", "seed={seed} body={body}");
            assert!(
                v["content"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|b| b["type"] != "tool_use"),
                "truncated tool_use must NOT be emitted in non-streaming response: {v}"
            );
        }

        // 3) P1-3: Anthropic streaming truncated tool call -> message_delta.stop_reason="max_tokens"!
        let (sts, sse) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "glm53_flash", "max_tokens": 8, "stream": true, "seed": 201, "tools": tools,
                        "messages": [{"role": "user", "content": "write"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(sts, StatusCode::OK, "sse={sse}");
        let evs = parse_sse_json_events(&sse);
        let md = evs.iter().find(|e| e["type"] == "message_delta").unwrap();
        assert_eq!(md["delta"]["stop_reason"], "max_tokens");

        // 4) P1-3: OpenAI non-streaming & streaming truncated tool call -> finish_reason="length", no broken tool_calls!
        let (sto, bodyo) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "glm53_flash", "max_tokens": 8, "seed": 201,
                        "tools": [{"type": "function", "function": {"name": "Write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}],
                        "messages": [{"role": "user", "content": "write"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(sto, StatusCode::OK, "bodyo={bodyo}");
        let vo: Value = serde_json::from_str(&bodyo).unwrap();
        assert_eq!(vo["choices"][0]["finish_reason"], "length");
        assert!(vo["choices"][0]["message"].get("tool_calls").is_none());

        let (stos, sseo) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "glm53_flash", "max_tokens": 8, "stream": true, "seed": 201,
                        "tools": [{"type": "function", "function": {"name": "Write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}],
                        "messages": [{"role": "user", "content": "write"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(stos, StatusCode::OK);
        assert!(sseo.contains(r#""finish_reason":"length""#), "sseo={sseo}");
        assert!(!sseo.contains(r#""finish_reason":"tool_calls""#), "sseo={sseo}");

        // 5) P2-3: tool_choice: {"type": "none"} suppresses emitting tool_use!
        let (stn, bodyn) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "glm53_flash", "max_tokens": 32, "seed": 203,
                        "tools": tools,
                        "tool_choice": {"type": "none"},
                        "messages": [{"role": "user", "content": "do not call tools"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(stn, StatusCode::OK);
        let vn: Value = serde_json::from_str(&bodyn).unwrap();
        assert_eq!(vn["stop_reason"], "end_turn");
        assert!(vn["content"].as_array().unwrap().iter().all(|b| b["type"] != "tool_use"));

        // 6) P2-12: EOS token inside is_thinking=true halts cleanly without leaking EOS text or inflating output_tokens!
        let (ste, bodye) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "glm53_flash", "max_tokens": 32, "seed": 204,
                        "messages": [{"role": "user", "content": "think eos"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(ste, StatusCode::OK);
        let ve: Value = serde_json::from_str(&bodye).unwrap();
        assert_eq!(ve["stop_reason"], "end_turn");
        assert_eq!(ve["content"][0]["thinking"], "brief thought");
        assert_eq!(ve["usage"]["output_tokens"], 1);
        app.shutdown_runner();

        // 7) N-P2-A: allow_request_levers without api_key fails closed; with api_key set, diffs
        //    strictly against immutable base_levers (repeating the same override re-emits it for
        //    per-request scoped runners, and passing the boot default omits "levers" entirely).
        let unauth_opt_cfg = ServerConfig {
            allow_request_levers: true,
            api_key: None,
            ..cfg.clone()
        };
        assert!(
            build_http_app(&unauth_opt_cfg, &reg).is_err(),
            "allow_request_levers without api_key must fail closed"
        );
        let opt_cfg = ServerConfig {
            allow_request_levers: true,
            api_key: Some("lever-test-secret".into()),
            ..cfg
        };
        let app2 = build_http_app(&opt_cfg, &reg).expect("build opt-in levers app");
        let base_icache = app2.levers.warm_tpc_icache;
        let (st_f1, r_flip1) = send_request(
            app2.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "lever-test-secret")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": 205, "levers": {"warm_tpc_icache": !base_icache}, "messages": [{"role": "user", "content": "flip1"}]}).to_string()))
                .unwrap(),
        ).await;
        assert_eq!(st_f1, StatusCode::OK);
        let vf1: Value = serde_json::from_str(&r_flip1).unwrap();
        assert_eq!(serde_json::from_str::<Value>(vf1["choices"][0]["message"]["content"].as_str().unwrap()).unwrap(), json!({"warm_tpc_icache": !base_icache}));
        // Repeating the exact same override MUST still emit it against immutable base_levers!
        let (st_f2, r_flip2) = send_request(
            app2.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "lever-test-secret")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": 205, "levers": {"warm_tpc_icache": !base_icache}, "messages": [{"role": "user", "content": "flip2"}]}).to_string()))
                .unwrap(),
        ).await;
        assert_eq!(st_f2, StatusCode::OK);
        let vf2: Value = serde_json::from_str(&r_flip2).unwrap();
        assert_eq!(serde_json::from_str::<Value>(vf2["choices"][0]["message"]["content"].as_str().unwrap()).unwrap(), json!({"warm_tpc_icache": !base_icache}));
        // Passing the boot default omits "levers" completely (null).
        let (st_def, r_def) = send_request(
            app2.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "lever-test-secret")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": 205, "levers": {"warm_tpc_icache": base_icache}, "messages": [{"role": "user", "content": "default"}]}).to_string()))
                .unwrap(),
        ).await;
        assert_eq!(st_def, StatusCode::OK);
        let vd: Value = serde_json::from_str(&r_def).unwrap();
        assert_eq!(serde_json::from_str::<Value>(vd["choices"][0]["message"]["content"].as_str().unwrap()).unwrap(), Value::Null);
        app2.shutdown_runner();
    }

    #[tokio::test]
    async fn http_v2_continuous_batching_radix_prefix_lru_evict_prefill_budget_and_honest_cache() {
        let script = r#"
import json, os, sys, threading, time
mu = threading.Lock()
active = 0
peak = 0
next_ck = 100
evicted = []
idle_offloads = []
def emit(obj):
    with mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def run_req(msg):
    global active, peak, next_ck
    rid = msg["req_id"]
    with mu:
        active += 1
        if active > peak:
            peak = active
    try:
        seed = msg.get("seed", 0)
        ck_in = msg.get("checkpoint_id")
        pb_in = msg.get("prefill_budget_tokens")
        if seed == 10:
            # Stay actively decoding briefly so a sibling sees active_decode_slots >= 1.
            emit({"event": "token", "req_id": rid, "tok": 5, "text": "slow-"})
            time.sleep(0.18)
            emit({"event": "done", "req_id": rid, "text": "done", "finish_reason": "stop"})
            return
        if seed == 20:
            emit({"event": "token", "req_id": rid, "tok": 6, "text": f"pb={pb_in}"})
            emit({"event": "done", "req_id": rid, "finish_reason": "stop"})
            return
        if seed in (30, 31, 32, 33):
            time.sleep(0.05)
            with mu:
                p = peak
            emit({"event": "token", "req_id": rid, "tok": 7, "text": f"s={seed}:p={p}"})
            emit({"event": "done", "req_id": rid, "finish_reason": "stop"})
            return
        with mu:
            my_ck = next_ck
            next_ck += 1
            ev_snap = list(evicted)
        # seed == 2 tests UNCONFIRMED echo (prefix_prefill_skipped=false -> usage.cached_tokens MUST be 0!).
        # seed == 3 tests CONFIRMED skip (prefix_prefill_skipped=true -> usage.cached_tokens == 4!).
        confirm = (seed == 3 and ck_in is not None)
        reported_cached = 4 if ck_in is not None else 0
        payload = json.dumps({"ck_in": ck_in, "ck_out": my_ck, "pb": pb_in, "evicted": ev_snap})
        emit({"event": "token", "req_id": rid, "tok": 8, "text": payload})
        # Save checkpoint at len(prompt_ids)-3 (simulating aligned prefix boundary before trailing
        # `<|assistant|>\n<think>\n` generation prompt so multi-turn follow-ups hit exact recurrent grain!).
        # seed == 40 returns an OVERSIZED checkpoint_tokens > plen to test P2-6 + P1-3 auto-eviction!
        plen = len(msg.get("prompt_ids", []))
        ck_toks = (plen + 10) if seed == 40 else max(1, plen - 3)
        emit({
            "event": "done",
            "req_id": rid,
            "finish_reason": "stop",
            "checkpoint_id": my_ck,
            "checkpoint_tokens": ck_toks,
            "checkpoint_bytes": 4096,
            "slot_id": my_ck % 4,
            "cached_tokens": reported_cached,
            "prefix_prefill_skipped": confirm,
            "stats": {"spec_compatible": True, "dsa_kpool_saved": True},
        })
    finally:
        with mu:
            active -= 1

emit({"event": "ready", "protocol_version": 2, "max_slots": 4, "continuous_batching": True, "chunked_prefill": True, "prefix_checkpoints": True})
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "enqueue":
        threading.Thread(target=run_req, args=(msg,), daemon=True).start()
    elif cmd == "cancel":
        emit({"event": "cancelled", "req_id": msg.get("req_id") or msg.get("id")})
    elif cmd == "evict_slot":
        with mu:
            evicted.append(msg["checkpoint_id"])
        emit({"event": "slot_evicted", "checkpoint_id": msg["checkpoint_id"]})
    elif cmd == "evict_idle_slot":
        with mu:
            idle_offloads.append(msg["checkpoint_id"])
        emit({"event": "slot_offloaded", "checkpoint_id": msg["checkpoint_id"]})
    elif cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
    elif cmd == "shutdown":
        break
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            enable_demo: true,
            enable_prefix_prefill_skip: true,
            radix_prefix_max_entries: 2,
            prefill_budget_tokens: Some(4),
            idle_slot_offload_secs: 0,
            runner_watchdog_timeout_secs: Some(10),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build v2 http app");
        let rb = app.runner_bridge.as_ref().unwrap();
        for _ in 0..100 {
            if rb.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // 1) /v1/engine/status exposes negotiated v2 caps + radix stats + prefill budget.
        let (st_s, body_s) = send_request(
            app.router.clone(),
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st_s, StatusCode::OK);
        let vs: Value = serde_json::from_str(&body_s).unwrap();
        assert_eq!(vs["runner_bridge"]["protocol_version"], 2);
        assert_eq!(vs["runner_bridge"]["continuous_batching"], true);
        assert_eq!(vs["runner_bridge"]["runner_max_slots"], 4);
        assert_eq!(vs["prefill_budget_tokens"], 4);

        // 2) Turn 1 stores checkpoint 100 (no active decode -> pb is None).
        let (_, b1) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": 1, "messages": [{"role": "user", "content": "shared system instructions alpha beta gamma delta"}]}).to_string()))
                .unwrap(),
        )
        .await;
        let v1: Value = serde_json::from_str(&b1).unwrap();
        let p1: Value = serde_json::from_str(v1["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        let ck1 = p1["ck_out"].as_u64().expect("ck1 u64");
        assert!(ck1 >= 100, "unexpected ck1={ck1}");
        assert_eq!(p1["ck_in"], Value::Null);
        assert_eq!(p1["pb"], Value::Null);

        // 3) Turn 2 extends Turn 1 prompt -> radix hits ck1! Unconfirmed skip keeps usage.cached_tokens == 0!
        let (_, b2) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": 2, "messages": [{"role": "user", "content": "shared system instructions alpha beta gamma delta"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "follow up two"}]}).to_string()))
                .unwrap(),
        )
        .await;
        let v2: Value = serde_json::from_str(&b2).unwrap();
        let p2: Value = serde_json::from_str(v2["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        let ck2 = p2["ck_out"].as_u64().expect("ck2 u64");
        assert_eq!(p2["ck_in"], ck1, "multi-turn follow-up must hit radix checkpoint ck1");
        assert_eq!(v2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0), 0, "unconfirmed skip must stay 0");

        // 4) Turn 3 extends Turn 2 -> radix hits ck2! Confirmed skip reports cached_tokens == 4 AND evicts LRU ck1!
        let (_, b3) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": 3, "messages": [{"role": "user", "content": "shared system instructions alpha beta gamma delta"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "follow up two"}, {"role": "assistant", "content": "yes"}, {"role": "user", "content": "third turn"}]}).to_string()))
                .unwrap(),
        )
        .await;
        let v3: Value = serde_json::from_str(&b3).unwrap();
        let p3: Value = serde_json::from_str(v3["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        assert_eq!(p3["ck_in"], ck2, "turn 3 must hit longer radix checkpoint ck2");
        assert_eq!(v3["usage"]["prompt_tokens_details"]["cached_tokens"], 4, "confirmed skip must be reported honestly");
        assert!(rb.snapshot().slot_evictions_sent >= 1, "expected LRU evict_slot sent to v2 runner");

        // 5) Prefill preemption budget (`P6-23`): while seed=10 is actively decoding, seed=20 gets pb=4!
        let router_a = app.router.clone();
        let slow_task = tokio::spawn(async move {
            send_request(
                router_a,
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": 10, "messages": [{"role": "user", "content": "decode slow"}]}).to_string()))
                    .unwrap(),
            )
            .await
        });
        for _ in 0..80 {
            if rb.active_decode_slots() >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(rb.active_decode_slots() >= 1, "expected active decode slot for preemption test");
        let (_, b_pb) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": 20, "messages": [{"role": "user", "content": "brand new long prompt one two three four five six seven eight nine ten"}]}).to_string()))
                .unwrap(),
        )
        .await;
        let v_pb: Value = serde_json::from_str(&b_pb).unwrap();
        assert_eq!(v_pb["choices"][0]["message"]["content"], "pb=4");
        let _ = slow_task.await.unwrap();

        // 6) 4 concurrent HTTP requests overlap inside v2 continuous batching!
        let mut conc = Vec::new();
        for s in 30..=33u64 {
            let r = app.router.clone();
            conc.push(tokio::spawn(async move {
                let (st, body) = send_request(
                    r,
                    Request::post("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": s, "messages": [{"role": "user", "content": format!("concurrent user {s}")}]}).to_string()))
                        .unwrap(),
                )
                .await;
                assert_eq!(st, StatusCode::OK);
                let v: Value = serde_json::from_str(&body).unwrap();
                v["choices"][0]["message"]["content"].as_str().unwrap().to_owned()
            }));
        }
        let mut max_p = 0usize;
        for h in conc {
            let txt = h.await.unwrap();
            let p: usize = txt.split("p=").nth(1).unwrap().parse().unwrap();
            max_p = max_p.max(p);
        }
        assert!(max_p >= 2, "expected concurrent v2 HTTP overlap >=2, got {max_p}");

        // 7) P2-6 + P1-3: Oversized checkpoint_tokens (> prompt len) is NOT inserted AND its
        //    RunnerCheckpointGuard Drop automatically emits evict_slot(my_ck)!
        let ev_before = rb.snapshot().slot_evictions_sent;
        let (st40, b40) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 8, "seed": 40, "messages": [{"role": "user", "content": "oversized checkpoint test"}]}).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st40, StatusCode::OK);
        let _ = b40;
        assert!(
            rb.snapshot().slot_evictions_sent > ev_before,
            "oversized checkpoint_tokens must be evicted via RunnerCheckpointGuard"
        );
        app.shutdown_runner();

        // 8) P2-12 + NIT 8 + P2-11: `--force-thinking reject` cannot be bypassed with an alternate
        //    `"model"` string; uppercase `Authorization: BEARER` works; AutoProfileLookup drives live
        //    telemetry fields (`last_auto_profile_k`, `last_auto_profile_chunk`)!
        let scratch_dir = std::env::var_os("BANZ_TEST_SCRATCH_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let _ = std::fs::create_dir_all(&scratch_dir);
        let actual_lookup_path =
            scratch_dir.join(format!("test_lookup_{}.json", std::process::id()));
        std::fs::write(
            &actual_lookup_path,
            r#"{
                "schema_version": 1,
                "format": "banz_auto_profile_lookup",
                "decode": {
                    "glm53_flash|tp4|4|C=1|short": {
                        "model": "glm53_flash",
                        "topology": "tp4",
                        "cards": 4,
                        "users": 1,
                        "ctx": "short",
                        "draft_mode": "dflash2",
                        "k": 5,
                        "chunk": 512,
                        "tok_s_total": 250.0
                    }
                },
                "prefill": {
                    "glm53_flash|tp4|4|C=1|T=16|cold": {
                        "model": "glm53_flash",
                        "topology": "tp4",
                        "cards": 4,
                        "users": 1,
                        "ctx": "short",
                        "prefill_len": 16,
                        "cache_mode": "cold",
                        "chunk": 512,
                        "tok_s_total": 1000.0
                    }
                }
            }"#,
        )
        .expect("write test auto_profile_lookup");
        let cfg_strict = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            enable_demo: true,
            force_thinking: true,
            force_thinking_action: ForceThinkingAction::Reject,
            api_key: Some("case-secret".into()),
            auto_profile_lookup_path: Some(actual_lookup_path.to_string_lossy().into_owned()),
            ..ServerConfig::default()
        };
        let app_strict = build_http_app(&cfg_strict, &reg).expect("build strict lookup app");
        let _ = std::fs::remove_file(&actual_lookup_path);

        // P2-12: wrong model string + enable_thinking=false MUST return 400 (not 200 bypass!).
        // NIT 8: uppercase `BEARER` scheme must authenticate cleanly!
        let (st_bypass, _) = send_request(
            app_strict.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "BEARER case-secret")
                .body(Body::from(json!({"model": "bogus-other-model", "enable_thinking": false, "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(
            st_bypass,
            StatusCode::BAD_REQUEST,
            "P2-12: --force-thinking reject bypassed by alternate model name!"
        );

        // P2-11: valid request executes `resolve_auto_profile_or_fallback` + `resolve_prefill_chunk`
        // and updates live status telemetry (`last_auto_profile_k == 5`, `last_auto_profile_chunk == 512`).
        let (st_ok, _) = send_request(
            app_strict.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "BeArEr case-secret")
                .body(Body::from(json!({"model": "glm53_flash", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}).to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st_ok, StatusCode::OK);
        let (st_stat, body_stat) = send_request(
            app_strict.router.clone(),
            Request::get("/v1/engine/status")
                .header(header::AUTHORIZATION, "bearer case-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(st_stat, StatusCode::OK);
        let vs_strict: Value = serde_json::from_str(&body_stat).unwrap();
        assert_eq!(vs_strict["auto_profile_lookup_loaded"], true);
        assert_eq!(vs_strict["last_auto_profile_k"], 5);
        assert_eq!(vs_strict["last_auto_profile_chunk"], 512);
    }

    #[tokio::test]
    async fn bug8_and_nit_38c_a_forced_tool_choice_and_error_frame_checkpoint_eviction() {
        let reg = ModelRegistry::with_builtin_presets();
        let spec = reg.get("glm53_flash").expect("glm53_flash preset").clone();
        let policy = ReasoningPolicy::for_spec(&spec);

        // Prompt rendering: forced tool_choice adds post-</think> directive; "auto" stays untouched.
        let tools_vec = vec![
            json!({"name": "get_weather", "description": "weather", "input_schema": {"type": "object"}}),
            json!({"name": "get_time", "description": "time", "input_schema": {"type": "object"}}),
        ];
        let mut req_auto = ConversationRequest {
            id: "req_bug8".into(),
            model: "glm53_flash".into(),
            priority: None,
            messages: vec![json!({"role": "user", "content": "Paris weather?"})],
            tools: tools_vec.clone(),
            max_output_tokens: Some(32),
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            seed: None,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: false,
            routed_dp_rank: None,
            stop: Vec::new(),
            reasoning_effort: None,
            cache_salt: None,
            chat_template_kwargs: None,
            extra: Default::default(),
        };
        req_auto.extra.insert("tool_choice".into(), json!({"type": "auto"}));
        let p_auto = render_chat_prompt_with_policy(&spec, &req_auto, &policy)
            .unwrap()
            .rendered_text();
        assert!(prompt_opens_unclosed_thinking(&p_auto), "GLM-5.3 opens <think>: {p_auto}");
        assert!(!p_auto.contains("Tool choice policy:"), "auto must not inject directive");

        let mut req_tool = req_auto.clone();
        req_tool
            .extra
            .insert("tool_choice".into(), json!({"type": "tool", "name": "get_weather"}));
        let p_tool = render_chat_prompt_with_policy(&spec, &req_tool, &policy)
            .unwrap()
            .rendered_text();
        assert!(p_tool.contains("Tool choice policy:"));
        assert!(p_tool.contains("\"get_weather\""));

        // Live HTTP v2 runner verifying:
        // 1) Forced tool_choice ("any" & "tool") sends honest all-allowed bitmask with
        //    `enforced_via_vocab_scan: false` and `defer_until_think_close: true` (never clamping
        //    `<think>` reasoning prose on static runners!) and emits clean `tool_use`.
        // 2) `error` frames carrying `checkpoint_id` (both nested `stats.checkpoint_id=909` and
        //    flat top-level `checkpoint_id=910`) evict automatically via `RunnerCheckpointGuard`
        //    .
        let script = r#"
import json, sys, threading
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
    elif cmd == "evict_slot":
        with mu:
            evicted.append(msg["checkpoint_id"])
        emit({"event": "slot_evicted", "checkpoint_id": msg["checkpoint_id"]})
    elif cmd == "enqueue":
        rid = msg["req_id"]
        pids = msg.get("prompt_ids", [])
        if msg.get("max_tokens") == 1 and pids == [42]:
            emit({"event": "done", "req_id": rid, "tok": 7, "text": "ok", "finish_reason": "stop"})
            continue
        seed = msg.get("seed", 0)
        if seed in (1, 2):
            bm = msg.get("vocab_bitmask")
            assert bm is not None, "expected vocab_bitmask metadata"
            assert bm["enforced_via_vocab_scan"] is False, f"must not clamp static runner: {bm}"
            assert bm["defer_until_think_close"] is True, f"expected defer_until_think_close: {bm}"
            assert bm["allowed_token_count"] == bm["active_cols"], "all vocab tokens must stay allowed"
            assert bm["words"][0] == 0xFFFFFFFF, "first bitmask word must allow all tokens"
            emit({"event": "token", "req_id": rid, "tok": 10, "text": "Thinking about Paris weather.</think>", "is_thinking": True})
            emit({"event": "done", "req_id": rid, "tok": 11, "text": "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>", "is_thinking": False, "finish_reason": "stop", "stats": {"output_tokens": 2}})
        elif seed == 3:
            # NIT-38c-a: error frame with nested stats.checkpoint_id = 909
            emit({"event": "error", "req_id": rid, "error": "injected-slot-err-nested", "stats": {"checkpoint_id": 909}})
        elif seed == 4:
            # NIT-38c-a: error frame with flat top-level checkpoint_id = 910
            emit({"event": "error", "req_id": rid, "error": "injected-slot-err-flat", "checkpoint_id": 910})
        elif seed == 5:
            with mu:
                ev_copy = sorted(evicted)
            emit({"event": "done", "req_id": rid, "tok": 12, "text": json.dumps(ev_copy), "is_thinking": False, "finish_reason": "stop"})
"#;
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            boot_check_prompt_id: Some(42),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build bug8/nit38c app");
        for _ in 0..80 {
            if app.telemetry.boot_check() == BootCheckState::Pass {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(app.telemetry.boot_check(), BootCheckState::Pass);

        for (seed, tc) in [
            (1u64, json!({"type": "any"})),
            (2u64, json!({"type": "tool", "name": "get_weather"})),
        ] {
            let (st, body) = send_request(
                app.router.clone(),
                Request::post("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "glm53_flash",
                            "max_tokens": 32,
                            "seed": seed,
                            "tools": tools_vec,
                            "tool_choice": tc,
                            "messages": [{"role": "user", "content": "Paris weather?"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "seed={seed} body={body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["stop_reason"], "tool_use", "seed={seed} v={v}");
            let tool_blk = v["content"]
                .as_array()
                .unwrap()
                .iter()
                .find(|b| b["type"] == "tool_use")
                .expect("expected tool_use block");
            assert_eq!(tool_blk["name"], "get_weather");
            assert_eq!(tool_blk["input"], json!({"city": "Paris"}));
        }

        // Trigger both error frames carrying checkpoints (909 nested, 910 flat).
        for seed in [3u64, 4u64] {
            let (st, _body) = send_request(
                app.router.clone(),
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "glm53_flash",
                            "max_tokens": 16,
                            "seed": seed,
                            "messages": [{"role": "user", "content": "trigger error"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await;
            assert_ne!(st, StatusCode::OK, "seed={seed} should propagate runner error");
        }

        let bridge = app.runner_bridge.as_ref().expect("runner bridge");
        for _ in 0..100 {
            if bridge.snapshot().slot_evictions_sent >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let (st5, body5) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "glm53_flash",
                        "max_tokens": 16,
                        "seed": 5,
                        "messages": [{"role": "user", "content": "report evicted"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st5, StatusCode::OK, "body5={body5}");
        let v5: Value = serde_json::from_str(&body5).unwrap();
        assert_eq!(v5["choices"][0]["message"]["content"], "[909, 910]");
        assert_eq!(app.telemetry.radix_prefix.lock().unwrap().len(), 0);
        bridge.shutdown();
    }

    #[tokio::test]
    async fn busy_runner_late_trailing_done_keeps_checkpoint_for_next_turn() {
        // A worker that is reading another chat hands over the finished chat's checkpoint well after
        // the last token, behind another frame. Dropping it made every next turn reread the whole chat.
        let script = r#"
import json, sys, time
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
emit({"event": "ready", "protocol_version": 2, "max_slots": 8, "continuous_batching": True, "prefix_checkpoints": True})
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("cmd") == "shutdown":
        break
    if msg.get("cmd") == "evict_slot":
        emit({"event": "slot_evicted", "checkpoint_id": msg["checkpoint_id"]})
    if msg.get("cmd") != "enqueue":
        continue
    rid, pids = msg["req_id"], msg.get("prompt_ids", [])
    if msg.get("max_tokens") == 1 and pids == [42]:
        emit({"event": "done", "req_id": rid, "tok": 7, "text": "ok", "finish_reason": "stop"})
        continue
    emit({"event": "token", "req_id": rid, "tok": 10, "text": "answer", "is_thinking": False})
    emit({"event": "token", "req_id": rid, "tok": 248046, "text": "", "is_thinking": False})
    emit({"event": "token", "req_id": rid, "text": "", "is_thinking": False})
    time.sleep(1.2)
    emit({"event": "done", "req_id": rid, "finish_reason": "stop", "checkpoint_id": 77,
          "checkpoint_tokens": len(pids), "stats": {"output_tokens": 1}})
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            enable_prefix_prefill_skip: true,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            boot_check_prompt_id: Some(42),
            runner_watchdog_timeout_secs: Some(8),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build late done app");
        for _ in 0..80 {
            if app.telemetry.boot_check() == BootCheckState::Pass {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(app.telemetry.boot_check(), BootCheckState::Pass);

        let (status, body) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4_35b_a3b",
                        "max_tokens": 64,
                        "messages": [{"role": "user", "content": "a long agent chat"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let bridge = app.runner_bridge.as_ref().expect("runner bridge");
        let snap = bridge.snapshot();
        assert_eq!(snap.requests_cancelled, 0, "a finished request must not be cancelled: {snap:?}");
        assert_eq!(snap.late_checkpoint_evictions, 0, "the saved chat must not be thrown away: {snap:?}");
        assert!(
            !app.telemetry.radix_prefix.lock().unwrap().is_empty(),
            "the next turn must find the saved chat"
        );
        bridge.shutdown();
    }

    #[tokio::test]
    async fn p7_w2_tp1_inflight_32_trailing_done_retains_checkpoint_and_late_evict_nonfatal() {
        // Verifies Pass-7 Wave 2 #5 + TP1 P2 #7:
        // 1) TP1 `world_size=1` exposes `burst_max_c == 32` and `runner_bridge.max_inflight == 32`
        //    (no `runner backpressure limit reached (max_inflight=8)` on C=16 HTTP bursts!).
        // 2) Separate trailing `{"event":"done","checkpoint_id":...}` after `max_tokens` is
        //    captured via bounded grace drain -> `requests_completed >= 16`, `late_checkpoint_evictions == 0`,
        //    and `radix_prefix` actually indexes the completed checkpoints!
        // 3) Under concurrent `C=8` where 2 requests stop early on `stop` string (triggering
        //    `stream.cancel()` -> late `done` with `checkpoint_id` + non-fatal id-less `evict_slot`
        //    error), all 8 requests succeed (`HTTP 200`), `restarts == 0`, and zero siblings drop!
        let script = r#"
import json, os, sys, threading, time
mu = threading.Lock()
emit_nonfatal_on_evict = False
def emit(obj):
    with mu:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

emit({"event": "ready", "protocol_version": 2, "max_slots": 32, "continuous_batching": True, "prefix_checkpoints": True})

def handle_req(msg):
    rid = msg["req_id"]
    pids = msg.get("prompt_ids", [])
    if msg.get("max_tokens") == 1 and pids == [42]:
        emit({"event": "done", "req_id": rid, "tok": 7, "text": "ok", "finish_reason": "stop"})
        return
    seed = msg.get("seed", 0)
    if seed == 401:
        # TP2 S4B regression pin: EOS token (`248046`, done=false) followed by separate trailing
        # `done` frame carrying bit-63 checkpoint_id = 9223372036854775809 (`(1<<63)+1`)!
        emit({"event": "token", "req_id": rid, "tok": 10, "text": "LRU-radix", "is_thinking": False})
        emit({"event": "token", "req_id": rid, "tok": 248046, "text": "", "is_thinking": False})
        time.sleep(0.02)
        emit({
            "event": "done",
            "req_id": rid,
            "finish_reason": "stop",
            "checkpoint_id": 9223372036854775809,
            "checkpoint_tokens": max(1, len(pids) - 1),
            "slot_id": 0,
            "stats": {"output_tokens": 1},
        })
        return
    if seed == 402:
        # Turn 2 with identical prefix MUST receive checkpoint_id == 9223372036854775809!
        got_ck = msg.get("checkpoint_id")
        if got_ck != 9223372036854775809:
            emit({"event": "error", "req_id": rid, "error": f"expected bit-63 ckpt hint 9223372036854775809, got {got_ck!r}"})
            return
        ct = int(msg.get("checkpoint_tokens") or 0)
        emit({"event": "token", "req_id": rid, "tok": 10, "text": f"hit={got_ck}", "is_thinking": False})
        emit({"event": "token", "req_id": rid, "tok": 248046, "text": "", "is_thinking": False})
        emit({
            "event": "done",
            "req_id": rid,
            "finish_reason": "stop",
            "checkpoint_id": 9223372036854775810,
            "checkpoint_tokens": max(1, len(pids) - 1),
            "cached_tokens": ct,
            "prefix_prefill_skipped": True,
            "stats": {"output_tokens": 1},
        })
        return
    if seed == 999:
        # Simulate sudden mid-stream runner subprocess crash (SIGSEGV / EOF after 1 token).
        emit({"event": "token", "req_id": rid, "tok": 10, "text": "partial ", "is_thinking": False})
        time.sleep(0.015)
        os._exit(139)
    if seed in (201, 202):
        # Emit token containing user stop sequence "STOP", pause briefly, then send late `done`
        # carrying a checkpoint after host cancels!
        emit({"event": "token", "req_id": rid, "tok": 20, "text": "hi STOP more", "is_thinking": False})
        time.sleep(0.03)
        emit({"event": "done", "req_id": rid, "finish_reason": "stop", "checkpoint_id": 5000 + seed})
        return
    # Simulate v2 runner emitting N separate `token` frames (done=false) followed by `done` frame.
    time.sleep(0.015)
    emit({"event": "token", "req_id": rid, "tok": 10, "text": "tok1 ", "is_thinking": False})
    emit({"event": "token", "req_id": rid, "tok": 11, "text": "tok2", "is_thinking": False})
    emit({
        "event": "done",
        "req_id": rid,
        "finish_reason": "length",
        "checkpoint_id": 1000 + rid,
        "checkpoint_tokens": len(pids),
        "slot_id": rid % 16,
        "stats": {"output_tokens": 2},
    })

for raw in sys.stdin:
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "shutdown":
        break
    elif cmd == "enqueue":
        threading.Thread(target=handle_req, args=(msg,), daemon=True).start()
    elif cmd == "evict_slot":
        ck = msg["checkpoint_id"]
        if ck >= 5000:
            emit({"event": "error", "error": f"late unknown checkpoint {ck}", "fatal": False})
        else:
            emit({"event": "slot_evicted", "checkpoint_id": ck})
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            enable_prefix_prefill_skip: true,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            boot_check_prompt_id: Some(42),
            runner_watchdog_timeout_secs: Some(8),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build p7 tp1 app");
        for _ in 0..80 {
            if app.telemetry.boot_check() == BootCheckState::Pass {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(app.telemetry.boot_check(), BootCheckState::Pass);

        let bridge = app.runner_bridge.as_ref().expect("runner bridge");
        assert_eq!(app.telemetry.tp_tier_burst_max_c, 32);
        assert_eq!(bridge.snapshot().max_inflight, 32);

        // 1) Fire 16 concurrent TP1 requests (`max_tokens=2`) simultaneously.
        let mut futs = Vec::new();
        for i in 0..16usize {
            let router = app.router.clone();
            futs.push(tokio::spawn(async move {
                send_request(
                    router,
                    Request::post("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "model": "qwen4_35b_a3b",
                                "max_tokens": 2,
                                "seed": i + 1,
                                "messages": [{"role": "user", "content": format!("concurrent prompt {i}")}]
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
            }));
        }
        for f in futs {
            let (st, body) = f.await.unwrap();
            assert_eq!(st, StatusCode::OK, "C=16 request failed: {body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["choices"][0]["message"]["content"], "tok1 tok2");
        }
        let snap16 = bridge.snapshot();
        assert_eq!(snap16.requests_cancelled, 0, "trailing done must avoid premature cancel: {snap16:?}");
        assert_eq!(snap16.late_checkpoint_evictions, 0, "no spurious late eviction on normal completion: {snap16:?}");
        assert!(snap16.requests_completed >= 17, "expected boot + 16 completed: {snap16:?}");
        assert!(!app.telemetry.radix_prefix.lock().unwrap().is_empty(), "checkpoints must be indexed!");

        // 2) Fire C=8 where 2 requests cancel early on `stop` string and emit late checkpoints + non-fatal evict errors.
        let mut futs8 = Vec::new();
        for i in 0..8usize {
            let router = app.router.clone();
            let is_early_stop = i < 2;
            let seed = if is_early_stop { 201 + i } else { 300 + i };
            futs8.push(tokio::spawn(async move {
                let mut payload = json!({
                    "model": "qwen4_35b_a3b",
                    "max_tokens": 2,
                    "seed": seed,
                    "messages": [{"role": "user", "content": format!("c8 sibling {i}")}]
                });
                if is_early_stop {
                    payload["stop"] = json!(["STOP"]);
                }
                send_request(
                    router,
                    Request::post("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
                .await
            }));
        }
        for f in futs8 {
            let (st, body) = f.await.unwrap();
            assert_eq!(st, StatusCode::OK, "C=8 sibling failed on late checkpoint eviction: {body}");
        }
        for _ in 0..80 {
            let s = bridge.snapshot();
            if s.late_checkpoint_evictions >= 2 && s.runner_command_errors >= 2 && s.zombie_slots == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        let snap8 = bridge.snapshot();
        assert_eq!(snap8.late_checkpoint_evictions, 2, "snap8={snap8:?}");
        assert_eq!(snap8.runner_command_errors, 2, "non-fatal evict errors should be counted: {snap8:?}");
        assert_eq!(snap8.restarts, 0, "non-fatal late evictions must never restart runner!");
        assert_eq!(snap8.zombie_slots, 0, "snap8={snap8:?}");

        // 3) TP2 S4B regression pin: EOS token (`finish_reason=stop`, done=false) + separate
        //    trailing `done` carrying bit-63 `checkpoint_id = 9223372036854775809` MUST index
        //    into `radix_prefix` (zero extra `late_checkpoint_evictions`) and serve Turn 2 hit!
        let ev_before_eos = bridge.snapshot().late_checkpoint_evictions;
        let (st_r1, body_r1) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4_35b_a3b",
                        "max_tokens": 64,
                        "seed": 401,
                        "messages": [{"role": "user", "content": "Summarize the KV cache eviction policy for shared prefix checkpoints"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st_r1, StatusCode::OK, "EOS R1 failed: {body_r1}");
        let vr1: Value = serde_json::from_str(&body_r1).unwrap();
        assert_eq!(vr1["choices"][0]["finish_reason"], "stop");
        assert_eq!(vr1["choices"][0]["message"]["content"], "LRU-radix");
        assert_eq!(
            bridge.snapshot().late_checkpoint_evictions,
            ev_before_eos,
            "EOS trailing done must NOT trigger late_checkpoint_evictions!"
        );
        assert!(
            app.telemetry
                .radix_prefix
                .lock()
                .unwrap()
                .contains_checkpoint_for_gen(9_223_372_036_854_775_809, bridge.generation()),
            "bit-63 checkpoint_id must be indexed in radix_prefix after finish_reason=stop!"
        );

        let (st_r2, body_r2) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4_35b_a3b",
                        "max_tokens": 64,
                        "seed": 402,
                        "messages": [{"role": "user", "content": "Summarize the KV cache eviction policy for shared prefix checkpoints"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st_r2, StatusCode::OK, "EOS R2 failed: {body_r2}");
        let vr2: Value = serde_json::from_str(&body_r2).unwrap();
        assert_eq!(vr2["choices"][0]["message"]["content"], "hit=9223372036854775809");
        assert!(
            vr2["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap_or(0)
                > 0,
            "expected honest non-zero cached_tokens on Turn 2: {vr2}"
        );

        // 4) Mid-stream runner crash over OpenAI SSE emits an SSE error chunk, NOT silent `[DONE]`!
        let (st_cr, sse_cr) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4_35b_a3b",
                        "stream": true,
                        "max_tokens": 32,
                        "seed": 999,
                        "messages": [{"role": "user", "content": "crash mid stream"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st_cr, StatusCode::OK);
        assert!(sse_cr.contains("partial "), "expected first delta before crash: {sse_cr}");
        assert!(
            sse_cr.contains(r#""error""#) && sse_cr.contains(r#""server_error""#),
            "mid-stream runner crash MUST emit SSE error chunk: {sse_cr}"
        );
        assert!(
            !sse_cr.contains("data: [DONE]"),
            "mid-stream runner crash must NOT emit silent [DONE]: {sse_cr}"
        );
        bridge.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn fable_w1_checkpoint_evicted_prunes_radix_stats_and_temp_zero() {
        // Verifies items:
        // 1) `temperature: 0` on OpenAI & Anthropic propagates exact `temperature == 0.0`,
        //    `seed == None`, `top_k == 0`, `top_p == 1.0`, `min_p == 0.0`, zero penalties,
        //    zero `vocab_bitmask` (never forcing runner `need_full_sample`), while omitted
        //    `temperature` retains spec default `1.0`.
        // 2) Trailing `done` frame `stats.{draft_k, accepted_drafts, step_ms}` surfaces cleanly
        //    in `/v1/engine/status` and `/metrics`.
        // 3) Proactive `{"event":"checkpoint_evicted",...}` (single + batch `checkpoint_ids`)
        //    prunes `radix_prefix` immediately (zero phantom hits, zero stale `evict_slot`
        //    commands, zero `runner_command_errors`), and suppresses concurrent re-insertion
        //    when evicted while a request finishes.
        let script = r#"
import json, sys, time

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({"event": "ready", "protocol_version": 2, "max_slots": 8, "continuous_batching": True, "prefix_checkpoints": True})

evict_cmds_seen = []
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    cmd = msg.get("cmd")
    if cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
        continue
    if cmd == "evict_slot":
        evict_cmds_seen.append(msg.get("checkpoint_id"))
        emit({"event": "error", "error": f"stale evict_slot {msg.get('checkpoint_id')}", "fatal": False})
        continue
    if cmd not in ("generate", "enqueue"):
        continue
    rid = msg.get("req_id", msg.get("id", 0))
    pids = msg.get("prompt_ids", [])
    if msg.get("max_tokens") == 1 and pids == [42]:
        emit({"event": "done", "req_id": rid, "tok": 7, "text": "ok", "finish_reason": "stop"})
        continue
    tag = msg.get("max_tokens", 0)
    summary = {
        "temp": msg.get("temperature"),
        "seed": msg.get("seed"),
        "top_k": msg.get("top_k"),
        "top_p": msg.get("top_p"),
        "min_p": msg.get("min_p"),
        "rep": msg.get("repetition_penalty"),
        "pres": msg.get("presence_penalty"),
        "freq": msg.get("frequency_penalty"),
        "mask": msg.get("vocab_bitmask") is not None,
        "ck_hint": msg.get("checkpoint_id"),
        "evict_cmds": list(evict_cmds_seen),
    }
    if tag == 11:
        # Save checkpoint 9223372036854775821 with spec stats on trailing `done`.
        emit({"event": "token", "req_id": rid, "tok": 10, "text": json.dumps(summary), "is_thinking": False})
        emit({"event": "token", "req_id": rid, "tok": 248046, "text": "", "is_thinking": False})
        emit({
            "event": "done",
            "req_id": rid,
            "finish_reason": "stop",
            "checkpoint_id": 9223372036854775821,
            "checkpoint_tokens": max(1, len(pids) - 1),
            "stats": {"output_tokens": 1, "draft_k": 7, "accepted_drafts": 4.5, "step_ms": 17.6},
        })
    elif tag == 12:
        # Save a second checkpoint and emit single `checkpoint_evicted` for the first one!
        emit({"event": "checkpoint_evicted", "checkpoint_id": 9223372036854775821, "reason": "lru"})
        emit({"event": "token", "req_id": rid, "tok": 10, "text": json.dumps(summary), "is_thinking": False})
        emit({"event": "token", "req_id": rid, "tok": 248046, "text": "", "is_thinking": False})
        emit({
            "event": "done",
            "req_id": rid,
            "finish_reason": "stop",
            "checkpoint_id": 9223372036854775822,
            "checkpoint_tokens": max(1, len(pids) - 1),
            "stats": {"output_tokens": 1, "draft_k": 7, "accepted_drafts": 5.25, "step_ms": 14.2},
        })
    elif tag == 13:
        # Opus P2-2: bare `id` without `checkpoint_id` MUST be ignored (never clashes with req_id)!
        emit({"event": "checkpoint_evicted", "id": 9223372036854775822})
        # Opus P2-3: both `checkpoint_id` AND `checkpoint_ids` in the same frame (with duplicate + 0)
        # MUST BOTH be processed without duplicating the shared ID!
        emit({
            "event": "checkpoint_evicted",
            "checkpoint_id": 9223372036854775822,
            "checkpoint_ids": [9223372036854775822, 9223372036854775823, 0],
        })
        # Also verify empty `checkpoint_ids` does NOT suppress `checkpoint_id`!
        emit({"event": "checkpoint_evicted", "checkpoint_ids": [], "checkpoint_id": 9223372036854775824})
        emit({"event": "token", "req_id": rid, "tok": 10, "text": json.dumps(summary), "is_thinking": False})
        emit({"event": "token", "req_id": rid, "tok": 248046, "text": "", "is_thinking": False})
        emit({
            "event": "done",
            "req_id": rid,
            "finish_reason": "stop",
            "checkpoint_id": 9223372036854775823,
            "checkpoint_tokens": max(1, len(pids) - 1),
            "stats": {"output_tokens": 1},
        })
    else:
        emit({"event": "token", "req_id": rid, "tok": 10, "text": json.dumps(summary), "is_thinking": False})
        emit({"event": "done", "req_id": rid, "finish_reason": "stop", "stats": {"output_tokens": 1}})
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            enable_prefix_prefill_skip: true,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            boot_check_prompt_id: Some(42),
            runner_watchdog_timeout_secs: Some(8),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build fable w1 app");
        for _ in 0..80 {
            if app.telemetry.boot_check() == BootCheckState::Pass {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(app.telemetry.boot_check(), BootCheckState::Pass);
        let bridge = app.runner_bridge.as_ref().expect("runner bridge");
        let cur_gen = bridge.generation();

        // 1) OpenAI temperature: 0 -> exact 0.0, seed None, no sampling knobs + save ckpt ...5821.
        let (st1, b1) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4_35b_a3b",
                        "temperature": 0,
                        "max_tokens": 11,
                        "messages": [{"role": "user", "content": "shared prefix alpha bravo charlie delta echo"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st1, StatusCode::OK, "req1 failed: {b1}");
        let v1: Value = serde_json::from_str(&b1).unwrap();
        let s1: Value = serde_json::from_str(v1["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        assert_eq!(s1["temp"], json!(0.0));
        assert!(s1["seed"].is_null(), "temperature=0 must not inject unseeded RNG seed: {s1}");
        assert_eq!(s1["top_k"], json!(0));
        assert_eq!(s1["top_p"], json!(1.0));
        assert_eq!(s1["min_p"], json!(0.0));
        assert!(s1["rep"].is_null() && s1["pres"].is_null() && s1["freq"].is_null());
        assert_eq!(s1["mask"], json!(false));
        let has_5821 = {
            let rt = app.telemetry.radix_prefix.lock().unwrap();
            rt.contains_checkpoint_for_gen(9223372036854775821, cur_gen)
        };
        assert!(has_5821);

        // Verify trailing-done spec stats surfaced in BOTH /v1/engine/status and /metrics!
        let (st_stat, body_stat) = send_request(
            app.router.clone(),
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st_stat, StatusCode::OK);
        let vs: Value = serde_json::from_str(&body_stat).unwrap();
        assert_eq!(vs["last_draft_k"], json!(7));
        assert_eq!(vs["last_accepted_drafts"], json!(4.5));
        assert_eq!(vs["last_step_ms"], json!(17.6));

        let (st_m, body_m) = send_request(
            app.router.clone(),
            Request::get("/metrics").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st_m, StatusCode::OK);
        let prom_val = |body: &str, name: &str| -> String {
            body.lines()
                .find(|l| l.starts_with(name) && !l.starts_with('#'))
                .and_then(|l| l.split_whitespace().last())
                .unwrap_or("")
                .to_owned()
        };
        assert_eq!(prom_val(&body_m, "banz_active_draft_k{"), "7.0", "{body_m}");
        assert_eq!(prom_val(&body_m, "banz_last_accepted_drafts{"), "4.5", "{body_m}");
        assert_eq!(prom_val(&body_m, "banz_last_step_ms{"), "17.6", "{body_m}");

        // 2) Anthropic temperature: 0 AND default temperature: 1.0 check; also evict ...5821!
        let (st2, b2) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4_35b_a3b",
                        "temperature": 0,
                        "max_tokens": 12,
                        "messages": [{"role": "user", "content": "different prompt xray yankee zulu"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st2, StatusCode::OK, "req2 failed: {b2}");
        let v2: Value = serde_json::from_str(&b2).unwrap();
        let s2: Value = serde_json::from_str(v2["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(s2["temp"], json!(0.0));
        assert!(s2["seed"].is_null());

        // Checkpoint ...5821 MUST now be pruned from radix_prefix; evict_slot_for_gen must skip it!
        let still_has_5821 = {
            let rt = app.telemetry.radix_prefix.lock().unwrap();
            rt.contains_checkpoint_for_gen(9223372036854775821, cur_gen)
        };
        assert!(!still_has_5821);
        assert_eq!(bridge.evict_slot_for_gen(9223372036854775821, cur_gen), Ok(false));
        let has_5822 = {
            let rt = app.telemetry.radix_prefix.lock().unwrap();
            rt.contains_checkpoint_for_gen(9223372036854775822, cur_gen)
        };
        assert!(has_5822);

        // 3) Re-send first prefix (with omitted temperature -> retains spec default 1.0):
        //    MUST have ck_hint == null (zero phantom radix hit!), and batch-evicts ...5822 & ...5823!
        let (st3, b3) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4_35b_a3b",
                        "max_tokens": 13,
                        "messages": [{"role": "user", "content": "shared prefix alpha bravo charlie delta echo follow up"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st3, StatusCode::OK, "req3 failed: {b3}");
        let v3: Value = serde_json::from_str(&b3).unwrap();
        let s3: Value = serde_json::from_str(v3["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        assert_eq!(s3["temp"], json!(1.0), "spec default temperature 1.0 must stay intact");
        assert!(s3["ck_hint"].is_null(), "evicted checkpoint must NOT produce phantom radix hit: {s3}");
        assert_eq!(s3["evict_cmds"], json!([]), "no stale evict_slot commands allowed");

        // Neither ...5822 (batch evicted) nor ...5823 (pre-evicted mid-flight) may reside in radix!
        {
            let rt = app.telemetry.radix_prefix.lock().unwrap();
            assert_eq!(rt.len(), 0, "radix_prefix should be completely clean after runner evictions");
            // Generation fence check: wrong generation is a safe no-op.
            drop(rt);
        }
        let snap = bridge.snapshot();
        // 5821 (tag 12) + 5822 (single) + 5823 (array, 5822 deduped) + 5824 (empty array + single) = 4!
        assert_eq!(snap.runner_checkpoint_evictions, 4);
        assert!(bridge.was_checkpoint_evicted_for_gen(9223372036854775824, cur_gen));
        assert_eq!(snap.slot_evictions_sent, 0);
        assert_eq!(snap.runner_command_errors, 0);

        let (_st_m2, body_m2) = send_request(
            app.router.clone(),
            Request::get("/metrics").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(prom_val(&body_m2, "banz_runner_checkpoint_evictions_total{"), "4.0", "{body_m2}");
        assert_eq!(prom_val(&body_m2, "banz_last_accepted_drafts{"), "5.25", "{body_m2}");
        assert_eq!(prom_val(&body_m2, "banz_last_step_ms{"), "14.2", "{body_m2}");

        // Stale generation fence check directly on RadixPrefixTree::remove_checkpoint_for_gen.
        {
            let mut rt = app.telemetry.radix_prefix.lock().unwrap();
            let _ = rt.insert_for_gen(
                RadixInsertRequest {
                    tokens: &[1, 2, 3],
                    checkpoint_id: Some(777),
                    slot_affinity: Some(0),
                    estimated_bytes: 512,
                    session_id: 1,
                    now_ms: 1000,
                    spec_compatible: true,
                    dsa_kpool_saved: false,
                },
                cur_gen,
            );
            assert!(rt.remove_checkpoint_for_gen(777, cur_gen + 1).is_none());
            assert!(rt.contains_checkpoint_for_gen(777, cur_gen));
            assert!(rt.remove_checkpoint_for_gen(777, cur_gen).is_some());
            assert!(!rt.contains_checkpoint_for_gen(777, cur_gen));
        }

        bridge.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn fable_w1_p1_1_eviction_during_radix_lock_prevents_dead_entry() {
        // audit P1-1 regression pin: runner sends `done(checkpoint_id=C)` FIRST, then sends
        // `checkpoint_evicted(checkpoint_id=C)` while `radix_prefix` is held (forcing the request
        // task to stall right before entering the radix-locked insert closure while the eviction
        // is already recorded in `recent_runner_evictions`). Once `radix_prefix` is released, the
        // inside-lock `was_checkpoint_evicted_for_gen` check prevents re-insertion and leaves ZERO
        // dead entries and ZERO stale `evict_slot` commands!
        let script = r#"
import json, sys, time

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({"event": "ready", "protocol_version": 2, "max_slots": 8, "continuous_batching": True, "prefix_checkpoints": True})

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    cmd = msg.get("cmd")
    if cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
        continue
    if cmd == "evict_slot":
        emit({"event": "error", "error": f"unexpected evict_slot {msg.get('checkpoint_id')}", "fatal": False})
        continue
    if cmd not in ("generate", "enqueue"):
        continue
    rid = msg.get("req_id", msg.get("id", 0))
    pids = msg.get("prompt_ids", [])
    if msg.get("max_tokens") == 1 and pids == [42]:
        emit({"event": "done", "req_id": rid, "tok": 7, "text": "ok", "finish_reason": "stop"})
        continue
    seed = int(msg.get("seed") or 0)
    if seed >= 5850:
        ck = (1 << 63) + seed
        emit({"event": "token", "req_id": rid, "tok": 10, "text": "first ", "is_thinking": False})
        # Give test time to acquire `radix_prefix` right after first SSE delta arrives.
        time.sleep(0.06)
        emit({"event": "token", "req_id": rid, "tok": 248046, "text": "", "is_thinking": False})
        emit({
            "event": "done",
            "req_id": rid,
            "finish_reason": "stop",
            "checkpoint_id": ck,
            "checkpoint_tokens": max(1, len(pids) - 1),
            "stats": {"output_tokens": 1},
        })
        time.sleep(0.03)
        emit({"event": "checkpoint_evicted", "checkpoint_id": ck, "reason": "lru"})
    else:
        hint = msg.get("checkpoint_id")
        emit({"event": "token", "req_id": rid, "tok": 10, "text": f"hint={hint}", "is_thinking": False})
        emit({"event": "done", "req_id": rid, "finish_reason": "stop", "stats": {"output_tokens": 1}})
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            dry_run_cpu_only: true,
            enable_demo: true,
            enable_prefix_prefill_skip: true,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            boot_check_prompt_id: Some(42),
            runner_watchdog_timeout_secs: Some(8),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build p1-1 app");
        for _ in 0..80 {
            if app.telemetry.boot_check() == BootCheckState::Pass {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(app.telemetry.boot_check(), BootCheckState::Pass);
        let bridge = app.runner_bridge.as_ref().expect("runner bridge");
        let cur_gen = bridge.generation();

        for seed in 5850u64..5853u64 {
            let ck = (1u64 << 63) + seed;
            let req = Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4_35b_a3b",
                        "stream": true,
                        "temperature": 0,
                        "seed": seed,
                        "max_tokens": 8,
                        "messages": [{"role": "user", "content": format!("toctou race prefix alpha beta gamma {seed}")}]
                    })
                    .to_string(),
                ))
                .unwrap();
            let resp = app.router.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let mut body_stream = resp.into_body();
            // Wait until first SSE frame arrives (proves prefix lookup already released radix lock).
            let mut saw_first = false;
            while let Some(frame_res) = http_body_util::BodyExt::frame(&mut body_stream).await {
                if let Ok(frame) = frame_res
                    && let Some(data) = frame.data_ref()
                    && std::str::from_utf8(data).is_ok_and(|s| s.contains("first "))
                {
                    saw_first = true;
                    break;
                }
            }
            assert!(saw_first, "expected first SSE chunk before locking radix_prefix");

            // Hold `radix_prefix` while the runner emits `done(ck)` and then `checkpoint_evicted(ck)`.
            // Because `record_runner_checkpoint_evicted` updates `recent_runner_evictions` BEFORE
            // acquiring `radix_prefix`, polling `was_checkpoint_evicted_for_gen` never deadlocks!
            {
                let _hold_radix = app.telemetry.radix_prefix.lock().unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(3);
                while !bridge.was_checkpoint_evicted_for_gen(ck, cur_gen) {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out waiting for checkpoint_evicted({ck})"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                }
                // Let the request task arrive at `radix_prefix.lock()` right beside the callback.
                std::thread::sleep(Duration::from_millis(15));
            }

            // Drain remaining SSE frames until stream completion.
            let _rest = http_body_util::BodyExt::collect(body_stream).await.unwrap();

            assert!(
                !app.telemetry
                    .radix_prefix
                    .lock()
                    .unwrap()
                    .contains_checkpoint_for_gen(ck, cur_gen),
                "P1-1: dead checkpoint {ck} must NEVER be inserted after checkpoint_evicted!"
            );
        }

        // Follow-up request matching seed=5850 prefix MUST get hint=None (zero phantom hit!).
        let (st_f, body_f) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4_35b_a3b",
                        "temperature": 0,
                        "seed": 1,
                        "max_tokens": 8,
                        "messages": [{"role": "user", "content": "toctou race prefix alpha beta gamma 5850 follow up"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st_f, StatusCode::OK, "follow-up failed: {body_f}");
        let vf: Value = serde_json::from_str(&body_f).unwrap();
        assert_eq!(vf["choices"][0]["message"]["content"], "hint=None");
        assert_eq!(app.telemetry.radix_prefix.lock().unwrap().len(), 0);
        let snap = bridge.snapshot();
        assert_eq!(snap.runner_checkpoint_evictions, 3);
        assert_eq!(snap.slot_evictions_sent, 0);
        assert_eq!(snap.runner_command_errors, 0);
        bridge.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_w8_1_sys_ckpt_ends_anthropic_claude_code_sessions_over_98pct() {
        let script = r#"
import json, sys
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
emit({
    "event": "ready",
    "protocol_version": 2,
    "max_slots": 4,
    "continuous_batching": True,
    "prefix_checkpoints": True,
    "chunked_prefill": True
})
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if msg.get("cmd") == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
        continue
    if msg.get("cmd") in ("enqueue", "generate"):
        rid = msg.get("req_id", msg.get("id", 0))
        pids = msg.get("prompt_ids", [])
        if msg.get("max_tokens") == 1 and pids == [42]:
            emit({"event": "token", "req_id": rid, "tok": 10, "text": "ok", "is_thinking": False})
            emit({"event": "done", "req_id": rid, "finish_reason": "length", "stats": {"output_tokens": 1}})
            continue
        rec = {
            "has_key": "sys_ckpt_ends" in msg,
            "sys_ckpt_ends": msg.get("sys_ckpt_ends"),
            "plen": len(pids),
            "pids": pids,
        }
        emit({"event": "token", "req_id": rid, "tok": 10, "text": json.dumps(rec), "is_thinking": False})
        emit({"event": "done", "req_id": rid, "finish_reason": "stop", "stats": {"output_tokens": 1}})
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            enable_prefix_prefill_skip: true,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            boot_check_prompt_id: Some(42),
            runner_watchdog_timeout_secs: Some(8),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build w8.1 sys_ckpt app");
        for _ in 0..80 {
            if app.telemetry.boot_check() == BootCheckState::Pass {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(app.telemetry.boot_check(), BootCheckState::Pass);
        let bridge = app.runner_bridge.as_ref().expect("runner bridge");

        // Realistic Claude Code prompt proportions: ~400-tok system + tools, ~180-tok CLAUDE.md
        // reminder, ~180-tok memory/env reminder, and a 4-word session-unique user prompt.
        let sys_text = (0..380)
            .map(|i| format!("sysword{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let claude_md = format!(
            "<system-reminder>\n{}\n</system-reminder>\n",
            (0..180)
                .map(|i| format!("claudemd{i}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let env_rem = format!(
            "<system-reminder>\n# Environment\n{}\n</system-reminder>\n",
            (0..180)
                .map(|i| format!("envfact{i}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let tools = json!([{
            "name": "Read",
            "description": "Read a file from disk verbatim.",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}
        }]);

        let send_sess = |prompt: &str, spoof: bool| {
            let mut payload = json!({
                "model": "glm53_flash",
                "max_tokens": 16,
                "temperature": 0,
                "system": [{"type": "text", "text": sys_text}],
                "tools": tools,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": claude_md},
                        {"type": "text", "text": env_rem},
                        {"type": "text", "text": prompt}
                    ]
                }]
            });
            if spoof {
                payload["__banz_first_user_prefix_bytes"] = json!(999_999);
            }
            let router = app.router.clone();
            async move {
                let (st, body) = send_request(
                    router,
                    Request::post("/v1/messages")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
                .await;
                assert_eq!(st, StatusCode::OK, "messages failed: {body}");
                let v: Value = serde_json::from_str(&body).unwrap();
                let txt = v["content"][0]["text"].as_str().unwrap();
                serde_json::from_str::<Value>(txt).unwrap()
            }
        };

        let rec_a = send_sess("Reply only: OMEGA", false).await;
        let rec_b = send_sess("Reply only: SIGMA", true).await;
        assert_eq!(rec_a["has_key"], true);
        assert_eq!(rec_b["has_key"], true);
        let c_a: Vec<usize> = rec_a["sys_ckpt_ends"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let c_b: Vec<usize> = rec_b["sys_ckpt_ends"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(c_a.len(), 2, "expected [ckpt1, ckpt2], got {c_a:?}");
        assert_eq!(c_a, c_b, "two new sessions MUST emit identical sys_ckpt_ends!");
        let (ckpt1, ckpt2) = (c_a[0], c_a[1]);
        let pids_a: Vec<u64> = rec_a["pids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let pids_b: Vec<u64> = rec_b["pids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert!(ckpt1 >= 128);
        assert!(ckpt2 >= ckpt1 + 128);
        assert!(pids_a.len() >= ckpt2 + 2);
        assert_eq!(pids_a[..ckpt1], pids_b[..ckpt1]);
        assert_eq!(pids_a[..ckpt2], pids_b[..ckpt2]);
        assert_ne!(pids_a, pids_b);
        let ratio = (ckpt2 as f64) / (pids_a.len() as f64);
        assert!(
            ratio > 0.98,
            "expected ckpt2 to cover >98% of prompt, got {ckpt2}/{} ({ratio:.4})",
            pids_a.len()
        );

        // Short prompt (<128 tokens) MUST omit `sys_ckpt_ends` completely.
        let (st_s, body_s) = send_request(
            app.router.clone(),
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "glm53_flash",
                        "max_tokens": 16,
                        "temperature": 0,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st_s, StatusCode::OK, "short failed: {body_s}");
        let vs: Value = serde_json::from_str(&body_s).unwrap();
        let rec_s: Value = serde_json::from_str(vs["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(rec_s["has_key"], false, "short prompt must omit sys_ckpt_ends");

        bridge.shutdown();
    }

    #[test]
    fn test_w8_1_sys_ckpt_ends_cache_control_flattened_openai_and_qwen4() {
        let tok = PromptTokenizer::DeterministicFallback { vocab_size: 131_072 };
        let sys_text = (0..180).map(|i| format!("sys{i}")).collect::<Vec<_>>().join(" ");
        let doc_text = format!(
            "{} ",
            (0..200).map(|i| format!("doc{i}")).collect::<Vec<_>>().join(" ")
        );

        // 1) OpenAI multi-block array with explicit `cache_control` (no <system-reminder>) + Qwen4 trim.
        let qwen_spec = ModelSpec::preset_qwen4_35b_a3b();
        let mk_qwen_req = |tail: &str| ConversationRequest {
            id: "r".to_owned(),
            model: "qwen4_35b_a3b".to_owned(),
            priority: None,
            messages: vec![
                json!({"role": "system", "content": sys_text}),
                json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": format!("   {doc_text}"), "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": tail, "cache_control": {"type": "ephemeral"}}
                    ]
                }),
            ],
            tools: Vec::new(),
            max_output_tokens: Some(16),
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            seed: None,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: false,
            routed_dp_rank: None,
            stop: Vec::new(),
            reasoning_effort: None,
            cache_salt: None,
            chat_template_kwargs: None,
            extra: std::collections::BTreeMap::new(),
        };
        let ra = mk_qwen_req("Reply only: OMEGA");
        let rb = mk_qwen_req("Reply only: SIGMA");
        let pa = render_chat_prompt(&qwen_spec, &ra).unwrap();
        let pb = render_chat_prompt(&qwen_spec, &rb).unwrap();
        let (ia, sa) = tok.encode_prompt_with_span_offsets(&pa).unwrap();
        let (ib, sb) = tok.encode_prompt_with_span_offsets(&pb).unwrap();
        let ca = compute_sys_ckpt_ends(&qwen_spec, &ra, &pa, &ia, &sa, &tok);
        let cb = compute_sys_ckpt_ends(&qwen_spec, &rb, &pb, &ib, &sb, &tok);
        assert_eq!(ca.len(), 2, "qwen4 cache_control expected [ckpt1, ckpt2], got {ca:?}");
        assert_eq!(ca, cb);
        assert_eq!(ia[..ca[1]], ib[..cb[1]]);
        assert!(ia.len() >= ca[1] + 2);

        // 2) Flattened string with nested `</system-reminder>` documentation inside CLAUDE.md.
        let glm_spec = ModelSpec::preset_glm53_flash();
        let flat_prefix = format!(
            "<system-reminder>\nNote about literal </system-reminder> tag {}\n</system-reminder>\n",
            (0..220).map(|i| format!("rule{i}")).collect::<Vec<_>>().join(" ")
        );
        let mk_flat = |tail: &str| ConversationRequest {
            messages: vec![
                json!({"role": "system", "content": sys_text}),
                json!({"role": "user", "content": format!("{flat_prefix}{tail}")}),
            ],
            ..mk_qwen_req("")
        };
        let fa = mk_flat("Reply only: OMEGA");
        let fb = mk_flat("Reply only: SIGMA");
        let pfa = render_chat_prompt(&glm_spec, &fa).unwrap();
        let pfb = render_chat_prompt(&glm_spec, &fb).unwrap();
        let (ifa, sfa) = tok.encode_prompt_with_span_offsets(&pfa).unwrap();
        let (ifb, sfb) = tok.encode_prompt_with_span_offsets(&pfb).unwrap();
        let cfa = compute_sys_ckpt_ends(&glm_spec, &fa, &pfa, &ifa, &sfa, &tok);
        let cfb = compute_sys_ckpt_ends(&glm_spec, &fb, &pfb, &ifb, &sfb, &tok);
        assert_eq!(cfa.len(), 2);
        assert_eq!(cfa, cfb);
        assert_eq!(ifa[..cfa[1]], ifb[..cfb[1]]);
        assert!((cfa[1] as f64) / (ifa.len() as f64) > 0.98);

        // 3) Multi-block array where user's prompt itself mentions `</system-reminder>`:
        //    ckpt2 MUST stop at the end of block 0, NOT inside the user prompt!
        let mut ma = mk_qwen_req("");
        ma.messages = vec![
            json!({"role": "system", "content": sys_text}),
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": flat_prefix},
                    {"type": "text", "text": "Explain </system-reminder> XML semantics here"}
                ]
            }),
        ];
        let pma = render_chat_prompt(&glm_spec, &ma).unwrap();
        let (ima, sma) = tok.encode_prompt_with_span_offsets(&pma).unwrap();
        let cma = compute_sys_ckpt_ends(&glm_spec, &ma, &pma, &ima, &sma, &tok);
        assert_eq!(cma, cfa, "multi-block ckpt2 must ignore </system-reminder> inside user prompt");
    }

    #[test]
    fn test_w8_1_sys_ckpt_ends_hf_bpe_cross_boundary_merge_walks_back() {
        // Real `resin_recipe::Tokenizer` JSON with BPE merge `("foo", "bar") -> "foobar"` and
        // `("foo", "A") -> "fooA"` plus GLM special tokens.
        let mut vocab = serde_json::Map::new();
        let base_toks = [
            " ", "\n", "a", "b", "c", "d", "e", "f", "g", "h", "i", "l", "m", "n", "o", "p", "q",
            "r", "s", "t", "u", "v", "w", "x", "y", "z", "A", "B", "C", "E", "G", "H", "I", "L",
            "M", "O", "R", "S", "T", "Z", "0", ":", "-", "<", ">", "/", "foo", "bar", "foobar",
            "fooA", "baz",
        ];
        let mut next_id = 0u32;
        for t in base_toks {
            vocab.insert(t.to_owned(), json!(next_id));
            next_id += 1;
        }
        let specials = ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>"];
        let mut added = Vec::new();
        for sp in specials {
            added.push(json!({
                "id": next_id,
                "content": sp,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
            next_id += 1;
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": " ",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": vocab,
                "merges": [
                    ["f", "o"],
                    ["fo", "o"],
                    ["b", "a"],
                    ["ba", "r"],
                    ["ba", "z"],
                    ["foo", "bar"],
                    ["foo", "A"]
                ]
            }
        });
        // Add intermediate merge pieces "fo" and "ba" to vocab cleanly.
        let mut tok_json = tok_json;
        tok_json["model"]["vocab"]["fo"] = json!(next_id);
        tok_json["model"]["vocab"]["ba"] = json!(next_id + 1);

        let hf_tok = Arc::new(
            Tokenizer::from_bytes(tok_json.to_string().as_bytes()).expect("parse synthetic BPE"),
        );
        let encoder = TokenizerEncoder::new(Arc::clone(&hf_tok)).expect("build encoder");
        let ptok = PromptTokenizer::HuggingFace {
            tokenizer: hf_tok,
            encoder: Box::new(encoder),
            ordinary: None,
            prefix_tok_cache: None,
            source: "<mem>".to_owned(),
        };

        let spec = ModelSpec::preset_glm53_flash();
        let sys_str = "abc ".repeat(45); // >128 BPE tokens
        let cached_prefix = format!("{}foo", "def ".repeat(45)); // ends in mergeable "foo"
        let mk_req = |user_tail: &str| ConversationRequest {
            id: "bpe".to_owned(),
            model: "glm53_flash".to_owned(),
            priority: None,
            messages: vec![
                json!({"role": "system", "content": sys_str}),
                json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": cached_prefix, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": user_tail}
                    ]
                }),
            ],
            tools: Vec::new(),
            max_output_tokens: Some(8),
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            seed: None,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: false,
            routed_dp_rank: None,
            stop: Vec::new(),
            reasoning_effort: None,
            cache_salt: None,
            chat_template_kwargs: None,
            extra: std::collections::BTreeMap::new(),
        };
        // Session A triggers cross-boundary merge ("foo" + "bar" -> "foobar"); Session B does not ("foo" + " baz").
        let req_merge = mk_req("bar omega");
        let req_clean = mk_req(" baz sigma");
        let p_m = render_chat_prompt(&spec, &req_merge).unwrap();
        let p_c = render_chat_prompt(&spec, &req_clean).unwrap();
        let (ids_m, off_m) = ptok.encode_prompt_with_span_offsets(&p_m).unwrap();
        let (ids_c, off_c) = ptok.encode_prompt_with_span_offsets(&p_c).unwrap();
        let ck_m = compute_sys_ckpt_ends(&spec, &req_merge, &p_m, &ids_m, &off_m, &ptok);
        let ck_c = compute_sys_ckpt_ends(&spec, &req_clean, &p_c, &ids_c, &off_c, &ptok);
        assert_eq!(ck_m.len(), 2, "expected [ckpt1, ckpt2], got {ck_m:?}");
        assert_eq!(
            ck_m, ck_c,
            "cross-boundary BPE merge walkback MUST yield identical ckpt2 across sessions!"
        );
        assert_eq!(ids_m[..ck_m[0]], ids_c[..ck_c[0]]);
        assert_eq!(ids_m[..ck_m[1]], ids_c[..ck_c[1]]);
        // Also verify `ids_m[ck_m[0]]` is the exact `<|user|>` special token.
        assert_eq!(
            ptok.decode_tokens(&ids_m[ck_m[0]..ck_m[0] + 1]).as_deref(),
            Some("<|user|>")
        );

        // Also test `<system-reminder>...</system-reminder>\n` + "OMEGA" vs "\nSIGMA" (no walkback loss!).
        let rem_a = format!("<system-reminder>\n{}\n</system-reminder>\n", "def ".repeat(45));
        let req_ra = ConversationRequest {
            messages: vec![
                json!({"role": "system", "content": sys_str}),
                json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": rem_a},
                        {"type": "text", "text": "Reply only: OMEGA"}
                    ]
                }),
            ],
            ..mk_req("")
        };
        let req_rb = ConversationRequest {
            messages: vec![
                json!({"role": "system", "content": sys_str}),
                json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": rem_a},
                        {"type": "text", "text": "\nReply only: SIGMA"}
                    ]
                }),
            ],
            ..mk_req("")
        };
        let pra = render_chat_prompt(&spec, &req_ra).unwrap();
        let prb = render_chat_prompt(&spec, &req_rb).unwrap();
        let (ira, ora) = ptok.encode_prompt_with_span_offsets(&pra).unwrap();
        let (irb, orb) = ptok.encode_prompt_with_span_offsets(&prb).unwrap();
        let cra = compute_sys_ckpt_ends(&spec, &req_ra, &pra, &ira, &ora, &ptok);
        let crb = compute_sys_ckpt_ends(&spec, &req_rb, &prb, &irb, &orb, &ptok);
        assert_eq!(cra.len(), 2);
        assert_eq!(cra, crb);
        assert_eq!(ira[..cra[1]], irb[..crb[1]]);

        // vet P1-1 regression pin: 3-byte UTF-8 char (`U+2500`) straddling byte 96 (`window.len/2`)
        // AND 4-byte emoji (`U+1F680`) straddling the 192-byte window start must NEVER panic!
        let box_ch = "\u{2500}"; // 3 UTF-8 bytes
        let mut s192 = "a".repeat(95);
        s192.push_str(box_ch); // occupies bytes 95, 96, 97 -> straddles 192/2 = 96!
        s192.push_str(&"b".repeat(94));
        assert_eq!(s192.len(), 192);
        assert!(!s192.is_char_boundary(s192.len() / 2));
        let mut s_long = "x".repeat(50);
        s_long.push('\u{1F680}'); // 4 UTF-8 bytes
        s_long.push_str(&s192);
        if let PromptTokenizer::HuggingFace { ref encoder, .. } = ptok {
            let _ = bpe_boundary_unstable_tokens(encoder.as_ref(), &s192);
            let _ = bpe_boundary_unstable_tokens(encoder.as_ref(), &s_long);
            // Also test every single byte alignment 0..=4 across `U+2500` with a newline present.
            for pad in 0..=4usize {
                let mut varied = "a".repeat(92 + pad);
                varied.push_str(box_ch);
                varied.push('\n');
                varied.push_str(&"c".repeat(96 - pad));
                let _ = bpe_boundary_unstable_tokens(encoder.as_ref(), &varied);
            }
        }
        // Full compute_sys_ckpt_ends path with multibyte UTF-8 box-drawing line right at mid-window.
        let utf8_rem = format!(
            "<system-reminder>\n{}\n{}\n</system-reminder>\n",
            "def ".repeat(40),
            s192
        );
        let req_u = ConversationRequest {
            messages: vec![
                json!({"role": "system", "content": sys_str}),
                json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": utf8_rem},
                        {"type": "text", "text": "Reply only: OMEGA"}
                    ]
                }),
            ],
            ..mk_req("")
        };
        let pu = render_chat_prompt(&spec, &req_u).unwrap();
        let (iu, ou) = ptok.encode_prompt_with_span_offsets(&pu).unwrap();
        let cu = compute_sys_ckpt_ends(&spec, &req_u, &pu, &iu, &ou, &ptok);
        assert_eq!(cu.len(), 2, "multibyte UTF-8 reminder must compute [ckpt1, ckpt2] safely");
    }

    #[tokio::test]
    async fn test_w9_glm_rejects_low_and_off_and_max_context_tokens_clamps() {
        // Finding #15: GLM wire mapping permits only high/max; low and off return None.
        assert_eq!(ReasoningEffortLevel::XHigh.glm_wire_str(), Some("max"));
        assert_eq!(ReasoningEffortLevel::High.glm_wire_str(), Some("high"));
        assert_eq!(ReasoningEffortLevel::Low.glm_wire_str(), None);
        assert_eq!(ReasoningEffortLevel::Off.glm_wire_str(), None);
        assert!(ReasoningEffortLevel::Low.qwen4_system_header().is_some());

        let reg = ModelRegistry::with_builtin_presets();
        let glm_spec = reg.get("glm53_flash").expect("glm53_flash preset");
        let qwen_spec = reg.get("qwen4_35b_a3b").expect("qwen4_35b_a3b preset");
        let mk_req = |model: &str, text: &str, effort: &str| ConversationRequest {
            id: "w9".to_owned(),
            model: model.to_owned(),
            priority: None,
            messages: vec![json!({"role": "user", "content": text})],
            tools: Vec::new(),
            max_output_tokens: Some(8),
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            seed: None,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: false,
            routed_dp_rank: None,
            stop: Vec::new(),
            reasoning_effort: Some(effort.to_owned()),
            cache_salt: None,
            chat_template_kwargs: None,
            extra: std::collections::BTreeMap::new(),
        };

        let glm_low_err = render_chat_prompt(glm_spec, &mk_req("glm53_flash", "Reply ok.", "low"))
            .expect_err("GLM-5.3-Flash must reject low reasoning_effort");
        assert!(
            glm_low_err.contains("off/low") && glm_low_err.contains("low"),
            "unexpected GLM error for low: {glm_low_err}"
        );
        let glm_off_err = render_chat_prompt(glm_spec, &mk_req("glm53_flash", "Reply ok.", "off"))
            .expect_err("GLM-5.3-Flash must reject off reasoning_effort");
        assert!(
            glm_off_err.contains("off") && glm_off_err.contains("not supported"),
            "unexpected GLM error for off: {glm_off_err}"
        );
        let glm_high = mk_req("glm53_flash", "Reply ok.", "high");
        assert!(render_chat_prompt(glm_spec, &glm_high).is_ok());

        let qwen_low = mk_req("qwen4_35b_a3b", "Reply ok.", "low");
        assert!(render_chat_prompt(qwen_spec, &qwen_low).is_ok());

        // Wave-9 Fix 1: --max-context-tokens clamps /v1/models and /v1/engine/status downward only.
        let cfg_clamped = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            max_context_tokens: Some(131_072),
            ..ServerConfig::default()
        };
        let app_clamped = build_http_app(&cfg_clamped, &reg).expect("build clamped app").router;
        let (st_m, body_m) = send_request(
            app_clamped.clone(),
            Request::get("/v1/models").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st_m, StatusCode::OK);
        let models_json: Value = serde_json::from_str(&body_m).unwrap();
        assert_eq!(models_json["data"][0]["context_length"], 131_072);

        let (st_s, body_s) = send_request(
            app_clamped,
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st_s, StatusCode::OK);
        let status_json: Value = serde_json::from_str(&body_s).unwrap();
        assert_eq!(status_json["max_context_tokens"], 131_072);

        // Passing a value above spec.max_context_tokens must never inflate past spec ceiling.
        let cfg_over = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            dry_run_cpu_only: true,
            enable_demo: true,
            max_context_tokens: Some(9_999_999),
            ..ServerConfig::default()
        };
        let app_over = build_http_app(&cfg_over, &reg).expect("build over app").router;
        let (st_o, body_o) = send_request(
            app_over,
            Request::get("/v1/models").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st_o, StatusCode::OK);
        let over_json: Value = serde_json::from_str(&body_o).unwrap();
        assert_eq!(over_json["data"][0]["context_length"], glm_spec.max_context_tokens);
    }

    #[tokio::test]
    async fn w23_http_steer_and_patch_passthrough_optional() {
        let script = r#"
import json, sys
sys.stdout.write(json.dumps({
    "event": "ready",
    "protocol_version": 2,
    "max_slots": 4,
    "continuous_batching": True,
}) + "\n")
sys.stdout.flush()
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    if msg.get("cmd") == "enqueue":
        rid = msg["req_id"]
        echo = {
            "has_steer": "steer" in msg,
            "steer": msg.get("steer"),
            "has_patch": "patch" in msg,
            "patch": msg.get("patch"),
        }
        sys.stdout.write(json.dumps({"event": "token", "req_id": rid, "tok": 9, "text": json.dumps(echo)}) + "\n")
        sys.stdout.write(json.dumps({"event": "done", "req_id": rid, "finish_reason": "stop"}) + "\n")
        sys.stdout.flush()
    elif msg.get("cmd") == "shutdown":
        break
"#;
        let reg = ModelRegistry::with_builtin_presets();
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: vec!["-u".into(), "-c".into(), script.into()],
            enable_demo: true,
            runner_watchdog_timeout_secs: Some(10),
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &reg).expect("build steer passthrough app");
        let rb = app.runner_bridge.as_ref().unwrap();
        for _ in 0..100 {
            if rb.is_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // 1) Default OpenAI request omits both `steer` and `patch` on the runner wire.
        let (st1, b1) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"model": "glm53_flash", "max_tokens": 8, "messages": [{"role": "user", "content": "plain"}]}).to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st1, StatusCode::OK);
        let v1: Value = serde_json::from_str(&b1).unwrap();
        let e1: Value = serde_json::from_str(v1["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        assert_eq!(e1["has_steer"], false);
        assert_eq!(e1["has_patch"], false);

        // 2) Body `"steer": false` forwards `steer: false` cleanly.
        let (st2, b2) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"model": "glm53_flash", "max_tokens": 8, "steer": false, "messages": [{"role": "user", "content": "no steer"}]}).to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st2, StatusCode::OK);
        let v2: Value = serde_json::from_str(&b2).unwrap();
        let e2: Value = serde_json::from_str(v2["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        assert_eq!(e2["has_steer"], true);
        assert_eq!(e2["steer"], false);
        assert_eq!(e2["has_patch"], false);

        // 3) Optional HTTP headers `x-banz-steer` + `x-banz-patch` forward cleanly.
        let (st3, b3) = send_request(
            app.router.clone(),
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-banz-steer", "false")
                .header("x-banz-patch", "josephur-ablit-v1")
                .body(Body::from(
                    json!({"model": "glm53_flash", "max_tokens": 8, "messages": [{"role": "user", "content": "header steer"}]}).to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(st3, StatusCode::OK);
        let v3: Value = serde_json::from_str(&b3).unwrap();
        let e3: Value = serde_json::from_str(v3["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        assert_eq!(e3["has_steer"], true);
        assert_eq!(e3["steer"], false);
        assert_eq!(e3["has_patch"], true);
        assert_eq!(e3["patch"], "josephur-ablit-v1");

        rb.shutdown();
    }

    #[tokio::test]
    async fn r4_01_http_server_accepts_tp1_b32_b64_and_tp4_c16_c24_without_clamping() {
        let reg = ModelRegistry::with_builtin_presets();

        // 1) Default TP1 preserves burst_max_c == 32 when max_batch is None.
        let tp1_default = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            enable_demo: true,
            apply_env_levers: false,
            ..ServerConfig::default()
        };
        let app_def = build_http_app(&tp1_default, &reg).expect("build TP1 default app");
        assert_eq!(app_def.telemetry.tp_tier_burst_max_c, 32);

        // 2) Explicit TP1 --max-batch 64 unlocks B=64 without clamping.
        let tp1_b64 = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            max_batch: Some(64),
            enable_demo: true,
            apply_env_levers: false,
            ..ServerConfig::default()
        };
        let app_b64 = build_http_app(&tp1_b64, &reg).expect("build TP1 B=64 app");
        assert_eq!(app_b64.telemetry.tp_tier_burst_max_c, 64);

        // 3) Runner args `--max-batch 64` auto-lifts TP1 burst_max_c above 32 while `--max-batch 16` preserves default 32.
        assert_eq!(
            infer_runner_max_batch(&["--max-batch".into(), "64".into()]),
            Some(64)
        );
        assert_eq!(
            infer_runner_max_batch(&["--max-seqs=24".into()]),
            Some(24)
        );
        let tp1_runner_64 = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            backend: BackendMode::Ffi,
            runner_args: vec!["--max-batch".into(), "64".into()],
            enable_demo: true,
            apply_env_levers: false,
            ..ServerConfig::default()
        };
        let app_r64 = build_http_app(&tp1_runner_64, &reg).expect("build TP1 runner_args B=64");
        assert_eq!(app_r64.telemetry.tp_tier_burst_max_c, 64);

        // 4) GLM-5.3 TP4 C=16 & C=24 validate cleanly.
        for c in [16usize, 24] {
            let tp4_cfg = ServerConfig {
                model_id: "glm53_flash".into(),
                world_size: 4,
                max_batch: Some(c),
                enable_demo: true,
                apply_env_levers: false,
                ..ServerConfig::default()
            };
            let app_tp4 = build_http_app(&tp4_cfg, &reg).expect("build TP4 C=16/24 app");
            assert_eq!(app_tp4.telemetry.tp_tier_burst_max_c, c);
        }

        // 5) Out-of-range max_batch=65 fails closed.
        let tp1_bad = ServerConfig {
            model_id: "qwen4_35b_a3b".into(),
            world_size: 1,
            max_batch: Some(65),
            enable_demo: true,
            apply_env_levers: false,
            ..ServerConfig::default()
        };
        assert!(build_http_app(&tp1_bad, &reg).is_err());
    }

    #[tokio::test]
    async fn nvme_l2_store_wired_through_server_config_spill_reload_and_metrics() {
        use crate::host_kv_offload::{HostKvCacheKey, compute_model_topology_fingerprint};
        use crate::{KV_GRAIN_TOKENS, PrefixDigest128};

        struct ScopedNvmeDir(std::path::PathBuf);
        impl Drop for ScopedNvmeDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let reg = ModelRegistry::with_builtin_presets();

        // 1) Default ServerConfig (nvme_l2_store = None): zero behavior change, no nvme_l2 metrics.
        let cfg_off = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            enable_demo: true,
            apply_env_levers: false,
            ..ServerConfig::default()
        };
        assert!(cfg_off.nvme_l2_store.is_none());
        let app_off = build_http_app(&cfg_off, &reg).expect("build app without nvme_l2");
        let (mst_off, mbody_off) = send_request(
            app_off.router.clone(),
            Request::get("/metrics").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(mst_off, StatusCode::OK);
        assert!(!mbody_off.contains("banz_nvme_l2_hits_total"));
        let (sst_off, sbody_off) = send_request(
            app_off.router.clone(),
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(sst_off, StatusCode::OK);
        let sv_off: Value = serde_json::from_str(&sbody_off).unwrap();
        assert!(sv_off.get("nvme_l2").is_none());

        // 2) Active NvmePrefixL2Store passed via ServerConfig: spill -> reload -> corrupt reject -> /metrics!
        let base_tmp = std::env::var_os("BANZ_TEST_TMP_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir_path = base_tmp.join(format!("banz_http_nvme_l2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_path);
        let _scoped_dir = ScopedNvmeDir(dir_path.clone());

        let fp = compute_model_topology_fingerprint("glm53_flash", "tp4_rank0", "mla");
        let store = Arc::new(
            NvmePrefixL2Store::open(&dir_path, fp, 64 * 1024).expect("open nvme l2 store"),
        );

        let cfg_on = ServerConfig {
            model_id: "glm53_flash".into(),
            world_size: 4,
            enable_demo: true,
            apply_env_levers: false,
            nvme_l2_store: Some(Arc::clone(&store)),
            ..ServerConfig::default()
        };
        let app_on = build_http_app(&cfg_on, &reg).expect("build app with nvme_l2");
        assert!(app_on.telemetry.host_kv_offload.has_nvme_l2());

        let tokens: Vec<u32> = (100..100 + KV_GRAIN_TOKENS as u32).collect();
        let payload: Vec<u8> = (0..1024usize).map(|i| ((i * 31) ^ 0xA5) as u8).collect();
        let digest = PrefixDigest128 {
            lo: 0xfeed_face,
            hi: 0x1234_5678,
        };
        let key = HostKvCacheKey::new("glm53_flash", digest);

        // Spill directly through the wired HostKvOffloadCache -> NVMe L2 store.
        let spill_out = app_on
            .telemetry
            .host_kv_offload
            .spill_block_bytes(key.clone(), tokens.clone(), payload.clone())
            .expect("spill block to nvme l2");
        assert!(spill_out.stored);

        // Reload and verify bit-exact payload.
        let reloaded = app_on
            .telemetry
            .host_kv_offload
            .restore_block_bytes(&key, &tokens)
            .expect("reload block from nvme l2");
        assert_eq!(reloaded, payload);

        // Corrupt on-disk payload and verify integrity check fails closed.
        let bzkv_path = dir_path.join(format!("{:016x}_{:016x}.bzkv", digest.hi, digest.lo));
        let mut disk_bytes = std::fs::read(&bzkv_path).expect("read .bzkv");
        let tail = disk_bytes.len() - 1;
        disk_bytes[tail] ^= 0xFF;
        std::fs::write(&bzkv_path, &disk_bytes).expect("write corrupted .bzkv");
        assert!(
            app_on
                .telemetry
                .host_kv_offload
                .restore_block_bytes(&key, &tokens)
                .is_none()
        );

        // Publish updated Prometheus snapshot and verify all nvme_l2_* counters and /v1/engine/status + /health.
        let _ = app_on
            .metrics
            .publish(vec![app_on.telemetry.encode_prometheus_snapshot()]);

        let (mst_on, mbody_on) = send_request(
            app_on.router.clone(),
            Request::get("/metrics").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(mst_on, StatusCode::OK);
        assert!(mbody_on.contains("banz_nvme_l2_hits_total"));
        assert!(mbody_on.contains("banz_nvme_l2_misses_total"));
        assert!(mbody_on.contains("banz_nvme_l2_writes_total"));
        assert!(mbody_on.contains("banz_nvme_l2_bytes"));
        assert!(mbody_on.contains("banz_nvme_l2_corrupt_rejections_total"));

        let (sst_on, sbody_on) = send_request(
            app_on.router.clone(),
            Request::get("/v1/engine/status").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(sst_on, StatusCode::OK);
        let sv_on: Value = serde_json::from_str(&sbody_on).unwrap();
        assert_eq!(sv_on["nvme_l2"]["enabled"], true);
        assert_eq!(sv_on["nvme_l2"]["writes"], 1);
        assert_eq!(sv_on["nvme_l2"]["hits"], 1);
        assert_eq!(sv_on["nvme_l2"]["misses"], 1);
        assert_eq!(sv_on["nvme_l2"]["corrupt_rejections"], 1);

        let (hst_on, hbody_on) = send_request(
            app_on.router.clone(),
            Request::get("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(hst_on, StatusCode::OK);
        let hv_on: Value = serde_json::from_str(&hbody_on).unwrap();
        assert_eq!(hv_on["nvme_l2"]["enabled"], true);
    }

    #[test]
    fn prefix_tok_cache_bit_exact_across_bpe_merges_utf8_and_warm_8k_prompts() {
        // Real HF BPE tokenizer with cross-boundary merges ("foo"+"bar"->"foobar", "alpha"+"beta"->"alphabeta").
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        for b in 32u8..=126u8 {
            let s = (b as char).to_string();
            vocab.insert(s, json!(next_id));
            next_id += 1;
        }
        vocab.insert("\n".to_owned(), json!(next_id));
        next_id += 1;
        for piece in [
            "fo", "foo", "ba", "bar", "baz", "foobar", "al", "alp", "alph", "alpha", "be", "bet",
            "beta", "alphabeta", "line", "prompt", "warm", "suffix", "token", "cache",
        ] {
            vocab.insert(piece.to_owned(), json!(next_id));
            next_id += 1;
        }
        let mut added = Vec::new();
        for sp in ["<|bos|>", "<|User|>", "<|Assistant|>", "<|eos|>"] {
            added.push(json!({
                "id": next_id,
                "content": sp,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
            next_id += 1;
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": " ",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": true,
                "vocab": vocab,
                "merges": [
                    ["f", "o"], ["fo", "o"], ["b", "a"], ["ba", "r"], ["ba", "z"],
                    ["foo", "bar"],
                    ["a", "l"], ["al", "p"], ["alp", "h"], ["alph", "a"],
                    ["b", "e"], ["be", "t"], ["bet", "a"], ["alpha", "beta"]
                ]
            }
        });
        let raw = tok_json.to_string();
        let cached = PromptTokenizer::from_json_bytes(raw.as_bytes(), "<bpe-cached>")
            .expect("cached bpe")
            .with_prefix_tok_cache(true);
        let uncached = PromptTokenizer::from_json_bytes(raw.as_bytes(), "<bpe-uncached>")
            .expect("uncached bpe")
            .with_prefix_tok_cache(false);

        // Build an ~8K-token warm shared prefix (>12 KB of lines) + short varying suffixes.
        let mut shared = String::with_capacity(20_000);
        for i in 0..320usize {
            shared.push_str(&format!(
                "line {i:04}: alpha beta prompt cache warm token foo baz\n"
            ));
        }
        let cases = [
            // Cold seed
            format!("{shared}tail foo bar alpha beta 1111"),
            // Exact repeat
            format!("{shared}tail foo bar alpha beta 1111"),
            // Cross-boundary BPE merge right at divergence ("foo" + "bar" vs "foo" + " baz")
            format!("{shared}tail foo baz alpha beta 2222"),
            // Different merge ("alpha"+"beta" -> "alphabeta")
            format!("{shared}tail foobar alphabeta 3333"),
            // Multi-byte UTF-8 near divergence boundary
            format!("{shared}tail \u{2500}\u{1F680} \u{4E2D}\u{6587} foo bar 4444"),
            // Shorter prompt strictly prefixing the cached entry
            shared[..shared.len() - 48].to_owned(),
            // Literal special token spelling inside user text (must encode identically via ordinary tokenizer)
            format!("{shared}literal <|User|> and <|Assistant|> foo bar 5555"),
        ];

        for (idx, text) in cases.iter().enumerate() {
            let got = cached.encode(text).expect("cached encode");
            let expected = uncached.encode(text).expect("uncached encode");
            assert_eq!(
                got, expected,
                "case {idx}: prefix tokenization cache MUST be 100% bit-exact vs full encode"
            );
        }

        // Verify multi-turn structured Prompt span offsets stay 100% identical across 5 turns.
        let mut mt_prompt = Prompt::new();
        mt_prompt.special("<|bos|>").text(&shared);
        for turn in 0..5usize {
            mt_prompt
                .special("<|User|>")
                .text(format!("turn {turn} question foo bar alpha beta\n"))
                .special("<|Assistant|>")
                .text(format!("turn {turn} reply foo baz alphabeta\n"));
            let (ids_c, offs_c) = cached
                .encode_prompt_with_span_offsets(&mt_prompt)
                .expect("cached multi-turn");
            let (ids_u, offs_u) = uncached
                .encode_prompt_with_span_offsets(&mt_prompt)
                .expect("uncached multi-turn");
            assert_eq!(ids_c, ids_u, "multi-turn {turn} token IDs must match");
            assert_eq!(offs_c, offs_u, "multi-turn {turn} span offsets must match");
        }

        let st = cached.prefix_tok_cache_stats().expect("stats present");
        assert!(
            st.exact_hits >= 5,
            "expected exact hits from repeat + multi-turn spans, got {st:?}"
        );
        assert!(
            st.prefix_hits >= 4,
            "expected partial-prefix hits on warm suffix variants, got {st:?}"
        );
        assert!(
            st.saved_input_bytes > (shared.len() as u64) * 5,
            "expected significant saved input bytes, got {st:?}"
        );
        assert!(uncached.prefix_tok_cache_stats().is_none());
    }
}
