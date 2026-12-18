//! Declarative Model Registry & Hardware Contract Validator for Banz F1 Engine.
//!
//! Describes Autoregressive, Speculative (`MTP`, `DSpine`, `DFlash2`, `DSpark`, `DFly2`),
//! **Engram** conditional-memory (`DeepSeek-V4 Engram`, `Qwen Engram`), and
//! **Block-Diffusion** (`Diffusion Gemma` / `LLaDA` / `Mercury`) model architectures
//! via clean JSON-serializable specs, validating all Gaudi 2 TP1/TP2/TP4/TP8 invariants
//! before engine initialization.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::CANONICAL_BLOCK_TOKENS;
use crate::ffi::GeEngineConfig;

/// Valid Gaudi 2 tensor-parallel world sizes supported by Banz F1 Engine.
pub const VALID_TP_SIZES: [u32; 4] = [1, 2, 4, 8];

/// Valid Block-Diffusion block sizes aligning directly to Gaudi 2 MME `R=16..128` shapes
/// and dividing `CANONICAL_BLOCK_TOKENS` (128) cleanly.
pub const VALID_DIFFUSION_BLOCK_SIZES: [usize; 4] = [16, 32, 64, 128];

/// Intel Gaudi 2 HBM2e capacity per card (96 GiB).
pub const GAUDI2_HBM_BYTES_PER_CARD: u64 = 96 * 1024 * 1024 * 1024;

/// Default per-card HBM headroom reserved for activations, Host-ECB rings, workspace, and
/// recurrent state slabs when sizing resident INT4 KV blocks (`P1-24`).
pub const DEFAULT_HBM_ACTIVATION_MARGIN_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Conservative fallback `kv_hbm_blocks` used only when estimated weights leave no headroom.
pub const FALLBACK_KV_HBM_BLOCKS: u32 = 256;

/// Canonical embedded `schema_version: 1` JSON specs (`models/*.json`) — single source of truth (`P0-7`).
pub const BUILTIN_GLM53_FLASH_JSON: &str = include_str!("../../models/glm53_flash.json");
pub const BUILTIN_QWEN4_35B_A3B_JSON: &str = include_str!("../../models/qwen4_35b_a3b.json");
pub const BUILTIN_DEEPSEEK_V4_ENGRAM_JSON: &str =
    include_str!("../../models/deepseek_v4_engram.json");
pub const BUILTIN_MINIMAX_M3_JSON: &str = include_str!("../../models/minimax_m3.json");
pub const BUILTIN_QWEN_ENGRAM_JSON: &str = include_str!("../../models/qwen_engram.json");
pub const BUILTIN_DIFFUSION_GEMMA_JSON: &str = include_str!("../../models/diffusion_gemma.json");
pub const BUILTIN_ERNIE55_FLASH_JSON: &str = include_str!("../../models/ernie55_flash.json");
pub const BUILTIN_MIMO_V26_FLASH_JSON: &str = include_str!("../../models/mimo_v26_flash.json");

/// Normalizes any model ID into its single canonical underscore form (`-` -> `_`, plus canonical
/// short names for versioned shipped models) so hyphenated and underscored spellings ALWAYS
/// resolve to the exact same [`ModelSpec`] (`P0-7`).
pub fn canonical_model_id(raw: &str) -> String {
    let norm = raw.trim().replace('-', "_");
    match norm.as_str() {
        "glm_5.3_flash" => "glm53_flash".to_string(),
        "ernie_5.5_flash" => "ernie55_flash".to_string(),
        "mimo_v2.6_flash" => "mimo_v26_flash".to_string(),
        _ => norm,
    }
}

/// Old model names a server keeps accepting after a switchover: (old name, served model id).
pub const SERVED_NAME_ALIASES: &[(&str, &str)] = &[("glm53_flash", "deepseek_v4.1_flash_1214")];

/// Request names accepted besides `served_model_id` (a plain TP4 serve with no router alias).
pub fn served_name_aliases(served_model_id: &str) -> Vec<String> {
    let served = canonical_model_id(served_model_id);
    SERVED_NAME_ALIASES
        .iter()
        .filter(|(_, target)| canonical_model_id(target) == served)
        .map(|(alias, _)| (*alias).to_owned())
        .collect()
}

/// Sparse-attention indexer metadata preserved from `dimensions.attention.sparse_indexer` (`P1-24`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseIndexerConfig {
    pub kind: String,
    pub num_heads: u32,
    #[serde(default)]
    pub num_kv_heads: Option<u32>,
    pub head_dim: u32,
    #[serde(default)]
    pub topk_tokens: Option<u32>,
    #[serde(default)]
    pub topk_blocks: Option<u32>,
    #[serde(default)]
    pub block_size: Option<u32>,
    #[serde(default)]
    pub kpool: Option<u32>,
    #[serde(default)]
    pub score_type: Option<String>,
}

/// Optional speculation capability advertised in a model's JSON spec even while Phase 1
/// defaults `decode_loop` to [`DecodeLoopMode::Autoregressive`] until drafter weights are armed (`P1-20`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclaredSpeculation {
    pub native_mtp_layers: u32,
    pub supported_drafters: Vec<String>,
    #[serde(default)]
    pub max_target_k: Option<u32>,
}

/// Attention kernel family for a model spec.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AttentionKind {
    Mha,
    Gqa,
    /// Grouped-query attention paired with a sparse token/block indexer (e.g., Qwen4, MiniMax-M3).
    SparseGqa {
        #[serde(default)]
        indexer: Option<SparseIndexerConfig>,
        #[serde(default)]
        output_gate: bool,
    },
    Mla {
        kv_lora_rank: u32,
        qk_rope_head_dim: u32,
        #[serde(default)]
        sparse_indexer_topk: Option<u32>,
    },
    /// Bidirectional attention inside the active denoising block with causal prefix KV.
    BlockBidirectionalGqa,
}

/// Recurrent / linear-attention hybrid block family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecurrentKind {
    None,
    /// Kimi Delta Attention / hybrid linear recurrence (e.g., GLM-5.3 Flash).
    Kda {
        num_heads: u32,
        head_dim: u32,
        recurrent_layers: u32,
    },
    /// Gated DeltaNet with short Conv1d (e.g., Qwen4 / Qwen3.5 / Qwen Engram).
    Gdn {
        num_heads: u32,
        /// Distinct key-head count (e.g., `16` vs `32` value heads on Qwen4-35B-A3B, `P0-13`/`P1-24`).
        #[serde(default)]
        num_key_heads: u32,
        head_dim: u32,
        /// Value head dimension (defaults to `head_dim` when omitted in JSON).
        #[serde(default)]
        value_head_dim: u32,
        conv_kernel: u32,
        recurrent_layers: u32,
    },
    /// Lightning / linear attention hybrid (e.g., MiniMax-M3).
    LightningLinear {
        num_heads: u32,
        head_dim: u32,
        recurrent_layers: u32,
    },
}

/// Feed-forward / Mixture-of-Experts architecture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FfnKind {
    Dense {
        intermediate_size: u32,
    },
    Moe {
        num_experts: u32,
        top_k: u32,
        expert_intermediate_size: u32,
        shared_experts: u32,
        #[serde(default)]
        use_mhc: bool,
    },
}

/// Speculative drafter slot matching `GeDrafterKind` in `engine/include/banz/c_abi.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrafterKind {
    None,
    Mtp,
    DSpine,
    DFlash2,
    DSpark,
    DFly2,
    PromptLookup,
}

impl DrafterKind {
    pub const fn to_c_abi(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Mtp => 1,
            Self::DSpine => 2,
            Self::DFlash2 => 3,
            Self::DSpark => 4,
            Self::DFly2 => 5,
            Self::PromptLookup => 6,
        }
    }

    pub const fn is_wide_spec(self) -> bool {
        matches!(self, Self::DSpine | Self::DFlash2 | Self::DSpark | Self::DFly2)
    }
}

/// KV cache quantization contract matching `GeKvQuantMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvQuantKind {
    Int4SymmetricGroup32,
    TurboQuantFwht,
}

impl KvQuantKind {
    pub const fn to_c_abi(self) -> u32 {
        match self {
            Self::Int4SymmetricGroup32 => 0,
            Self::TurboQuantFwht => 1,
        }
    }
}

/// Decode control-loop execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum DecodeLoopMode {
    Autoregressive,
    Speculative {
        drafter: DrafterKind,
        max_draft_k: u32,
    },
    BlockDiffusion,
}

/// Remasking / unmasking schedule curve for Block-Diffusion LLMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemaskSchedule {
    Cosine,
    Linear,
}

fn default_engram_storage_dtype() -> String {
    "BF16".to_string()
}

/// Host-RAM conditional memory (Engram / Qwen4 PLE) table configuration.
///
/// Engram tables live in pinned host RAM and are prefetched per-layer via Direct-SCAL
/// async PDMA (`SCAL_PDMA_TX_DATA_GROUP`) while layer `L-1` executes on MME+TPC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngramConfig {
    /// Strictly ascending transformer layer indices that consume Engram conditional memory.
    pub engram_layers: Vec<u32>,
    /// Number of hash buckets (rows) per head table.
    pub table_rows: usize,
    /// Number of independent hash heads per Engram layer.
    pub num_heads: usize,
    /// Vector dimension per head (must be 16-element aligned for Gaudi 2 DMA/TPC).
    pub head_dim: usize,
    /// N-gram window orders hashed per token (subset of `{2, 3, 4}`).
    pub ngram_orders: Vec<usize>,
    /// Per-head odd prime multipliers for deterministic multi-head rolling hashing.
    pub head_primes: Vec<u64>,
    /// Element storage width in bytes (`2` for BF16, `1` for FP8/INT8).
    pub element_bytes: usize,
    /// Upper bound on total host-RAM footprint across all Engram layers.
    pub max_host_ram_bytes: u64,
    /// Canonical host-DDR storage dtype string (`"BF16"`, `"F8_E4M3"`, `"F8_E4M3_E8M0"`, `P1-24`).
    #[serde(default = "default_engram_storage_dtype")]
    pub storage_dtype: String,
    /// Scalar dequantization scale (`weight_scale_bf16_f32` in Qwen4 PLE JSON, `P0-12`/`P1-24`).
    #[serde(default)]
    pub weight_scale: Option<f32>,
    /// Total `(ngram_order, head)` hash columns (e.g., `16` for Qwen4 PLE, `24` for DeepSeek-V4).
    #[serde(default)]
    pub hash_cols: Option<usize>,
    /// Number of split checkpoint shard parts (e.g., `128` for Qwen4 PLE).
    #[serde(default)]
    pub split_ngram_parts: Option<usize>,
    /// Rows per checkpoint shard part (e.g., `1_250_028` for Qwen4 PLE).
    #[serde(default)]
    pub rows_per_shard: Option<usize>,
    /// Base vocabulary threshold from which consecutive prime head sizes start (e.g., `10_000_000`).
    #[serde(default)]
    pub ngram_vocab_size_base: Option<usize>,
    /// Packed byte stride per row in `engram_host_table.bin` (e.g., `128` or `264`).
    #[serde(default)]
    pub packed_row_bytes: Option<usize>,
}

impl EngramConfig {
    /// Computes total host-RAM bytes required across all Engram layers with overflow checking.
    pub fn total_table_bytes(&self) -> Option<u64> {
        let row_bytes = (self.head_dim as u64).checked_mul(self.element_bytes as u64)?;
        let head_bytes = (self.table_rows as u64).checked_mul(row_bytes)?;
        let layer_bytes = (self.num_heads as u64).checked_mul(head_bytes)?;
        (self.engram_layers.len() as u64).checked_mul(layer_bytes)
    }
}

/// Block-Diffusion LLM configuration (Diffusion Gemma / LLaDA / Mercury).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffusionConfig {
    /// Active denoising block width `B_diff` in `{16, 32, 64, 128}`.
    pub block_size: usize,
    /// Token ID representing a masked (uncommitted) slot inside the active block.
    pub mask_token_id: u32,
    /// Optional EOS token ID triggering graceful stop after atomic block commit.
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    /// Optional list of EOS token IDs (e.g. Gemma `[1, 106]`).
    #[serde(default)]
    pub eos_token_ids: Vec<u32>,
    /// Maximum iterative denoising steps per block (`1..=block_size`).
    pub max_denoise_steps: usize,
    /// Confidence threshold in `(0.0, 1.0]` above which masked positions unmask immediately.
    pub confidence_threshold: f32,
    /// Remasking / scheduled unmasking curve (`cosine` or `linear`).
    pub schedule: RemaskSchedule,
    /// Guaranteed minimum newly unmasked tokens per step (`>= 1`).
    pub min_unmask_per_step: usize,
    /// Whether intra-block attention is bidirectional over `[prefix_kv_len .. prefix_kv_len + B_diff]`.
    pub bidirectional_intra_block: bool,
}

impl DiffusionConfig {
    /// Returns true if `tok` matches either `eos_token_id` or any entry in `eos_token_ids`.
    pub fn is_eos_token(&self, tok: u32) -> bool {
        self.eos_token_id == Some(tok) || self.eos_token_ids.contains(&tok)
    }

    /// Returns all unique EOS token IDs configured on this diffusion spec.
    pub fn all_eos_token_ids(&self) -> Vec<u32> {
        let mut out = Vec::new();
        if let Some(eos) = self.eos_token_id {
            out.push(eos);
        }
        for &id in &self.eos_token_ids {
            if !out.contains(&id) {
                out.push(id);
            }
        }
        out
    }
}

/// Sharding, KV-cache, and hardware execution policy on Gaudi 2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardingPolicy {
    /// Allowed tensor-parallel degrees (subset of `{1, 2, 4, 8}`).
    pub supported_tp: Vec<u32>,
    /// Mandatory TP8 `lane_or` KV ownership rule (prevents 47% silent zeroing defect).
    pub tp8_lane_or_kv: bool,
    /// Enable CP2/CP4/CP8 context-parallel macro-chunk prefill on long contexts.
    pub enable_cp_prefill: bool,
    /// Enable Depth-2 double-buffered async Host-ECB execution pipeline.
    pub enable_async_depth2: bool,
    /// Enable HeadStart/PaPaSpec 2-lane DirectWave draft+verify overlap.
    pub enable_direct_wave_spec_overlap: bool,
    /// Paged KV cache quantization mode.
    pub kv_quant: KvQuantKind,
    /// Canonical KV block width in tokens (must be 128 for Gaudi 2 radix cache).
    pub kv_block_tokens: u32,
    /// Quantization group size (`32` or `64`).
    pub kv_group_size: u32,
}

/// Complete declarative specification for a model family served by Banz F1 Engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_id: String,
    pub family: String,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_attention_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub kv_dim_per_token: u32,
    pub max_context_tokens: u32,
    /// Canonical end-of-sequence token IDs from `architecture.eos_token_ids` for ALL models (`P0-8`).
    #[serde(default)]
    pub eos_token_ids: Vec<u32>,
    /// Optional explicit pad token ID from `architecture.pad_token_id`.
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    /// HuggingFace reference `model_type` (from `hf_reference.model_type`) used for chat templates (`P0-6`).
    #[serde(default)]
    pub hf_model_type: Option<String>,
    /// Checkpoint quantization hint from `hf_reference.quantization` (used for HBM weight estimation).
    #[serde(default)]
    pub quantization: Option<String>,
    /// Number of KV-bearing attention layers (`layer_schedule.attention_layers.len()`).
    #[serde(default)]
    pub attention_layers_count: Option<u32>,
    /// Number of MoE FFN layers (`layer_schedule.ffn_moe_layers.len()`).
    #[serde(default)]
    pub ffn_moe_layers_count: Option<u32>,
    pub attention: AttentionKind,
    pub recurrent: RecurrentKind,
    pub ffn: FfnKind,
    pub decode_loop: DecodeLoopMode,
    /// Declared speculation metadata from JSON even when `decode_loop` defaults to `Autoregressive` (`P1-20`).
    #[serde(default)]
    pub declared_speculation: Option<DeclaredSpeculation>,
    #[serde(default)]
    pub engram: Option<EngramConfig>,
    #[serde(default)]
    pub diffusion: Option<DiffusionConfig>,
    pub sharding: ShardingPolicy,
}

/// Validation or parsing error for a `ModelSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSpecError {
    JsonParse(String),
    InvalidWorldSize(u32),
    UnsupportedWorldSize {
        model_id: String,
        world_size: u32,
        supported: Vec<u32>,
    },
    NotDivisible {
        field: &'static str,
        value: u32,
        divisor: u32,
    },
    Tp8RequiresLaneOrKv {
        model_id: String,
    },
    InvalidKvConfig(String),
    InvalidEngramConfig(String),
    InvalidDiffusionConfig(String),
    InvalidRank {
        rank: u32,
        world_size: u32,
    },
}

impl fmt::Display for ModelSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::JsonParse(msg) => write!(f, "failed to parse model spec JSON: {msg}"),
            Self::InvalidWorldSize(ws) => {
                write!(f, "invalid TP world_size={ws}; must be one of 1, 2, 4, 8")
            }
            Self::UnsupportedWorldSize {
                model_id,
                world_size,
                supported,
            } => write!(
                f,
                "model {model_id:?} does not support TP{world_size} (supported: {supported:?})"
            ),
            Self::NotDivisible {
                field,
                value,
                divisor,
            } => write!(
                f,
                "model field {field}={value} is not divisible by {divisor}"
            ),
            Self::Tp8RequiresLaneOrKv { model_id } => write!(
                f,
                "model {model_id:?} targets TP8 but sharding.tp8_lane_or_kv is false (mandatory lane_or KV rule)"
            ),
            Self::InvalidKvConfig(msg) => write!(f, "invalid KV cache config: {msg}"),
            Self::InvalidEngramConfig(msg) => write!(f, "invalid Engram config: {msg}"),
            Self::InvalidDiffusionConfig(msg) => write!(f, "invalid Diffusion config: {msg}"),
            Self::InvalidRank { rank, world_size } => {
                write!(f, "invalid rank={rank} for world_size={world_size}")
            }
        }
    }
}

impl std::error::Error for ModelSpecError {}

const DEFAULT_ENGRAM_HEAD_PRIMES: [u64; 16] = [
    1_000_003, 1_000_033, 1_000_037, 1_000_039, 1_000_081, 1_000_099, 1_000_117, 1_000_121,
    1_000_133, 1_000_151, 1_000_159, 1_000_171, 1_000_183, 1_000_187, 1_000_193, 1_000_199,
];

impl ModelSpec {
    /// Parses a declarative JSON specification into a `ModelSpec`.
    /// Supports BOTH canonical `schema_version: 1` (`models/*.json`) AND flat `ModelSpec` JSON.
    pub fn from_json_str(json: &str) -> Result<Self, ModelSpecError> {
        let val: serde_json::Value =
            serde_json::from_str(json).map_err(|e| ModelSpecError::JsonParse(e.to_string()))?;
        if val.get("schema_version").is_some() {
            Self::from_schema_v1_value(&val)
        } else {
            let mut spec: Self =
                serde_json::from_value(val).map_err(|e| ModelSpecError::JsonParse(e.to_string()))?;
            spec.model_id = canonical_model_id(&spec.model_id);
            Ok(spec)
        }
    }

    /// Explicitly arms speculative decoding (e.g., once native MTP weights are verified on disk).
    pub fn with_armed_speculation(mut self, drafter: DrafterKind, max_draft_k: u32) -> Self {
        if drafter == DrafterKind::None || max_draft_k == 0 {
            self.decode_loop = DecodeLoopMode::Autoregressive;
            self.sharding.enable_direct_wave_spec_overlap = false;
        } else {
            self.decode_loop = DecodeLoopMode::Speculative {
                drafter,
                max_draft_k,
            };
            self.sharding.enable_direct_wave_spec_overlap = true;
        }
        self
    }

    fn from_schema_v1_value(root: &serde_json::Value) -> Result<Self, ModelSpecError> {
        use serde_json::Value;

        let err = |msg: &str| ModelSpecError::JsonParse(msg.to_string());
        let schema_v = root
            .get("schema_version")
            .and_then(Value::as_u64)
            .ok_or_else(|| err("schema_version must be integer"))?;
        if schema_v != 1 {
            return Err(ModelSpecError::JsonParse(format!(
                "unsupported schema_version={schema_v}; expected 1"
            )));
        }

        let raw_model_id = root
            .get("model_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| err("missing model_id"))?;
        let model_id = canonical_model_id(raw_model_id);
        let family = root
            .get("family")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let hf_ref = root.get("hf_reference");
        let hf_model_type = hf_ref
            .and_then(|h| h.get("model_type"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let quantization = hf_ref
            .and_then(|h| h.get("quantization"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        let arch = root.get("architecture").ok_or_else(|| err("missing architecture"))?;
        let req_u32 = |obj: &Value, key: &str| -> Result<u32, ModelSpecError> {
            obj.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| ModelSpecError::JsonParse(format!("missing or invalid u32 '{key}'")))
        };
        let opt_u32 = |obj: &Value, key: &str, def: u32| -> u32 {
            obj.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(def)
        };

        let hidden_size = req_u32(arch, "hidden_size")?;
        let num_layers = req_u32(arch, "num_hidden_layers")?;
        let vocab_size = req_u32(arch, "vocab_size")?;
        let max_context_tokens = req_u32(arch, "max_position_embeddings")?;
        let arch_eos: Vec<u32> = arch
            .get("eos_token_ids")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()))
                    .collect()
            })
            .unwrap_or_default();
        let pad_token_id = arch
            .get("pad_token_id")
            .and_then(Value::as_u64)
            .and_then(|x| u32::try_from(x).ok());

        let dims = root.get("dimensions").ok_or_else(|| err("missing dimensions"))?;
        let attn = dims.get("attention").ok_or_else(|| err("missing dimensions.attention"))?;
        let attn_kind_str = attn.get("kind").and_then(Value::as_str).unwrap_or("Causal");
        let num_attention_heads = req_u32(attn, "num_attention_heads")?;
        let num_kv_heads = req_u32(attn, "num_key_value_heads")?;
        let kv_lora_rank = opt_u32(attn, "kv_lora_rank", 0);
        let qk_rope_head_dim = opt_u32(attn, "qk_rope_head_dim", 0);
        let raw_head_dim = opt_u32(attn, "head_dim", 0);
        let head_dim = if raw_head_dim > 0 {
            raw_head_dim
        } else {
            let v_hd = opt_u32(attn, "v_head_dim", 0);
            let qk_nope = opt_u32(attn, "qk_nope_head_dim", 0);
            if v_hd > 0 {
                v_hd
            } else if qk_nope > 0 {
                qk_nope
            } else {
                hidden_size / num_attention_heads.max(1)
            }
        };

        let sparse_indexer_obj = attn
            .get("sparse_indexer")
            .filter(|si| si.get("enabled").and_then(Value::as_bool).unwrap_or(false));
        let sparse_topk = sparse_indexer_obj
            .and_then(|si| si.get("topk_tokens").and_then(Value::as_u64))
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0);
        let sparse_indexer = sparse_indexer_obj.map(|si| SparseIndexerConfig {
            kind: si
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            num_heads: opt_u32(si, "num_heads", 0),
            num_kv_heads: si
                .get("num_kv_heads")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()),
            head_dim: opt_u32(si, "head_dim", 0),
            topk_tokens: sparse_topk,
            topk_blocks: si
                .get("topk_blocks")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()),
            block_size: si
                .get("block_size")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()),
            kpool: si
                .get("kpool")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()),
            score_type: si
                .get("score_type")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
        });
        let output_gate = attn
            .get("attention_output_gate")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let is_mla = kv_lora_rank > 0 || matches!(attn_kind_str, "MLA" | "MLA_DSA");
        let attention = if is_mla {
            AttentionKind::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
                sparse_indexer_topk: sparse_topk,
            }
        } else if attn_kind_str == "BlockDiffusion" {
            AttentionKind::BlockBidirectionalGqa
        } else if attn_kind_str == "SparseGQA" || sparse_indexer.is_some() {
            AttentionKind::SparseGqa {
                indexer: sparse_indexer,
                output_gate,
            }
        } else if num_kv_heads == num_attention_heads {
            AttentionKind::Mha
        } else {
            AttentionKind::Gqa
        };

        let kv_dim_per_token = if is_mla {
            kv_lora_rank.saturating_add(qk_rope_head_dim)
        } else {
            num_kv_heads.saturating_mul(head_dim).saturating_mul(2)
        };

        let sched = root.get("layer_schedule");
        let sched_attn_layers = sched
            .and_then(|s| s.get("attention_layers"))
            .and_then(Value::as_array)
            .map(|a| a.len() as u32);
        let sched_moe_layers = sched
            .and_then(|s| s.get("ffn_moe_layers"))
            .and_then(Value::as_array)
            .map(|a| a.len() as u32);
        let sched_rec_layers = sched
            .and_then(|s| s.get("recurrent_layers"))
            .and_then(Value::as_array)
            .map_or(0u32, |a| a.len() as u32);

        let recurrent = if let Some(rec) = dims.get("recurrent")
            && rec.get("enabled").and_then(Value::as_bool).unwrap_or(false)
        {
            let r_heads = opt_u32(rec, "num_heads", num_attention_heads);
            let r_key_heads = opt_u32(rec, "num_key_heads", r_heads);
            let r_hd = opt_u32(rec, "head_dim", 128);
            let r_val_hd = opt_u32(rec, "value_head_dim", r_hd);
            let r_conv = opt_u32(rec, "short_conv_kernel_size", 4);
            let r_layers = if sched_rec_layers > 0 {
                sched_rec_layers
            } else {
                num_layers
            };
            match rec.get("kind").and_then(Value::as_str).unwrap_or("KDA") {
                "KDA" => RecurrentKind::Kda {
                    num_heads: r_heads,
                    head_dim: r_hd,
                    recurrent_layers: r_layers,
                },
                "GDN" => RecurrentKind::Gdn {
                    num_heads: r_heads,
                    num_key_heads: r_key_heads,
                    head_dim: r_hd,
                    value_head_dim: r_val_hd,
                    conv_kernel: r_conv,
                    recurrent_layers: r_layers,
                },
                _ => RecurrentKind::LightningLinear {
                    num_heads: r_heads,
                    head_dim: r_hd,
                    recurrent_layers: r_layers,
                },
            }
        } else {
            RecurrentKind::None
        };

        let ffn_obj = dims.get("ffn").ok_or_else(|| err("missing dimensions.ffn"))?;
        let use_mhc = dims
            .get("residual")
            .and_then(|r| r.get("kind"))
            .and_then(Value::as_str)
            .is_some_and(|k| k == "mHC");
        let ffn = if let Some(moe) = ffn_obj.get("moe")
            && moe.get("enabled").and_then(Value::as_bool).unwrap_or(false)
        {
            FfnKind::Moe {
                num_experts: opt_u32(moe, "n_routed_experts", 64),
                top_k: opt_u32(moe, "num_experts_per_tok", 8),
                expert_intermediate_size: opt_u32(moe, "moe_intermediate_size", 2048),
                shared_experts: opt_u32(moe, "n_shared_experts", 0),
                use_mhc,
            }
        } else {
            FfnKind::Dense {
                intermediate_size: req_u32(ffn_obj, "dense_intermediate_size")?,
            }
        };

        let engram = if let Some(eng) = dims.get("engram_host_prefetch")
            && eng.get("enabled").and_then(Value::as_bool).unwrap_or(false)
        {
            let layers: Vec<u32> = eng
                .get("layers")
                .and_then(Value::as_array)
                .or_else(|| sched.and_then(|s| s.get("engram_layers")).and_then(Value::as_array))
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()))
                        .collect()
                })
                .unwrap_or_default();
            let eng_heads = opt_u32(eng, "num_heads", 8) as usize;
            let eng_hd = opt_u32(eng, "head_dim", 128) as usize;
            let max_ng = (opt_u32(eng, "max_ngram", 4) as usize).clamp(2, 4);
            let ngram_orders: Vec<usize> = (2..=max_ng).collect();
            let storage = eng
                .get("storage_dtype")
                .and_then(Value::as_str)
                .unwrap_or("BF16");
            let element_bytes = if storage.starts_with("F8") || storage.starts_with("FP8") {
                1
            } else {
                2
            };
            let table_rows = eng
                .get("table_rows")
                .and_then(Value::as_u64)
                .map_or(65_536usize, |v| v as usize);
            let weight_scale = eng
                .get("weight_scale_bf16_f32")
                .or_else(|| eng.get("weight_scale"))
                .and_then(Value::as_f64)
                .map(|v| v as f32);
            let hash_cols = eng
                .get("hash_cols")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let split_ngram_parts = eng
                .get("split_ngram_parts")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let rows_per_shard = eng
                .get("rows_per_shard")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let ngram_vocab_size_base = eng
                .get("ngram_vocab_size_base")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let packed_row_bytes = eng
                .get("packed_row_bytes")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let head_primes: Vec<u64> = DEFAULT_ENGRAM_HEAD_PRIMES
                .iter()
                .copied()
                .take(eng_heads)
                .collect();
            let mut cfg = EngramConfig {
                engram_layers: layers,
                table_rows,
                num_heads: eng_heads,
                head_dim: eng_hd,
                ngram_orders,
                head_primes,
                element_bytes,
                max_host_ram_bytes: 64 * 1024 * 1024 * 1024,
                storage_dtype: storage.to_string(),
                weight_scale,
                hash_cols,
                split_ngram_parts,
                rows_per_shard,
                ngram_vocab_size_base,
                packed_row_bytes,
            };
            if let Some(req_bytes) = cfg.total_table_bytes() {
                cfg.max_host_ram_bytes = cfg.max_host_ram_bytes.max(req_bytes);
            }
            Some(cfg)
        } else {
            None
        };

        let dec = root.get("decode_loop").ok_or_else(|| err("missing decode_loop"))?;
        let dec_kind = dec.get("kind").and_then(Value::as_str).unwrap_or("Autoregressive");
        let async_depth = opt_u32(dec, "async_depth", 2);

        let (decode_loop, declared_speculation, diffusion) = match dec_kind {
            "BlockDiffusion" => {
                let bd = dec
                    .get("block_diffusion")
                    .ok_or_else(|| err("decode_loop=BlockDiffusion missing block_diffusion"))?;
                let sched_str = bd
                    .get("schedule")
                    .and_then(Value::as_str)
                    .unwrap_or("cosine_confidence");
                let schedule = if sched_str.to_ascii_lowercase().contains("linear") {
                    RemaskSchedule::Linear
                } else {
                    RemaskSchedule::Cosine
                };
                let bidir = attn
                    .get("block_diffusion_mask")
                    .and_then(|m| m.get("intra_block_bidirectional"))
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let diff_cfg = DiffusionConfig {
                    block_size: opt_u32(bd, "block_size", 32) as usize,
                    mask_token_id: opt_u32(bd, "mask_token_id", vocab_size.saturating_sub(1)),
                    eos_token_id: arch_eos.first().copied(),
                    eos_token_ids: arch_eos.clone(),
                    max_denoise_steps: opt_u32(bd, "max_denoise_steps_per_block", 16) as usize,
                    confidence_threshold: bd
                        .get("confidence_threshold")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.90) as f32,
                    schedule,
                    min_unmask_per_step: opt_u32(bd, "min_unmask_per_step", 1) as usize,
                    bidirectional_intra_block: bidir,
                };
                (DecodeLoopMode::BlockDiffusion, None, Some(diff_cfg))
            }
            "Speculative" => {
                let spec_obj = dec.get("speculation");
                let drafters: Vec<String> = spec_obj
                    .and_then(|s| s.get("supported_drafters"))
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_ascii_lowercase))
                            .collect()
                    })
                    .unwrap_or_default();
                let max_target_k = spec_obj
                    .and_then(|s| s.get("adaptive_k_targets"))
                    .and_then(Value::as_object)
                    .and_then(|m| {
                        m.values()
                            .filter_map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()))
                            .max()
                    });
                let native_mtp = spec_obj
                    .and_then(|s| s.get("native_mtp_layers"))
                    .and_then(Value::as_u64)
                    .and_then(|x| u32::try_from(x).ok())
                    .unwrap_or(0);
                let declared = DeclaredSpeculation {
                    native_mtp_layers: native_mtp,
                    supported_drafters: drafters.clone(),
                    max_target_k,
                };
                // P1-20: Default to Autoregressive unless drafter/MTP weights are explicitly armed
                // (never silently assume nonexistent external DFlash2/DSpine drafter weights!).
                let armed = spec_obj
                    .and_then(|s| s.get("armed"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                    || spec_obj
                        .and_then(|s| s.get("drafter_weights_path"))
                        .and_then(Value::as_str)
                        .is_some_and(|p| !p.is_empty());
                if armed {
                    let explicit_drafter = spec_obj
                        .and_then(|s| s.get("active_drafter"))
                        .and_then(Value::as_str)
                        .map(str::to_ascii_lowercase);
                    let drafter = match explicit_drafter.as_deref() {
                        Some("dfly2") => DrafterKind::DFly2,
                        Some("dspark") => DrafterKind::DSpark,
                        Some("dflash2") => DrafterKind::DFlash2,
                        Some("dspine") => DrafterKind::DSpine,
                        Some("prompt_lookup") => DrafterKind::PromptLookup,
                        Some("mtp" | "echo") => DrafterKind::Mtp,
                        _ if drafters.iter().any(|d| d == "mtp" || d == "echo") => {
                            DrafterKind::Mtp
                        }
                        _ => DrafterKind::Mtp,
                    };
                    let max_draft_k = if drafter == DrafterKind::Mtp && native_mtp > 0 {
                        native_mtp
                    } else {
                        max_target_k.unwrap_or_else(|| native_mtp.max(1))
                    };
                    (
                        DecodeLoopMode::Speculative {
                            drafter,
                            max_draft_k,
                        },
                        Some(declared),
                        None,
                    )
                } else {
                    (DecodeLoopMode::Autoregressive, Some(declared), None)
                }
            }
            _ => (DecodeLoopMode::Autoregressive, None, None),
        };

        let sharding_obj = root.get("sharding").ok_or_else(|| err("missing sharding"))?;
        let supported_tp: Vec<u32> = sharding_obj
            .get("supported_tp")
            .and_then(Value::as_array)
            .ok_or_else(|| err("missing sharding.supported_tp"))?
            .iter()
            .filter_map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()))
            .collect();

        let kv_obj = root.get("kv_cache").ok_or_else(|| err("missing kv_cache"))?;
        let kv_dtype_str = kv_obj
            .get("dtype")
            .and_then(Value::as_str)
            .unwrap_or("int4_symmetric_group32");
        let kv_quant = if kv_dtype_str == "turboquant_fwht" {
            KvQuantKind::TurboQuantFwht
        } else {
            KvQuantKind::Int4SymmetricGroup32
        };
        let kv_block_tokens = opt_u32(kv_obj, "block_tokens", CANONICAL_BLOCK_TOKENS as u32);
        let kv_group_size = if kv_dtype_str.contains("group64") { 64 } else { 32 };
        let tp8_lane_or_kv = kv_obj
            .get("tp8_lane_or_ownership")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let enable_cp_prefill = root
            .get("context_regimes")
            .and_then(|cr| cr.get("long"))
            .and_then(|l| l.get("cp_degrees"))
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());

        Ok(Self {
            model_id,
            family,
            num_layers,
            hidden_size,
            vocab_size,
            num_attention_heads,
            num_kv_heads,
            head_dim,
            kv_dim_per_token,
            max_context_tokens,
            eos_token_ids: arch_eos,
            pad_token_id,
            hf_model_type,
            quantization,
            attention_layers_count: sched_attn_layers,
            ffn_moe_layers_count: sched_moe_layers,
            attention,
            recurrent,
            ffn,
            decode_loop,
            declared_speculation,
            engram,
            diffusion,
            sharding: ShardingPolicy {
                supported_tp,
                tp8_lane_or_kv,
                enable_cp_prefill,
                enable_async_depth2: async_depth >= 2,
                enable_direct_wave_spec_overlap: matches!(
                    decode_loop,
                    DecodeLoopMode::Speculative { .. }
                ),
                kv_quant,
                kv_block_tokens,
                kv_group_size,
            },
        })
    }

    /// Serializes this `ModelSpec` to pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, ModelSpecError> {
        serde_json::to_string_pretty(self).map_err(|e| ModelSpecError::JsonParse(e.to_string()))
    }

    /// Validates all structural invariants and checks every declared TP degree in `sharding.supported_tp`.
    pub fn validate(&self) -> Result<(), ModelSpecError> {
        if self.sharding.supported_tp.is_empty() {
            return Err(ModelSpecError::InvalidWorldSize(0));
        }
        let mut seen = BTreeSet::new();
        for &tp in &self.sharding.supported_tp {
            if !VALID_TP_SIZES.contains(&tp) {
                return Err(ModelSpecError::InvalidWorldSize(tp));
            }
            seen.insert(tp);
        }
        for tp in seen {
            self.validate_for_tp(tp)?;
        }
        Ok(())
    }

    /// Validates this `ModelSpec` for a specific tensor-parallel degree (`1, 2, 4, or 8`).
    pub fn validate_for_tp(&self, world_size: u32) -> Result<(), ModelSpecError> {
        if !VALID_TP_SIZES.contains(&world_size) {
            return Err(ModelSpecError::InvalidWorldSize(world_size));
        }
        if !self.sharding.supported_tp.contains(&world_size) {
            return Err(ModelSpecError::UnsupportedWorldSize {
                model_id: self.model_id.clone(),
                world_size,
                supported: self.sharding.supported_tp.clone(),
            });
        }
        if world_size == 8 && !self.sharding.tp8_lane_or_kv {
            return Err(ModelSpecError::Tp8RequiresLaneOrKv {
                model_id: self.model_id.clone(),
            });
        }

        // Core dimension divisibility checks
        if self.hidden_size == 0 || !self.hidden_size.is_multiple_of(world_size) {
            return Err(ModelSpecError::NotDivisible {
                field: "hidden_size",
                value: self.hidden_size,
                divisor: world_size,
            });
        }
        if self.num_attention_heads == 0 || !self.num_attention_heads.is_multiple_of(world_size) {
            return Err(ModelSpecError::NotDivisible {
                field: "num_attention_heads",
                value: self.num_attention_heads,
                divisor: world_size,
            });
        }

        match &self.attention {
            AttentionKind::Mha
            | AttentionKind::Gqa
            | AttentionKind::SparseGqa { .. }
            | AttentionKind::BlockBidirectionalGqa => {
                // Allow both sharding (num_kv_heads % world_size == 0) AND GQA KV-head replication
                // when world_size > num_kv_heads (world_size % num_kv_heads == 0, e.g. 4 KV heads on TP8).
                if self.num_kv_heads == 0
                    || (!self.num_kv_heads.is_multiple_of(world_size)
                        && !world_size.is_multiple_of(self.num_kv_heads))
                {
                    return Err(ModelSpecError::NotDivisible {
                        field: "num_kv_heads",
                        value: self.num_kv_heads,
                        divisor: world_size,
                    });
                }
            }
            AttentionKind::Mla { kv_lora_rank, .. } => {
                // Allow qk_rope_head_dim == 0 for NoPE MLA architectures (e.g. GLM-5.3-Flash).
                if *kv_lora_rank == 0 {
                    return Err(ModelSpecError::InvalidKvConfig(
                        "MLA requires non-zero kv_lora_rank".into(),
                    ));
                }
            }
        }

        match &self.recurrent {
            RecurrentKind::None => {}
            RecurrentKind::Gdn {
                num_heads,
                num_key_heads,
                recurrent_layers,
                ..
            } => {
                if *recurrent_layers > self.num_layers {
                    return Err(ModelSpecError::InvalidKvConfig(format!(
                        "recurrent_layers ({recurrent_layers}) exceeds num_layers ({})",
                        self.num_layers
                    )));
                }
                if *num_heads == 0 || !num_heads.is_multiple_of(world_size) {
                    return Err(ModelSpecError::NotDivisible {
                        field: "recurrent.num_heads",
                        value: *num_heads,
                        divisor: world_size,
                    });
                }
                if *num_key_heads > 0
                    && !num_key_heads.is_multiple_of(world_size)
                    && !world_size.is_multiple_of(*num_key_heads)
                {
                    return Err(ModelSpecError::NotDivisible {
                        field: "recurrent.num_key_heads",
                        value: *num_key_heads,
                        divisor: world_size,
                    });
                }
            }
            RecurrentKind::Kda {
                num_heads,
                recurrent_layers,
                ..
            }
            | RecurrentKind::LightningLinear {
                num_heads,
                recurrent_layers,
                ..
            } => {
                if *recurrent_layers > self.num_layers {
                    return Err(ModelSpecError::InvalidKvConfig(format!(
                        "recurrent_layers ({recurrent_layers}) exceeds num_layers ({})",
                        self.num_layers
                    )));
                }
                if *num_heads == 0 || !num_heads.is_multiple_of(world_size) {
                    return Err(ModelSpecError::NotDivisible {
                        field: "recurrent.num_heads",
                        value: *num_heads,
                        divisor: world_size,
                    });
                }
            }
        }

        match &self.ffn {
            FfnKind::Dense { intermediate_size } => {
                if *intermediate_size == 0 || !intermediate_size.is_multiple_of(world_size) {
                    return Err(ModelSpecError::NotDivisible {
                        field: "ffn.intermediate_size",
                        value: *intermediate_size,
                        divisor: world_size,
                    });
                }
            }
            FfnKind::Moe {
                num_experts,
                top_k,
                expert_intermediate_size,
                ..
            } => {
                if *num_experts == 0 || *top_k == 0 || *top_k > *num_experts {
                    return Err(ModelSpecError::InvalidKvConfig(format!(
                        "invalid MoE routing: num_experts={num_experts}, top_k={top_k}"
                    )));
                }
                if !num_experts.is_multiple_of(world_size)
                    && !expert_intermediate_size.is_multiple_of(world_size)
                {
                    return Err(ModelSpecError::NotDivisible {
                        field: "ffn.expert_intermediate_size",
                        value: *expert_intermediate_size,
                        divisor: world_size,
                    });
                }
            }
        }

        // KV cache alignment checks
        if self.sharding.kv_block_tokens as usize != CANONICAL_BLOCK_TOKENS {
            return Err(ModelSpecError::InvalidKvConfig(format!(
                "kv_block_tokens={} must match CANONICAL_BLOCK_TOKENS={CANONICAL_BLOCK_TOKENS}",
                self.sharding.kv_block_tokens
            )));
        }
        if !matches!(self.sharding.kv_group_size, 32 | 64) {
            return Err(ModelSpecError::InvalidKvConfig(format!(
                "kv_group_size={} must be 32 or 64",
                self.sharding.kv_group_size
            )));
        }
        if self.kv_dim_per_token == 0
            || !self
                .kv_dim_per_token
                .is_multiple_of(self.sharding.kv_group_size)
        {
            return Err(ModelSpecError::NotDivisible {
                field: "kv_dim_per_token",
                value: self.kv_dim_per_token,
                divisor: self.sharding.kv_group_size,
            });
        }

        // Engram table bounds check
        if let Some(engram) = &self.engram {
            self.validate_engram(engram)?;
        }

        // Diffusion block alignment check
        match (&self.decode_loop, &self.diffusion) {
            (DecodeLoopMode::BlockDiffusion, None) => {
                return Err(ModelSpecError::InvalidDiffusionConfig(
                    "decode_loop=block_diffusion requires a diffusion config".into(),
                ));
            }
            (_, Some(diff)) => self.validate_diffusion(diff)?,
            _ => {}
        }

        Ok(())
    }

    fn validate_engram(&self, cfg: &EngramConfig) -> Result<(), ModelSpecError> {
        if cfg.engram_layers.is_empty() {
            return Err(ModelSpecError::InvalidEngramConfig(
                "engram_layers must not be empty".into(),
            ));
        }
        let mut prev: Option<u32> = None;
        for &layer in &cfg.engram_layers {
            if layer >= self.num_layers {
                return Err(ModelSpecError::InvalidEngramConfig(format!(
                    "engram layer {layer} out of bounds for num_layers={}",
                    self.num_layers
                )));
            }
            if let Some(p) = prev
                && layer <= p
            {
                return Err(ModelSpecError::InvalidEngramConfig(
                    "engram_layers must be strictly ascending and unique".into(),
                ));
            }
            prev = Some(layer);
        }
        if cfg.table_rows == 0 {
            return Err(ModelSpecError::InvalidEngramConfig(
                "table_rows must be > 0".into(),
            ));
        }
        if cfg.num_heads == 0 || cfg.num_heads > 16 {
            return Err(ModelSpecError::InvalidEngramConfig(format!(
                "num_heads={} must be in 1..=16",
                cfg.num_heads
            )));
        }
        if cfg.head_dim == 0 || !cfg.head_dim.is_multiple_of(16) {
            return Err(ModelSpecError::InvalidEngramConfig(format!(
                "head_dim={} must be a non-zero multiple of 16",
                cfg.head_dim
            )));
        }
        if !matches!(cfg.element_bytes, 1 | 2 | 4) {
            return Err(ModelSpecError::InvalidEngramConfig(format!(
                "element_bytes={} must be 1, 2, or 4",
                cfg.element_bytes
            )));
        }
        if cfg.ngram_orders.is_empty() {
            return Err(ModelSpecError::InvalidEngramConfig(
                "ngram_orders must not be empty".into(),
            ));
        }
        for &order in &cfg.ngram_orders {
            if !(2..=4).contains(&order) {
                return Err(ModelSpecError::InvalidEngramConfig(format!(
                    "ngram order {order} must be in 2..=4 (bigram, trigram, 4-gram)"
                )));
            }
        }
        if cfg.head_primes.len() < cfg.num_heads {
            return Err(ModelSpecError::InvalidEngramConfig(format!(
                "head_primes.len()={} < num_heads={}",
                cfg.head_primes.len(),
                cfg.num_heads
            )));
        }
        for &prime in cfg.head_primes.iter().take(cfg.num_heads) {
            if prime < 3 || prime.is_multiple_of(2) {
                return Err(ModelSpecError::InvalidEngramConfig(format!(
                    "head prime {prime} must be an odd integer >= 3"
                )));
            }
        }
        let total_bytes = cfg.total_table_bytes().ok_or_else(|| {
            ModelSpecError::InvalidEngramConfig("Engram table byte size overflowed u64".into())
        })?;
        if total_bytes > cfg.max_host_ram_bytes {
            return Err(ModelSpecError::InvalidEngramConfig(format!(
                "Engram host table size {total_bytes} bytes exceeds max_host_ram_bytes={}",
                cfg.max_host_ram_bytes
            )));
        }
        Ok(())
    }

    fn validate_diffusion(&self, cfg: &DiffusionConfig) -> Result<(), ModelSpecError> {
        if !VALID_DIFFUSION_BLOCK_SIZES.contains(&cfg.block_size) {
            return Err(ModelSpecError::InvalidDiffusionConfig(format!(
                "block_size={} must be one of {VALID_DIFFUSION_BLOCK_SIZES:?} to match MME R=16..128 shapes",
                cfg.block_size
            )));
        }
        if !CANONICAL_BLOCK_TOKENS.is_multiple_of(cfg.block_size) {
            return Err(ModelSpecError::InvalidDiffusionConfig(format!(
                "block_size={} must divide CANONICAL_BLOCK_TOKENS={CANONICAL_BLOCK_TOKENS}",
                cfg.block_size
            )));
        }
        if cfg.max_denoise_steps == 0 || cfg.max_denoise_steps > cfg.block_size {
            return Err(ModelSpecError::InvalidDiffusionConfig(format!(
                "max_denoise_steps={} must be in 1..={}",
                cfg.max_denoise_steps, cfg.block_size
            )));
        }
        if !cfg.confidence_threshold.is_finite()
            || cfg.confidence_threshold <= 0.0
            || cfg.confidence_threshold > 1.0
        {
            return Err(ModelSpecError::InvalidDiffusionConfig(format!(
                "confidence_threshold={} must be finite and in (0.0, 1.0]",
                cfg.confidence_threshold
            )));
        }
        if cfg.min_unmask_per_step == 0 || cfg.min_unmask_per_step > cfg.block_size {
            return Err(ModelSpecError::InvalidDiffusionConfig(format!(
                "min_unmask_per_step={} must be in 1..={}",
                cfg.min_unmask_per_step, cfg.block_size
            )));
        }
        if !cfg.bidirectional_intra_block {
            return Err(ModelSpecError::InvalidDiffusionConfig(
                "block diffusion requires bidirectional_intra_block=true".into(),
            ));
        }
        Ok(())
    }

    /// Maximum speculative draft width K (0 for pure AR or Block-Diffusion).
    pub const fn max_draft_k(&self) -> u32 {
        match self.decode_loop {
            DecodeLoopMode::Speculative { max_draft_k, .. } => max_draft_k,
            DecodeLoopMode::Autoregressive | DecodeLoopMode::BlockDiffusion => 0,
        }
    }

    /// Returns true if the configured drafter supports wide batched speculation (`K <= 15`).
    pub const fn uses_wide_spec_drafter(&self) -> bool {
        match self.decode_loop {
            DecodeLoopMode::Speculative { drafter, .. } => drafter.is_wide_spec(),
            DecodeLoopMode::Autoregressive | DecodeLoopMode::BlockDiffusion => false,
        }
    }

    /// Estimates resident HBM weight bytes per rank (excluding host-DDR Engram/PLE tables)
    /// from layer geometry and `quantization` hint (`P1-24`).
    pub fn estimate_per_rank_weight_bytes(&self, world_size: u32) -> u64 {
        let ws = u128::from(world_size.max(1));
        let h = u128::from(self.hidden_size);
        let v = u128::from(self.vocab_size);
        let layers = u128::from(self.num_layers);

        let q = self
            .quantization
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        // Numerator / 100 bytes per expert weight parameter (includes ~block-128 scale overhead).
        let expert_b100: u128 = if q.contains("fp4") || q.contains("mxfp4") {
            56 // ~0.56 B/param (4-bit payload + E8M0 block scale)
        } else if q.contains("fp8") || q.contains("f8") {
            102 // ~1.02 B/param (8-bit payload + block-128 FP32/BF16 scale)
        } else {
            200 // BF16
        };
        let dense_b100: u128 = if q.contains("fp8_dense") || q.contains("fp8_e4m3_block128") {
            102
        } else {
            200
        };

        // Replicated embed_tokens (BF16) + sharded lm_head (BF16).
        let embed_bytes = v * h * 2;
        let lm_head_bytes = (v * h * 2) / ws;

        // Sharded token-mixer projections (approximate upper bound across all layers).
        let attn_layers = u128::from(self.attention_layers_count.unwrap_or(self.num_layers));
        let attn_params_per_layer = match &self.attention {
            AttentionKind::Mla { kv_lora_rank, .. } => {
                let nh = u128::from(self.num_attention_heads);
                let hd = u128::from(self.head_dim);
                let kvr = u128::from(*kv_lora_rank);
                h * 1536 + 1536 * nh * hd + h * kvr + kvr * nh * hd * 2 + nh * hd * h
            }
            AttentionKind::Mha
            | AttentionKind::Gqa
            | AttentionKind::SparseGqa { .. }
            | AttentionKind::BlockBidirectionalGqa => {
                let q_dim = u128::from(self.num_attention_heads) * u128::from(self.head_dim);
                let kv_dim = u128::from(self.num_kv_heads) * u128::from(self.head_dim);
                h * (q_dim + 2 * kv_dim) + q_dim * h
            }
        };
        let attn_bytes = (attn_layers * attn_params_per_layer * dense_b100 / 100) / ws;

        let rec_bytes = match &self.recurrent {
            RecurrentKind::None => 0u128,
            RecurrentKind::Kda {
                num_heads,
                head_dim,
                recurrent_layers,
            }
            | RecurrentKind::LightningLinear {
                num_heads,
                head_dim,
                recurrent_layers,
            } => {
                let d = u128::from(*num_heads) * u128::from(*head_dim);
                (u128::from(*recurrent_layers) * (4 * h * d) * dense_b100 / 100) / ws
            }
            RecurrentKind::Gdn {
                num_heads,
                num_key_heads,
                head_dim,
                value_head_dim,
                recurrent_layers,
                ..
            } => {
                let kh = u128::from(if *num_key_heads > 0 {
                    *num_key_heads
                } else {
                    *num_heads
                });
                let vh = u128::from(*num_heads);
                let hd = u128::from(*head_dim);
                let vhd = u128::from(if *value_head_dim > 0 {
                    *value_head_dim
                } else {
                    *head_dim
                });
                let qkv = 2 * kh * hd + vh * vhd;
                let total = h * (qkv + 2 * vh * vhd);
                (u128::from(*recurrent_layers) * total * dense_b100 / 100) / ws
            }
        };

        let ffn_bytes = match &self.ffn {
            FfnKind::Dense { intermediate_size } => {
                let i = u128::from(*intermediate_size);
                (layers * 3 * h * i * dense_b100 / 100) / ws
            }
            FfnKind::Moe {
                num_experts,
                expert_intermediate_size,
                shared_experts,
                ..
            } => {
                let moe_l = u128::from(self.ffn_moe_layers_count.unwrap_or(self.num_layers));
                let dense_l = layers.saturating_sub(moe_l);
                let ei = u128::from(*expert_intermediate_size);
                let routed =
                    (moe_l * u128::from(*num_experts) * 3 * h * ei * expert_b100 / 100) / ws;
                let shared =
                    (moe_l * u128::from(*shared_experts) * 3 * h * ei * dense_b100 / 100) / ws;
                let dense_ffn = (dense_l * 3 * h * (h * 3) * dense_b100 / 100) / ws;
                routed + shared + dense_ffn
            }
        };

        let total = embed_bytes + lm_head_bytes + attn_bytes + rec_bytes + ffn_bytes;
        u64::try_from(total).unwrap_or(u64::MAX)
    }

    /// Computes resident INT4/TurboQuant KV block count per rank from 96 GiB Gaudi 2 HBM headroom
    /// (`GAUDI2_HBM_BYTES_PER_CARD - weight_bytes - DEFAULT_HBM_ACTIVATION_MARGIN_BYTES`), falling
    /// back safely to [`FALLBACK_KV_HBM_BLOCKS`] when headroom cannot hold at least 64 blocks (`P1-24`).
    pub fn estimate_kv_hbm_blocks(
        &self,
        world_size: u32,
        per_rank_weight_bytes_override: Option<u64>,
    ) -> u32 {
        let ws = world_size.max(1);
        let per_rank_kv_dim = match &self.attention {
            AttentionKind::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
                ..
            } => kv_lora_rank.saturating_add(*qk_rope_head_dim),
            AttentionKind::Mha
            | AttentionKind::Gqa
            | AttentionKind::SparseGqa { .. }
            | AttentionKind::BlockBidirectionalGqa => {
                (self.num_kv_heads / ws).max(1).saturating_mul(self.head_dim).saturating_mul(2)
            }
        };
        let group = u64::from(self.sharding.kv_group_size.max(1));
        let dim = u64::from(per_rank_kv_dim);
        let int4_payload = dim.div_ceil(2);
        let bf16_scales = dim.div_ceil(group).saturating_mul(2);
        let qjl_residual = match self.sharding.kv_quant {
            KvQuantKind::Int4SymmetricGroup32 => 0,
            KvQuantKind::TurboQuantFwht => dim.div_ceil(8),
        };
        let bytes_per_token_per_layer = int4_payload + bf16_scales + qjl_residual;
        let attn_layers = u64::from(self.attention_layers_count.unwrap_or(self.num_layers).max(1));
        let block_tokens = u64::from(self.sharding.kv_block_tokens.max(1));
        let bytes_per_block = attn_layers
            .saturating_mul(block_tokens)
            .saturating_mul(bytes_per_token_per_layer);
        if bytes_per_block == 0 {
            return FALLBACK_KV_HBM_BLOCKS;
        }
        let weights = per_rank_weight_bytes_override
            .unwrap_or_else(|| self.estimate_per_rank_weight_bytes(ws));
        let reserved = weights.saturating_add(DEFAULT_HBM_ACTIVATION_MARGIN_BYTES);
        let headroom = GAUDI2_HBM_BYTES_PER_CARD.saturating_sub(reserved);
        let blocks = headroom / bytes_per_block;
        if blocks < 64 {
            FALLBACK_KV_HBM_BLOCKS
        } else {
            blocks.min(65_536) as u32
        }
    }

    /// Builds a validated C ABI `GeEngineConfig` targeting `world_size` and `rank`, sizing
    /// `kv_hbm_blocks` dynamically from 96 GiB Gaudi 2 HBM headroom (`P1-24`).
    pub fn to_ge_engine_config(
        &self,
        world_size: u32,
        rank: u32,
        dry_run_cpu_only: bool,
    ) -> Result<GeEngineConfig, ModelSpecError> {
        self.to_ge_engine_config_with_weight_bytes(world_size, rank, dry_run_cpu_only, None)
    }

    /// Same as [`Self::to_ge_engine_config`] with an optional exact manifest per-rank weight byte count.
    pub fn to_ge_engine_config_with_weight_bytes(
        &self,
        world_size: u32,
        rank: u32,
        dry_run_cpu_only: bool,
        per_rank_weight_bytes: Option<u64>,
    ) -> Result<GeEngineConfig, ModelSpecError> {
        self.to_ge_engine_config_with_max_batch(
            world_size,
            rank,
            dry_run_cpu_only,
            per_rank_weight_bytes,
            None,
        )
    }

    /// Same as [`Self::to_ge_engine_config_with_weight_bytes`] with an optional explicit
    /// `max_batch_seqs` override (`R4-01`: e.g. `32`/`64` on TP1 or `16`/`24` on TP4).
    /// When `None`, preserves the existing defaults (`64` on TP8, `32` otherwise).
    pub fn to_ge_engine_config_with_max_batch(
        &self,
        world_size: u32,
        rank: u32,
        dry_run_cpu_only: bool,
        per_rank_weight_bytes: Option<u64>,
        max_batch_seqs: Option<u32>,
    ) -> Result<GeEngineConfig, ModelSpecError> {
        self.validate_for_tp(world_size)?;
        if rank >= world_size {
            return Err(ModelSpecError::InvalidRank { rank, world_size });
        }
        let (drafter_kind, max_draft_k) = match self.decode_loop {
            DecodeLoopMode::Autoregressive => (DrafterKind::None.to_c_abi(), 0),
            DecodeLoopMode::Speculative {
                drafter,
                max_draft_k,
            } => (drafter.to_c_abi(), max_draft_k),
            DecodeLoopMode::BlockDiffusion => {
                // Reuse the engine's multi-row execution path cleanly for B_diff rows
                (DrafterKind::None.to_c_abi(), 0)
            }
        };
        let per_rank_kv_dim = match &self.attention {
            AttentionKind::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
                ..
            } => kv_lora_rank.saturating_add(*qk_rope_head_dim),
            AttentionKind::Mha
            | AttentionKind::Gqa
            | AttentionKind::SparseGqa { .. }
            | AttentionKind::BlockBidirectionalGqa => {
                (self.num_kv_heads / world_size).max(1) * self.head_dim * 2
            }
        };
        let kv_hbm_blocks = self.estimate_kv_hbm_blocks(world_size, per_rank_weight_bytes);
        let kv_host_blocks = kv_hbm_blocks.clamp(512, 65_536);
        let resolved_max_batch = match max_batch_seqs {
            Some(n) => n.clamp(1, crate::ffi::GE_MAX_BATCH_SEQS),
            None => {
                if world_size == 8 {
                    crate::ffi::GE_MAX_BATCH_SEQS
                } else {
                    crate::ffi::GE_DEFAULT_MAX_BATCH_SEQS
                }
            }
        };
        Ok(GeEngineConfig {
            world_size,
            rank,
            max_batch_seqs: resolved_max_batch,
            max_draft_k,
            kv_block_tokens: self.sharding.kv_block_tokens,
            kv_hbm_blocks,
            kv_host_blocks,
            kv_dim_per_token: per_rank_kv_dim,
            kv_group_size: self.sharding.kv_group_size,
            kv_quant_mode: self.sharding.kv_quant.to_c_abi(),
            drafter_kind,
            enable_async_depth2: u8::from(self.sharding.enable_async_depth2),
            enable_direct_wave_spec_overlap: u8::from(
                self.sharding.enable_direct_wave_spec_overlap,
            ),
            enable_cp_prefill: u8::from(self.sharding.enable_cp_prefill),
            tp8_lane_or_kv: u8::from(self.sharding.tp8_lane_or_kv),
            dry_run_cpu_only: u8::from(dry_run_cpu_only),
        })
    }

    /// Built-in preset parsed directly from embedded `models/glm53_flash.json` (`P0-7`).
    pub fn preset_glm53_flash() -> Self {
        Self::from_json_str(BUILTIN_GLM53_FLASH_JSON)
            .expect("embedded models/glm53_flash.json must parse")
    }

    /// Built-in preset parsed directly from embedded `models/deepseek_v4_engram.json` (`P0-7`).
    pub fn preset_deepseek_v4_engram() -> Self {
        Self::from_json_str(BUILTIN_DEEPSEEK_V4_ENGRAM_JSON)
            .expect("embedded models/deepseek_v4_engram.json must parse")
    }

    /// Built-in preset parsed directly from embedded `models/qwen_engram.json` (`P0-7`).
    pub fn preset_qwen_engram() -> Self {
        Self::from_json_str(BUILTIN_QWEN_ENGRAM_JSON)
            .expect("embedded models/qwen_engram.json must parse")
    }

    /// Built-in preset parsed directly from embedded `models/diffusion_gemma.json` (`P0-7`).
    pub fn preset_diffusion_gemma() -> Self {
        Self::from_json_str(BUILTIN_DIFFUSION_GEMMA_JSON)
            .expect("embedded models/diffusion_gemma.json must parse")
    }

    /// Built-in preset parsed directly from embedded `models/minimax_m3.json` (`P0-7`).
    pub fn preset_minimax_m3() -> Self {
        Self::from_json_str(BUILTIN_MINIMAX_M3_JSON)
            .expect("embedded models/minimax_m3.json must parse")
    }

    /// Built-in preset parsed directly from embedded `models/ernie55_flash.json` (`P0-7`).
    pub fn preset_ernie55_flash() -> Self {
        Self::from_json_str(BUILTIN_ERNIE55_FLASH_JSON)
            .expect("embedded models/ernie55_flash.json must parse")
    }

    /// Built-in preset parsed directly from embedded `models/mimo_v26_flash.json` (`P0-7`).
    pub fn preset_mimo_v26_flash() -> Self {
        Self::from_json_str(BUILTIN_MIMO_V26_FLASH_JSON)
            .expect("embedded models/mimo_v26_flash.json must parse")
    }

    /// Built-in preset parsed directly from embedded `models/qwen4_35b_a3b.json` (`P0-7`).
    pub fn preset_qwen4_35b_a3b() -> Self {
        Self::from_json_str(BUILTIN_QWEN4_35B_A3B_JSON)
            .expect("embedded models/qwen4_35b_a3b.json must parse")
    }
}

/// Registry holding built-in and dynamically registered declarative `ModelSpec`s.
#[derive(Debug, Clone)]
pub struct ModelRegistry {
    specs: BTreeMap<String, ModelSpec>,
    aliases: BTreeMap<String, String>,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::with_builtin_presets()
    }
}

impl ModelRegistry {
    /// Creates a registry pre-populated with all 8 built-in Banz F1 model presets.
    pub fn with_builtin_presets() -> Self {
        let mut reg = Self {
            specs: BTreeMap::new(),
            aliases: BTreeMap::new(),
        };
        for preset in [
            ModelSpec::preset_glm53_flash(),
            ModelSpec::preset_deepseek_v4_engram(),
            ModelSpec::preset_qwen_engram(),
            ModelSpec::preset_diffusion_gemma(),
            ModelSpec::preset_minimax_m3(),
            ModelSpec::preset_ernie55_flash(),
            ModelSpec::preset_mimo_v26_flash(),
            ModelSpec::preset_qwen4_35b_a3b(),
        ] {
            reg.register(preset).expect("built-in preset must be valid");
        }
        for (alias, canonical) in [
            ("glm-5.3-flash", "glm53_flash"),
            ("deepseek-v4-engram", "deepseek_v4_engram"),
            ("qwen-engram", "qwen_engram"),
            ("diffusion-gemma", "diffusion_gemma"),
            ("minimax-m3", "minimax_m3"),
            ("ernie-5.5-flash", "ernie55_flash"),
            ("mimo-v2.6-flash", "mimo_v26_flash"),
            ("qwen4-35b-a3b", "qwen4_35b_a3b"),
        ] {
            reg.aliases.insert(alias.into(), canonical.into());
        }
        reg
    }

    /// Validates and registers a `ModelSpec` under its canonical normalized `model_id` (`-` -> `_`).
    pub fn register(&mut self, mut spec: ModelSpec) -> Result<(), ModelSpecError> {
        spec.model_id = canonical_model_id(&spec.model_id);
        spec.validate()?;
        self.specs.insert(spec.model_id.clone(), spec);
        Ok(())
    }

    /// Parses, validates, and registers a JSON `ModelSpec` under its canonical `model_id`.
    pub fn register_json(&mut self, json: &str) -> Result<String, ModelSpecError> {
        let mut spec = ModelSpec::from_json_str(json)?;
        spec.model_id = canonical_model_id(&spec.model_id);
        let id = spec.model_id.clone();
        self.register(spec)?;
        Ok(id)
    }

    /// Resolves a model spec by canonical ID or hyphenated alias (both normalized via
    /// [`canonical_model_id`], so `qwen4-35b-a3b` and `qwen4_35b_a3b` always return the same spec).
    pub fn get(&self, id: &str) -> Option<&ModelSpec> {
        let canon = canonical_model_id(id);
        if let Some(spec) = self.specs.get(&canon) {
            return Some(spec);
        }
        self.aliases
            .get(id)
            .or_else(|| self.aliases.get(&canon))
            .and_then(|target| self.specs.get(target))
    }

    /// Lists all registered canonical model IDs in deterministic sorted order.
    pub fn model_ids(&self) -> Vec<&str> {
        self.specs.keys().map(String::as_str).collect()
    }

    /// Iterates over all registered `ModelSpec`s.
    pub fn specs(&self) -> impl Iterator<Item = &ModelSpec> {
        self.specs.values()
    }

    pub fn len(&self) -> usize {
        self.specs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm53_flash_name_is_served_by_the_1214_only() {
        assert_eq!(served_name_aliases("deepseek_v4.1_flash_1214"), ["glm53_flash"]);
        assert!(served_name_aliases("glm53_flash").is_empty());
        assert!(served_name_aliases("qwen4_35b_a3b").is_empty());
    }

    #[test]
    fn all_builtin_presets_validate_and_roundtrip_json() {
        let reg = ModelRegistry::with_builtin_presets();
        assert_eq!(reg.len(), 8);
        for id in [
            "glm53_flash",
            "deepseek_v4_engram",
            "qwen_engram",
            "diffusion_gemma",
            "minimax_m3",
            "ernie55_flash",
            "mimo_v26_flash",
            "qwen4_35b_a3b",
        ] {
            let spec = reg.get(id).expect("preset present");
            spec.validate().expect("preset must validate");
            let json = spec.to_json_pretty().expect("serialize");
            let parsed = ModelSpec::from_json_str(&json).expect("deserialize");
            assert_eq!(&parsed, spec);
        }
        // Alias lookup works across all 8 presets
        assert_eq!(reg.get("glm-5.3-flash").unwrap().model_id, "glm53_flash");
        assert_eq!(reg.get("diffusion-gemma").unwrap().model_id, "diffusion_gemma");
        assert_eq!(reg.get("ernie-5.5-flash").unwrap().model_id, "ernie55_flash");
        assert_eq!(reg.get("mimo-v2.6-flash").unwrap().model_id, "mimo_v26_flash");
        assert_eq!(reg.get("qwen4-35b-a3b").unwrap().model_id, "qwen4_35b_a3b");
    }

    #[test]
    fn parses_all_eight_canonical_schema_v1_model_jsons() {
        let models_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
        let files = [
            "glm53_flash.json",
            "deepseek_v4_engram.json",
            "minimax_m3.json",
            "qwen_engram.json",
            "diffusion_gemma.json",
            "ernie55_flash.json",
            "mimo_v26_flash.json",
            "qwen4_35b_a3b.json",
        ];
        for fname in files {
            let path = models_dir.join(fname);
            let raw = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
            let spec = ModelSpec::from_json_str(&raw)
                .unwrap_or_else(|e| panic!("failed parsing {fname}: {e}"));
            spec.validate()
                .unwrap_or_else(|e| panic!("failed validating {fname}: {e}"));
        }
    }

    #[test]
    fn enforces_tp_divisibility_and_tp8_lane_or_kv_rule() {
        let mut spec = ModelSpec::preset_glm53_flash();
        assert!(spec.validate_for_tp(4).is_ok());
        assert!(spec.validate_for_tp(8).is_ok());
        // NoPE MLA (qk_rope_head_dim == 0) is explicitly valid!
        assert!(matches!(
            spec.attention,
            AttentionKind::Mla {
                kv_lora_rank: 512,
                qk_rope_head_dim: 0,
                ..
            }
        ));
        assert!(matches!(
            spec.validate_for_tp(3),
            Err(ModelSpecError::InvalidWorldSize(3))
        ));
        assert!(matches!(
            spec.validate_for_tp(2),
            Err(ModelSpecError::UnsupportedWorldSize { world_size: 2, .. })
        ));

        // Disabling TP8 lane_or KV MUST fail validation on TP8!
        spec.sharding.tp8_lane_or_kv = false;
        assert!(matches!(
            spec.validate_for_tp(8),
            Err(ModelSpecError::Tp8RequiresLaneOrKv { .. })
        ));
        assert!(spec.validate_for_tp(4).is_ok());

        // GQA KV replication: 4 KV heads on TP8 is valid (8 % 4 == 0), 3 KV heads on TP4 is rejected!
        let mm = ModelSpec::preset_minimax_m3();
        assert!(mm.validate_for_tp(8).is_ok());
        let mut bad_kv = ModelSpec::preset_qwen_engram();
        bad_kv.num_kv_heads = 3;
        assert!(matches!(
            bad_kv.validate_for_tp(4),
            Err(ModelSpecError::NotDivisible {
                field: "num_kv_heads",
                ..
            })
        ));

        // Non-divisible attention heads fail cleanly
        let mut bad_heads = ModelSpec::preset_qwen_engram();
        bad_heads.num_attention_heads = 30;
        assert!(matches!(
            bad_heads.validate_for_tp(4),
            Err(ModelSpecError::NotDivisible {
                field: "num_attention_heads",
                ..
            })
        ));
    }

    #[test]
    fn enforces_engram_table_bounds_and_layer_ordering() {
        let mut spec = ModelSpec::preset_deepseek_v4_engram();
        spec.engram.as_mut().unwrap().engram_layers = vec![1, 40]; // out of bounds (num_layers=40)
        assert!(matches!(
            spec.validate_for_tp(4),
            Err(ModelSpecError::InvalidEngramConfig(_))
        ));

        let mut dup = ModelSpec::preset_deepseek_v4_engram();
        dup.engram.as_mut().unwrap().engram_layers = vec![14, 1]; // unsorted
        assert!(matches!(
            dup.validate_for_tp(4),
            Err(ModelSpecError::InvalidEngramConfig(_))
        ));

        let mut oom = ModelSpec::preset_deepseek_v4_engram();
        oom.engram.as_mut().unwrap().max_host_ram_bytes = 1024; // too small
        assert!(matches!(
            oom.validate_for_tp(4),
            Err(ModelSpecError::InvalidEngramConfig(_))
        ));

        let mut bad_order = ModelSpec::preset_qwen_engram();
        bad_order.engram.as_mut().unwrap().ngram_orders = vec![5];
        assert!(matches!(
            bad_order.validate_for_tp(4),
            Err(ModelSpecError::InvalidEngramConfig(_))
        ));
    }

    #[test]
    fn enforces_diffusion_block_alignment_and_mme_shapes() {
        let mut spec = ModelSpec::preset_diffusion_gemma();
        for valid_b in [16usize, 32, 64, 128] {
            spec.diffusion.as_mut().unwrap().block_size = valid_b;
            spec.diffusion.as_mut().unwrap().max_denoise_steps = valid_b.min(16);
            assert!(spec.validate_for_tp(1).is_ok());
            assert!(spec.validate_for_tp(2).is_ok());
            assert!(spec.validate_for_tp(4).is_ok());
        }

        // Invalid block size (not in MME R=16..128 set) must be rejected
        spec.diffusion.as_mut().unwrap().block_size = 48;
        assert!(matches!(
            spec.validate_for_tp(4),
            Err(ModelSpecError::InvalidDiffusionConfig(_))
        ));

        // BlockDiffusion mode without DiffusionConfig must be rejected
        spec.diffusion = None;
        assert!(matches!(
            spec.validate_for_tp(4),
            Err(ModelSpecError::InvalidDiffusionConfig(_))
        ));
    }

    #[test]
    fn builds_ge_engine_config_across_topologies() {
        // MLA stays kv_lora_rank + qk_rope_head_dim across TP
        let ds = ModelSpec::preset_deepseek_v4_engram();
        let cfg = ds.to_ge_engine_config(8, 3, true).expect("TP8 config");
        assert_eq!(cfg.world_size, 8);
        assert_eq!(cfg.rank, 3);
        assert_eq!(cfg.kv_dim_per_token, 576);
        assert_eq!(cfg.kv_quant_mode, 0);
        // P1-20: Default decode_loop is Autoregressive until drafter/MTP weights are armed.
        assert_eq!(cfg.drafter_kind, DrafterKind::None.to_c_abi());
        assert_eq!(cfg.max_draft_k, 0);
        assert!(cfg.kv_hbm_blocks > 256, "HBM headroom sizing expected >256 blocks, got {}", cfg.kv_hbm_blocks);
        assert_eq!(cfg.tp8_lane_or_kv, 1);
        assert_eq!(cfg.dry_run_cpu_only, 1);

        // Explicitly arming native MTP updates drafter_kind & max_draft_k cleanly.
        let ds_armed = ds.clone().with_armed_speculation(DrafterKind::Mtp, 3);
        let cfg_armed = ds_armed.to_ge_engine_config(8, 3, true).expect("armed TP8");
        assert_eq!(cfg_armed.drafter_kind, DrafterKind::Mtp.to_c_abi());
        assert_eq!(cfg_armed.max_draft_k, 3);

        // NoPE MLA (GLM-5.3-Flash): 512 + 0 = 512; HBM sizing >256 blocks on TP4 and grows at TP8.
        let glm = ModelSpec::preset_glm53_flash();
        let glm_tp4 = glm.to_ge_engine_config(4, 0, true).unwrap();
        let glm_tp8 = glm.to_ge_engine_config(8, 0, true).unwrap();
        assert_eq!(glm_tp4.kv_dim_per_token, 512);
        assert!(glm_tp4.kv_hbm_blocks > 256);
        assert!(glm_tp8.kv_hbm_blocks >= glm_tp4.kv_hbm_blocks);
        // Explicit manifest override exceeding 96 GiB falls back safely to FALLBACK_KV_HBM_BLOCKS.
        assert_eq!(
            glm.estimate_kv_hbm_blocks(4, Some(GAUDI2_HBM_BYTES_PER_CARD)),
            FALLBACK_KV_HBM_BLOCKS
        );

        // GQA computes per-rank kv_dim_per_token = (num_kv_heads / world_size).max(1) * head_dim * 2
        let qwen = ModelSpec::preset_qwen_engram(); // 4 KV heads, head_dim=128
        assert_eq!(qwen.to_ge_engine_config(2, 0, true).unwrap().kv_dim_per_token, 512); // 2 heads * 256
        assert_eq!(qwen.to_ge_engine_config(4, 0, true).unwrap().kv_dim_per_token, 256); // 1 head * 256
        assert_eq!(qwen.to_ge_engine_config(8, 0, true).unwrap().kv_dim_per_token, 256); // replicated 1 head * 256

        let mm = ModelSpec::preset_minimax_m3(); // 4 KV heads, head_dim=128, TP8
        assert_eq!(mm.to_ge_engine_config(8, 7, true).unwrap().kv_dim_per_token, 256);

        assert!(matches!(
            ds.to_ge_engine_config(8, 8, true),
            Err(ModelSpecError::InvalidRank {
                rank: 8,
                world_size: 8
            })
        ));
    }

    #[test]
    fn every_builtin_preset_equals_embedded_model_json_field_for_field() {
        let mut reg = ModelRegistry::with_builtin_presets();
        let pairs: [(&str, ModelSpec, &str); 8] = [
            ("glm53_flash", ModelSpec::preset_glm53_flash(), BUILTIN_GLM53_FLASH_JSON),
            ("qwen4_35b_a3b", ModelSpec::preset_qwen4_35b_a3b(), BUILTIN_QWEN4_35B_A3B_JSON),
            ("deepseek_v4_engram", ModelSpec::preset_deepseek_v4_engram(), BUILTIN_DEEPSEEK_V4_ENGRAM_JSON),
            ("minimax_m3", ModelSpec::preset_minimax_m3(), BUILTIN_MINIMAX_M3_JSON),
            ("qwen_engram", ModelSpec::preset_qwen_engram(), BUILTIN_QWEN_ENGRAM_JSON),
            ("diffusion_gemma", ModelSpec::preset_diffusion_gemma(), BUILTIN_DIFFUSION_GEMMA_JSON),
            ("ernie55_flash", ModelSpec::preset_ernie55_flash(), BUILTIN_ERNIE55_FLASH_JSON),
            ("mimo_v26_flash", ModelSpec::preset_mimo_v26_flash(), BUILTIN_MIMO_V26_FLASH_JSON),
        ];
        for (id, preset, raw_json) in pairs {
            let parsed = ModelSpec::from_json_str(raw_json).expect("parse embedded JSON");
            assert_eq!(preset, parsed, "preset {id} drifted from embedded JSON");
            assert_eq!(reg.get(id), Some(&parsed));
            // Re-registering the raw hyphenated JSON keeps ONE canonical entry (no duplicate!).
            let reg_id = reg.register_json(raw_json).expect("re-register JSON");
            assert_eq!(reg_id, id);
        }
        assert_eq!(reg.len(), 8);

        // Canonical ID normalization: hyphenated and underscored resolve identically.
        assert_eq!(reg.get("qwen4-35b-a3b"), reg.get("qwen4_35b_a3b"));
        assert_eq!(reg.get("glm-5.3-flash"), reg.get("glm53_flash"));
        assert_eq!(reg.get("glm_5.3_flash"), reg.get("glm53_flash"));

        // Spot-check P0-7 / P0-8 / P1-24 Qwen4-35B-A3B exact checkpoint fields!
        let q4 = reg.get("qwen4_35b_a3b").unwrap();
        assert_eq!(q4.vocab_size, 248_320);
        assert_eq!(q4.num_kv_heads, 2);
        assert_eq!(q4.head_dim, 256);
        assert_eq!(q4.eos_token_ids, vec![248_046, 248_044]);
        assert_eq!(q4.pad_token_id, Some(248_044));
        assert_eq!(q4.hf_model_type.as_deref(), Some("qwen4_moe_text"));
        assert_eq!(q4.family, "hybrid_gdn_qsa_mhc_engram_host_ddr_moe");
        assert!(matches!(q4.ffn, FfnKind::Moe { use_mhc: true, .. }));
        assert!(matches!(
            &q4.attention,
            AttentionKind::SparseGqa {
                indexer: Some(idx),
                output_gate: true,
            } if idx.topk_tokens == Some(2048) && idx.num_heads == 4 && idx.head_dim == 128
        ));
        assert!(matches!(
            q4.recurrent,
            RecurrentKind::Gdn {
                num_heads: 32,
                num_key_heads: 16,
                head_dim: 128,
                value_head_dim: 128,
                conv_kernel: 4,
                recurrent_layers: 30,
            }
        ));
        let eng = q4.engram.as_ref().expect("qwen4 PLE engram");
        assert_eq!(eng.engram_layers, vec![1]);
        assert_eq!(eng.table_rows, 10_000_224);
        assert_eq!(eng.element_bytes, 1);
        assert_eq!(eng.storage_dtype, "F8_E4M3");
        assert_eq!(eng.weight_scale, Some(21.0_f32 / 4096.0));
        assert_eq!(eng.hash_cols, Some(16));
        assert_eq!(eng.split_ngram_parts, Some(128));
        assert_eq!(eng.rows_per_shard, Some(1_250_028));
        assert_eq!(eng.ngram_vocab_size_base, Some(10_000_000));
        assert_eq!(q4.decode_loop, DecodeLoopMode::Autoregressive);

        // MiniMax-M3 preserves block_max_pool SparseGqa indexer.
        let mm = reg.get("minimax_m3").unwrap();
        assert!(matches!(
            &mm.attention,
            AttentionKind::SparseGqa {
                indexer: Some(idx),
                output_gate: false,
            } if idx.kind == "block_max_pool" && idx.topk_blocks == Some(16) && idx.block_size == Some(128)
        ));
        assert_eq!(mm.eos_token_ids, vec![200_020]);
    }
}
