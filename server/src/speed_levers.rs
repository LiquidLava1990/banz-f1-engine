// SPDX-License-Identifier: Apache-2.0
//! Unified Toggleable Speed Lever Registry & Model-Spec Override System (1:1 Rust mirror of
//! `engine/include/banz/speed_levers.hpp` and `engine/src/speed_levers.cpp`).
//!
//! Pure `std` implementation (zero `unsafe`, zero external crate dependencies) supporting:
//! - All 78 Intel Gaudi 2 speed levers across 9 categories (`runtime`, `kernels`, `mme`,
//!   `memory`, `speculation`, `kv`, `collectives`, `loader`, `scheduler`).
//! - Layered precedence with per-lever provenance tracking:
//!   `Default` -> `ModelSpec` (`"levers"` JSON) -> `Env` (`BANZ_LEVERS`, `BANZ_LEVER_*`)
//!   -> `Cli` (`--lever k=v`, `--levers a=1,b=0`) -> `RuntimeApi`.
//! - Fail-closed hardware safety guard on `dynamic_edma_wd_ctxt` (`HwFaultGated`, citing
//!   `SILICON_GATES_PASS3_RECEIPT.md` Gate C-WD).
//! - Permanent `<= 4.0 bits/elem` KV policy clamp (`enforce_4bit_kv_policy`, default ON).
//! - Automatic GLM wire reasoning effort mapping (`xhigh -> max`).
//! - `/v1/engine/levers` RFC 8259 JSON export identical in schema to C++ `SpeedLevers::to_json`.

use std::collections::HashSet;
use std::ffi::OsString;
use std::fmt;

/// JSON payload schema version emitted by [`SpeedLevers::to_endpoint_json`].
pub const SPEED_LEVERS_SCHEMA_VERSION: u32 = 1;

/// Exact count of registered Gaudi 2 speed levers (matches `BANZ_LEVER_COUNT`).
pub const SPEED_LEVER_COUNT: usize = 78;

/// Exact count of speed lever categories (matches `BANZ_LEVER_CATEGORY_COUNT`).
pub const SPEED_LEVER_CATEGORY_COUNT: usize = 9;

/// Permanent project-wide KV cache density ceiling in bits per element.
pub const MAX_POLICY_KV_BITS_PER_ELEM: f64 = 4.0;

const EDMA_FAULT_MESSAGE: &str =
    "lever 'dynamic_edma_wd_ctxt' is hardware-fault-gated (HwFaultGated) on Intel Gaudi 2: \
     Dynamic ECB EdmaWdCtxt triggers EDMA0..2_CORE HBW Read RRESP / Write BRESP faults due to \
     missing companion Static QMAN SRC/DST_BASE setup (see SILICON_GATES_PASS3_RECEIPT.md, \
     Gate C-WD). Keep disabled (TPC/PDMA copy paths are default).";

const EDMA_GATE_REASON: &str =
    "Triggers EDMA0..2_CORE HBW Read RRESP / Write BRESP faults on Gaudi 2 \
     (SILICON_GATES_PASS3_RECEIPT.md, Gate C-WD); always rejected fail-closed.";

const QWEN4_SWZ_F8_NOGO_MESSAGE: &str =
    "lever 'qwen4_swz_f8' is hardware-fault/no-go-gated (HwFaultGated) on Qwen4: \
     SWZ256 weight layout is incompatible with live Qwen4 MoE kernels and permanently locked off. \
     Use 'prmoe_f8mac=on' for native FP8 per-route MoE GEMV.";

const QWEN4_SWZ_F8_GATE_REASON: &str =
    "Qwen4 SWZ256 MoE layout is NO-GO (incompatible with live FP8 per-route MoE kernels); \
     always rejected fail-closed.";

const B2B_NO_FENCE_NOGO_MESSAGE: &str =
    "lever 'b2b_no_fence' is hardware-fault/no-go-gated (HwFaultGated) on Intel Gaudi 2: \
     unfenced ALLOC_BARRIER_V2 (b2b_exec_with_no_fence=1) causes silent compute race / output \
     corruption and is permanently disabled across all models.";

const B2B_NO_FENCE_GATE_REASON: &str =
    "Unfenced ALLOC_BARRIER_V2 (b2b_exec_with_no_fence=1) causes silent compute race on Gaudi 2; \
     always rejected fail-closed.";

/// Functional grouping of each speed lever.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LeverCategory {
    Runtime = 0,
    Kernels = 1,
    Mme = 2,
    Memory = 3,
    Speculation = 4,
    Kv = 5,
    Collectives = 6,
    Loader = 7,
    Scheduler = 8,
}

impl LeverCategory {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::Kernels => "kernels",
            Self::Mme => "mme",
            Self::Memory => "memory",
            Self::Speculation => "speculation",
            Self::Kv => "kv",
            Self::Collectives => "collectives",
            Self::Loader => "loader",
            Self::Scheduler => "scheduler",
        }
    }
}

/// Value representation kind of a lever.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LeverType {
    Bool = 0,
    Enum = 1,
}

impl LeverType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Enum => "enum",
        }
    }
}

/// Silicon safety classification of a lever.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LeverSafety {
    Safe = 0,
    Experimental = 1,
    HwFaultGated = 2,
}

impl LeverSafety {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Safe => "safe",
            Self::Experimental => "experimental",
            Self::HwFaultGated => "hw_fault_gated",
        }
    }
}

/// Resolution layer that supplied the current value of a lever.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum LeverSource {
    #[default]
    Default = 0,
    ModelSpec = 1,
    Env = 2,
    Cli = 3,
    RuntimeApi = 4,
}

impl LeverSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::ModelSpec => "model_spec",
            Self::Env => "env",
            Self::Cli => "cli",
            Self::RuntimeApi => "runtime_api",
        }
    }
}

/// Hot-token FP8 `lm_head` SRAM shortlist size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ShortlistSize {
    #[default]
    Off = 0,
    K16 = 1,
    K32 = 2,
}

impl ShortlistSize {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::K16 => "16k",
            Self::K32 => "32k",
        }
    }
}

/// On-the-fly 24-TPC 4-bit weight unpack format targeting the 48 MiB SRAM arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Sub4WeightUnpack {
    #[default]
    Off = 0,
    Int4 = 1,
    Mxfp4 = 2,
    Nvfp4 = 3,
}

impl Sub4WeightUnpack {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Int4 => "int4",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

/// Speculative decoding drafter backend selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DrafterMode {
    #[default]
    Off = 0,
    Mtp = 1,
    DFlash2 = 2,
    DSpine2 = 3,
    DFly2 = 4,
    PromptLookup = 5,
}

impl DrafterMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Mtp => "mtp",
            Self::DFlash2 => "dflash2",
            Self::DSpine2 => "dspine2",
            Self::DFly2 => "dfly2",
            Self::PromptLookup => "prompt_lookup",
        }
    }
}

/// Runtime `<= 4-bit` paged KV cache codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum KvMode {
    #[default]
    Int4 = 0,
    FwhtInt4 = 1,
    Pure3Bit = 2,
}

impl KvMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int4 => "int4",
            Self::FwhtInt4 => "fwht_int4",
            Self::Pure3Bit => "pure3bit",
        }
    }

    pub const fn bits_per_elem(self) -> f64 {
        match self {
            Self::Int4 | Self::FwhtInt4 => 4.0,
            Self::Pure3Bit => 3.125,
        }
    }
}

/// Default reasoning effort level (`xhigh` auto-maps to `max` on GLM-family wire prompts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ReasoningEffort {
    #[default]
    High = 0,
    XHigh = 1,
    Max = 2,
    Low = 3,
}

impl ReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
            Self::Low => "low",
        }
    }
}

/// Expert Parallelism all-to-all MoE sharding degree across ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ExpertParallelMode {
    #[default]
    Off = 0,
    Ep2 = 1,
    Ep4 = 2,
    Ep8 = 3,
}

impl ExpertParallelMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ep2 => "ep2",
            Self::Ep4 => "ep4",
            Self::Ep8 => "ep8",
        }
    }
}

/// Opt-in 6-bit packed weight unpack format targeting on-chip SRAM (full FP8 remains default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Fp6WeightUnpack {
    #[default]
    Off = 0,
    Fp6E3m2 = 1,
    Int6 = 2,
}

impl Fp6WeightUnpack {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Fp6E3m2 => "fp6_e3m2",
            Self::Int6 => "int6",
        }
    }
}

/// Stable index enum matching C++ `banz::LeverId` (`0..77`) 1:1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LeverId {
    // runtime (14)
    AsyncCachedCcb = 0,
    WarmTpcIcache = 1,
    BarrierCollapse = 2,
    B2bNoFence = 3,
    EcbCmdSfg = 4,
    HighPriorityStream = 5,
    RawFenceSpin = 6,
    Depth2EnqueueAhead = 7,
    TwoLaneDirectwave = 8,
    ChainedStepEcb = 9,
    TpcTwoBoxes = 10,
    ResidentHotSwap = 11,
    Tdp600wLock = 12,
    LeanNuma1Pin = 13,
    // kernels (8)
    PrmoeSwzF8 = 14,
    PrmoeExpertDedup = 15,
    PrmoeFp8Act = 16,
    FusedHcPostNorm = 17,
    FusedHcPreMix = 18,
    GdnDiagInv16 = 19,
    KdaPrefillCausal = 20,
    PleHostPdmaOverlap = 21,
    // mme (7)
    OcpFp8Div2 = 22,
    DenseFp8143 = 23,
    LmHeadFp8143 = 24,
    MmeRmwBf16Add = 25,
    MmeDualOut03ff = 26,
    SramLmHeadShortlist = 27,
    Sub4WeightUnpack = 28,
    // memory (4)
    SramArenaPersist = 29,
    SramHotExpertPin = 30,
    StaticQman5edma = 31,
    DynamicEdmaWdCtxt = 32,
    // speculation (4)
    DrafterMode = 33,
    Dflash2EarlyTapOverlap = 34,
    AdaptiveCurveK = 35,
    PleConvSpecRollback = 36,
    // kv (4)
    KvMode = 37,
    Enforce4bitKvPolicy = 38,
    CascadePrefixAttn = 39,
    PrefixPrefillSkip = 40,
    // collectives (4)
    FastArShm = 41,
    PdmaTxBf16Add = 42,
    SplitHalfMmeAr = 43,
    DirectScaleupNic = 44,
    // loader (4)
    SkipLoadCrc = 45,
    ParallelLoadCrc = 46,
    LoadOdirect = 47,
    Pdma4mibDoubleBuf = 48,
    // scheduler (4)
    NanoflowMixedStep = 49,
    ThinkingAlwaysOn = 50,
    PreserveThinking = 51,
    ReasoningEffort = 52,
    // Pass-3 levers (11, indices 53..63)
    MmeGroupedMoePrefill = 53,
    MmeGroupedMoeDecode = 54,
    MmeLongctxAttn = 55,
    SplitkvInt4Inline = 56,
    QoSideFwht = 57,
    BatchedDsaIndexerMme = 58,
    DecodeCompactElfs = 59,
    InnerLayerFusion = 60,
    ExpertParallelMoe = 61,
    BatchedDrafterOncard = 62,
    HugepagesDma = 63,
    // Pass-5 levers (12, indices 64..75)
    MmePrefillFlashAttn = 64,
    MmePrefillFlashFp8 = 65,
    FwhtKFp8Mme = 66,
    DiagKScaleEq = 67,
    Fp6WeightUnpack = 68,
    Edma5SramPrefetch = 69,
    PrmoeGrp8Decode = 70,
    AdaptiveSpecDepth = 71,
    NativeMtpDraft = 72,
    PromptLookupSpec = 73,
    SlimDecodeSwigluElf = 74,
    SlimDecodeSplitkvShort = 75,
    // Wave-9 registry split levers (2, indices 76..77)
    PrmoeF8mac = 76,
    Qwen4SwzF8 = 77,
}

impl LeverId {
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Static catalog metadata for one speed lever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeverDescriptor {
    pub id: LeverId,
    pub name: &'static str,
    pub env_var: &'static str,
    pub category: LeverCategory,
    pub value_type: LeverType,
    pub safety: LeverSafety,
    pub default_value: &'static str,
    pub allowed_values: &'static [&'static str],
    pub description: &'static str,
    pub gate_reason: &'static str,
}

const BOOL_VALUES: &[&str] = &["on", "off"];
const FAULT_GATED_VALUES: &[&str] = &["off"];
const SHORTLIST_VALUES: &[&str] = &["off", "16k", "32k"];
const SUB4_VALUES: &[&str] = &["off", "int4", "mxfp4", "nvfp4"];
const DRAFTER_VALUES: &[&str] = &["off", "mtp", "dflash2", "dspine2", "dfly2", "prompt_lookup"];
const KV_MODE_VALUES: &[&str] = &["int4", "fwht_int4", "pure3bit"];
const EFFORT_VALUES: &[&str] = &["high", "xhigh", "max", "low"];
const EP_MODE_VALUES: &[&str] = &["off", "ep2", "ep4", "ep8"];
const FP6_VALUES: &[&str] = &["off", "fp6_e3m2", "int6"];

/// Canonical static table of all 78 speed levers (exact order and metadata parity with C++).
pub const LEVER_CATALOG: [LeverDescriptor; SPEED_LEVER_COUNT] = [
    // --- runtime (14) ---
    LeverDescriptor {
        id: LeverId::AsyncCachedCcb,
        name: "async_cached_ccb",
        env_var: "BANZ_LEVER_ASYNC_CACHED_CCB",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Single-doorbell cached host-ECB/CCB submission on the compute stream.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::WarmTpcIcache,
        name: "warm_tpc_icache",
        env_var: "BANZ_LEVER_WARM_TPC_ICACHE",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Keep the 64 KiB TPC I-cache warm across dispatches; invalidate only on ELF epoch change.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::BarrierCollapse,
        name: "barrier_collapse",
        env_var: "BANZ_LEVER_BARRIER_COLLAPSE",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Collapse serial barriers into smart {MME|TPC} overlap barrier groups (Qwen4-only; no-op on GLM-5.3).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::B2bNoFence,
        name: "b2b_no_fence",
        env_var: "BANZ_LEVER_B2B_NO_FENCE",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::HwFaultGated,
        default_value: "false",
        allowed_values: FAULT_GATED_VALUES,
        description: "Unfenced ALLOC_BARRIER_V2 bit 25 (b2b_exec_with_no_fence=1; permanently locked off for Gaudi 2 safety).",
        gate_reason: B2B_NO_FENCE_GATE_REASON,
    },
    LeverDescriptor {
        id: LeverId::EcbCmdSfg,
        name: "ecb_cmd_sfg",
        env_var: "BANZ_LEVER_ECB_CMD_SFG",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Emit ECB_CMD_SFG mid-layer external signals for zero-host-wait chaining (Qwen4-only; no-op on GLM-5.3).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::HighPriorityStream,
        name: "high_priority_stream",
        env_var: "BANZ_LEVER_HIGH_PRIORITY_STREAM",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Route decode compute stream submissions to the high-priority ARC queue.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::RawFenceSpin,
        name: "raw_fence_spin",
        env_var: "BANZ_LEVER_RAW_FENCE_SPIN",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Poll volatile 64-bit host_fence_counters directly in userspace (~2 ns) instead of ioctl.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::Depth2EnqueueAhead,
        name: "depth2_enqueue_ahead",
        env_var: "BANZ_LEVER_DEPTH2_ENQUEUE_AHEAD",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Double-buffered flight_slot 0/1 Depth-2 async enqueue-ahead host pipeline.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::TwoLaneDirectwave,
        name: "two_lane_directwave",
        env_var: "BANZ_LEVER_TWO_LANE_DIRECTWAVE",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Experimental,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Two-lane DirectWave draft and verify overlap across dual streams (monotonic shared-SO-set SOB probe).",
        gate_reason: "Experimental: pending live dual-stream SOB silicon validation.",
    },
    LeverDescriptor {
        id: LeverId::ChainedStepEcb,
        name: "chained_step_ecb",
        env_var: "BANZ_LEVER_CHAINED_STEP_ECB",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Experimental,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Whole-step single-doorbell chained ARC ECB execution image (Qwen4-only; no-op on GLM-5.3).",
        gate_reason: "Experimental: default OFF until N-2 producer-ordinal threshold is live verified.",
    },
    LeverDescriptor {
        id: LeverId::TpcTwoBoxes,
        name: "tpc_two_boxes",
        env_var: "BANZ_LEVER_TPC_TWO_BOXES",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Enable ARC tpc_wd_ctxt_t::enable_two_boxes (default OFF: exact 1-box-per-TPC is faster on Gaudi 2).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::ResidentHotSwap,
        name: "resident_hot_swap",
        env_var: "BANZ_LEVER_RESIDENT_HOT_SWAP",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Keep .bnzw weight arena resident in HBM while hot-reloading TPC ELFs (live-verified 3.98 ms 28-ELF swap).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::Tdp600wLock,
        name: "tdp_600w_lock",
        env_var: "BANZ_LEVER_TDP_600W_LOCK",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Lock HL-225 OAM cards to 600W P0 TDP via HLML for stable sustained clocks.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::LeanNuma1Pin,
        name: "lean_numa1_pin",
        env_var: "BANZ_LEVER_LEAN_NUMA1_PIN",
        category: LeverCategory::Runtime,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Pin Node A rank workers, FastArShm SHM, and Engram host DDR to card-local NUMA 1.",
        gate_reason: "",
    },
    // --- kernels (8) ---
    LeverDescriptor {
        id: LeverId::PrmoeSwzF8,
        name: "prmoe_swz_f8",
        env_var: "BANZ_LEVER_PRMOE_SWZ_F8",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Deprecated alias for prmoe_f8mac (GLM) / split from locked-off qwen4_swz_f8 (Wave 9).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::PrmoeExpertDedup,
        name: "prmoe_expert_dedup",
        env_var: "BANZ_LEVER_PRMOE_EXPERT_DEDUP",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Experimental,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Group batched MoE routes sharing an expert to reuse loaded FP8 weight tiles in registers.",
        gate_reason: "Experimental: batched route-grouping kernel path under active tuning.",
    },
    LeverDescriptor {
        id: LeverId::PrmoeFp8Act,
        name: "prmoe_fp8_act",
        env_var: "BANZ_LEVER_PRMOE_FP8_ACT",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Quantize per-route MoE activations to FP8 (fp8_fmt=1; live-verified 1.43-1.78x via banz_prmoe_f8mac_fast.o).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::FusedHcPostNorm,
        name: "fused_hc_post_norm",
        env_var: "BANZ_LEVER_FUSED_HC_POST_NORM",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Fuse 4-stream hyper-connection post-mix with RMSNorm in one TPC pass.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::FusedHcPreMix,
        name: "fused_hc_pre_mix",
        env_var: "BANZ_LEVER_FUSED_HC_PRE_MIX",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Fuse 4-stream hyper-connection pre-mix / collapse to eliminate standalone residual passes.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::GdnDiagInv16,
        name: "gdn_diag_inv16",
        env_var: "BANZ_LEVER_GDN_DIAG_INV16",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Use 16x16 lower-triangular diagonal block inverse TPC kernel for GDN chunked prefill.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::KdaPrefillCausal,
        name: "kda_prefill_causal",
        env_var: "BANZ_LEVER_KDA_PREFILL_CAUSAL",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Use causal upper-triangular-skip decay-dot TPC kernel for KDA prefill (Gate A2 verified).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::PleHostPdmaOverlap,
        name: "ple_host_pdma_overlap",
        env_var: "BANZ_LEVER_PLE_HOST_PDMA_OVERLAP",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Overlap async pdma_tx0 host-DDR PLE/Engram N-gram row prefetch with prior-layer compute.",
        gate_reason: "",
    },
    // --- mme (7) ---
    LeverDescriptor {
        id: LeverId::OcpFp8Div2,
        name: "ocp_fp8_div2",
        env_var: "BANZ_LEVER_OCP_FP8_DIV2",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Load-time SIMD halving of OCP E4M3FN weights (exact for exp >= 2 normals; RNE on subnormals, scale *= 2).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::DenseFp8143,
        name: "dense_fp8_143",
        env_var: "BANZ_LEVER_DENSE_FP8_143",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Run dense linear projections on MME in native FP8_143 per permanent FP8/4-bit weight policy.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::LmHeadFp8143,
        name: "lm_head_fp8_143",
        env_var: "BANZ_LEVER_LM_HEAD_FP8_143",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Run final lm_head vocabulary projection on MME in native FP8_143.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::MmeRmwBf16Add,
        name: "mme_rmw_bf16_add",
        env_var: "BANZ_LEVER_MME_RMW_BF16_ADD",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Use MME AXI hardware RMW BF16 ADD (USER_DATA = 0x03F0340Du; Gate D1 bit-exact).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::MmeDualOut03ff,
        name: "mme_dual_out_03ff",
        env_var: "BANZ_LEVER_MME_DUAL_OUT_03FF",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Use MME dual-output Cout0+Cout1 with non-aliasing mask 0x03FF (never broken 0x63FF; Gate D2).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::SramLmHeadShortlist,
        name: "sram_lm_head_shortlist",
        env_var: "BANZ_LEVER_SRAM_LM_HEAD_SHORTLIST",
        category: LeverCategory::Mme,
        value_type: LeverType::Enum,
        safety: LeverSafety::Safe,
        default_value: "off",
        allowed_values: SHORTLIST_VALUES,
        description: "Pin hot-token FP8 lm_head shortlist rows inside the 48 MiB on-chip SRAM arena.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::Sub4WeightUnpack,
        name: "sub4_weight_unpack",
        env_var: "BANZ_LEVER_SUB4_WEIGHT_UNPACK",
        category: LeverCategory::Mme,
        value_type: LeverType::Enum,
        safety: LeverSafety::Experimental,
        default_value: "off",
        allowed_values: SUB4_VALUES,
        description: "On-the-fly 24-TPC 4-bit weight unpack straight into 48 MiB SRAM (bit-exact Pass 2).",
        gate_reason: "Experimental: full FP8 weights policy lock; sub-4-bit weight unpack requires explicit allow_experimental opt-in.",
    },
    // --- memory (4) ---
    LeverDescriptor {
        id: LeverId::SramArenaPersist,
        name: "sram_arena_persist",
        env_var: "BANZ_LEVER_SRAM_ARENA_PERSIST",
        category: LeverCategory::Memory,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Maintain persistent 48 MiB on-chip SRAM arena above the 64 KiB bottom guard.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::SramHotExpertPin,
        name: "sram_hot_expert_pin",
        env_var: "BANZ_LEVER_SRAM_HOT_EXPERT_PIN",
        category: LeverCategory::Memory,
        value_type: LeverType::Bool,
        safety: LeverSafety::Experimental,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Pin frequently routed MoE expert tiles in SRAM banks when arena headroom allows.",
        gate_reason: "Experimental: model-dependent SRAM budget tuning still in progress.",
    },
    LeverDescriptor {
        id: LeverId::StaticQman5edma,
        name: "static_qman_5edma",
        env_var: "BANZ_LEVER_STATIC_QMAN_5EDMA",
        category: LeverCategory::Memory,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Use 5 compute_edma engines via Static QMAN (COMMIT=0x80000001u) for HBM-to-SRAM prefetch (Gate C1/C2).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::DynamicEdmaWdCtxt,
        name: "dynamic_edma_wd_ctxt",
        env_var: "BANZ_LEVER_DYNAMIC_EDMA_WD_CTXT",
        category: LeverCategory::Memory,
        value_type: LeverType::Bool,
        safety: LeverSafety::HwFaultGated,
        default_value: "false",
        allowed_values: FAULT_GATED_VALUES,
        description: "Dynamic ECB EdmaWdCtxt ping-pong (blocked fail-closed on Gaudi 2; keep disabled).",
        gate_reason: EDMA_GATE_REASON,
    },
    // --- speculation (4) ---
    LeverDescriptor {
        id: LeverId::DrafterMode,
        name: "drafter_mode",
        env_var: "BANZ_LEVER_DRAFTER_MODE",
        category: LeverCategory::Speculation,
        value_type: LeverType::Enum,
        safety: LeverSafety::Safe,
        default_value: "off",
        allowed_values: DRAFTER_VALUES,
        description: "Speculative decoding drafter backend (off until drafter weights or prompt lookup are enabled).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::Dflash2EarlyTapOverlap,
        name: "dflash2_early_tap_overlap",
        env_var: "BANZ_LEVER_DFLASH2_EARLY_TAP_OVERLAP",
        category: LeverCategory::Speculation,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Tap early target hidden layers to overlap DFlash2 drafting with tail target layers.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::AdaptiveCurveK,
        name: "adaptive_curve_k",
        env_var: "BANZ_LEVER_ADAPTIVE_CURVE_K",
        category: LeverCategory::Speculation,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Online CurveK throughput-curve estimator adapting draft width K(B) to batch size.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::PleConvSpecRollback,
        name: "ple_conv_spec_rollback",
        env_var: "BANZ_LEVER_PLE_CONV_SPEC_ROLLBACK",
        category: LeverCategory::Speculation,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Atomic (1+K) CoW state snapshot and rollback across KDA/GDN/PLE Conv1d and KV cache.",
        gate_reason: "",
    },
    // --- kv (4) ---
    LeverDescriptor {
        id: LeverId::KvMode,
        name: "kv_mode",
        env_var: "BANZ_LEVER_KV_MODE",
        category: LeverCategory::Kv,
        value_type: LeverType::Enum,
        safety: LeverSafety::Safe,
        default_value: "int4",
        allowed_values: KV_MODE_VALUES,
        description: "Active <= 4-bit paged KV cache codec (symmetric INT4, TurboQuant FWHT INT4, or 3-bit FWHT).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::Enforce4bitKvPolicy,
        name: "enforce_4bit_kv_policy",
        env_var: "BANZ_LEVER_ENFORCE_4BIT_KV_POLICY",
        category: LeverCategory::Kv,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Permanent <= 4-bit KV policy clamp rejecting > 4.0 b/elem modes such as bf16 or bit3_qjl1_425.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::CascadePrefixAttn,
        name: "cascade_prefix_attn",
        env_var: "BANZ_LEVER_CASCADE_PREFIX_ATTN",
        category: LeverCategory::Kv,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Two-stage shared-prefix cascade attention over resident INT4 KV blocks.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::PrefixPrefillSkip,
        name: "prefix_prefill_skip",
        env_var: "BANZ_LEVER_PREFIX_PREFILL_SKIP",
        category: LeverCategory::Kv,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Skip prefill compute on exact matched prefix KV checkpoints (promoted Safe in Wave 9).",
        gate_reason: "",
    },
    // --- collectives (4) ---
    LeverDescriptor {
        id: LeverId::FastArShm,
        name: "fast_ar_shm",
        env_var: "BANZ_LEVER_FAST_AR_SHM",
        category: LeverCategory::Collectives,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "PCIe-SHM AVX-512 FastArShm AllReduce for messages <= 512 KiB/rank (Gate 2 bit-exact).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::PdmaTxBf16Add,
        name: "pdma_tx_bf16_add",
        env_var: "BANZ_LEVER_PDMA_TX_BF16_ADD",
        category: LeverCategory::Collectives,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Use pdma_tx0 hardware in-flight H2D BF16 ADD reduction (Gate D3 bit-exact, 0.0 us overhead).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::SplitHalfMmeAr,
        name: "split_half_mme_ar",
        env_var: "BANZ_LEVER_SPLIT_HALF_MME_AR",
        category: LeverCategory::Collectives,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Micro-pipeline split-half O_proj / MoE_down MME compute with FastArShm reduction.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::DirectScaleupNic,
        name: "direct_scaleup_nic",
        env_var: "BANZ_LEVER_DIRECT_SCALEUP_NIC",
        category: LeverCategory::Collectives,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Direct 2.1 Tbps RoCEv2 scale-up NIC AllReduce for multi-card TP4/TP8 (promoted Safe in Wave 9).",
        gate_reason: "",
    },
    // --- loader (4) ---
    LeverDescriptor {
        id: LeverId::SkipLoadCrc,
        name: "skip_load_crc",
        env_var: "BANZ_LEVER_SKIP_LOAD_CRC",
        category: LeverCategory::Loader,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Skip per-tensor CRC32 during .bnzw load for maximum warm speed (2.10 s / 18.87 GB/s in Gate E).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::ParallelLoadCrc,
        name: "parallel_load_crc",
        env_var: "BANZ_LEVER_PARALLEL_LOAD_CRC",
        category: LeverCategory::Loader,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Verify .bnzw tensor CRC32 across <= 8 worker threads (6.03 s vs 26.14 s serial in Gate E).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::LoadOdirect,
        name: "load_odirect",
        env_var: "BANZ_LEVER_LOAD_ODIRECT",
        category: LeverCategory::Loader,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Use O_DIRECT aligned reads for cold NVMe .bnzw loads (6.50 s in Gate E, avoids page-cache thrash).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::Pdma4mibDoubleBuf,
        name: "pdma_4mib_double_buf",
        env_var: "BANZ_LEVER_PDMA_4MIB_DOUBLE_BUF",
        category: LeverCategory::Loader,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Double-buffered 4 MiB PDMA H2D staging ring (~100% PCIe Gen4 x16 throughput).",
        gate_reason: "",
    },
    // --- scheduler (4) ---
    LeverDescriptor {
        id: LeverId::NanoflowMixedStep,
        name: "nanoflow_mixed_step",
        env_var: "BANZ_LEVER_NANOFLOW_MIXED_STEP",
        category: LeverCategory::Scheduler,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Bucketed mixed prefill+decode micro-batching with active-decode tier caps.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::ThinkingAlwaysOn,
        name: "thinking_always_on",
        env_var: "BANZ_LEVER_THINKING_ALWAYS_ON",
        category: LeverCategory::Scheduler,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Force reasoning/thinking mode enabled on every request.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::PreserveThinking,
        name: "preserve_thinking",
        env_var: "BANZ_LEVER_PRESERVE_THINKING",
        category: LeverCategory::Scheduler,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Preserve prior-turn reasoning traces across multi-turn chats (clear_thinking=false on GLM).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::ReasoningEffort,
        name: "reasoning_effort",
        env_var: "BANZ_LEVER_REASONING_EFFORT",
        category: LeverCategory::Scheduler,
        value_type: LeverType::Enum,
        safety: LeverSafety::Safe,
        default_value: "high",
        allowed_values: EFFORT_VALUES,
        description: "Default reasoning effort (high/xhigh/max/low; auto-maps xhigh -> max on GLM models).",
        gate_reason: "",
    },
    // --- Pass-3 levers (11, indices 53..63) ---
    LeverDescriptor {
        id: LeverId::MmeGroupedMoePrefill,
        name: "mme_grouped_moe_prefill",
        env_var: "BANZ_LEVER_MME_GROUPED_MOE_PREFILL",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Run routed MoE prefill on MME matrix engine with grouped tiles (threshold tunable via moe_mme_min_tokens=32..256).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::MmeGroupedMoeDecode,
        name: "mme_grouped_moe_decode",
        env_var: "BANZ_LEVER_MME_GROUPED_MOE_DECODE",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Route high-batch MoE decode (B >= 8 or q >= 8) to MME grouped FP8xFP8 when faster than TPC GEMV.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::MmeLongctxAttn,
        name: "mme_longctx_attn",
        env_var: "BANZ_LEVER_MME_LONGCTX_ATTN",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Run long-context attention (Q@K^T and P@V) via tiled SRAM INT4-unpack + MME matrix engine to bypass TPC VPU pipeline stall.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::SplitkvInt4Inline,
        name: "splitkv_int4_inline",
        env_var: "BANZ_LEVER_SPLITKV_INT4_INLINE",
        category: LeverCategory::Kv,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Use 24-TPC inline-INT4 Split-KV attention (-DSKV_NO_L0CS, Mode 0 GQA / Mode 1 shared-latent MLA, drops BF16 KV dequant scratch).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::QoSideFwht,
        name: "qo_side_fwht",
        env_var: "BANZ_LEVER_QO_SIDE_FWHT",
        category: LeverCategory::Kv,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Apply orthogonal FWHT-128 on Q and O vectors instead of cached K/V (1,841x rotation overhead reduction).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::BatchedDsaIndexerMme,
        name: "batched_dsa_indexer_mme",
        env_var: "BANZ_LEVER_BATCHED_DSA_INDEXER_MME",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Batch multi-user DSA lightning sparse indexer projections and scoring on MME with optional FP8 compressed kpool.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::DecodeCompactElfs,
        name: "decode_compact_elfs",
        env_var: "BANZ_LEVER_DECODE_COMPACT_ELFS",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Load < 32 KiB decode-only specialized TPC ELFs to prevent 64 KiB L1 I-cache thrashing across back-to-back ops.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::InnerLayerFusion,
        name: "inner_layer_fusion",
        env_var: "BANZ_LEVER_INNER_LAYER_FUSION",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Enable fused inner-layer norm/quant/residual kernels and PreparedChain barrier-epoch snapshots.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::ExpertParallelMoe,
        name: "expert_parallel_moe",
        env_var: "BANZ_LEVER_EXPERT_PARALLEL_MOE",
        category: LeverCategory::Collectives,
        value_type: LeverType::Enum,
        safety: LeverSafety::Experimental,
        default_value: "off",
        allowed_values: EP_MODE_VALUES,
        description: "Shard MoE experts across ranks via Expert Parallelism all-to-all for wider GEMM tiles.",
        gate_reason: "Experimental: pending multi-card EP all-to-all silicon parity receipt.",
    },
    LeverDescriptor {
        id: LeverId::BatchedDrafterOncard,
        name: "batched_drafter_oncard",
        env_var: "BANZ_LEVER_BATCHED_DRAFTER_ONCARD",
        category: LeverCategory::Speculation,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Batch multi-user speculative drafting (B > 1) with on-card mtp_verify_advance zero-host-sync rollback.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::HugepagesDma,
        name: "hugepages_dma",
        env_var: "BANZ_LEVER_HUGEPAGES_DMA",
        category: LeverCategory::Loader,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Opt-in MADV_HUGEPAGE / MAP_HUGETLB (automatic standard-page fallback if no hugepages reserved) for host DMA and weight staging.",
        gate_reason: "",
    },
    // --- Pass-5 levers (12, indices 64..75) ---
    LeverDescriptor {
        id: LeverId::MmePrefillFlashAttn,
        name: "mme_prefill_flash_attn",
        env_var: "BANZ_LEVER_MME_PREFILL_FLASH_ATTN",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Causal tiled MME FlashAttention prefill bypassing quadratic HBM score materialization (promoted Safe in Wave 9).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::MmePrefillFlashFp8,
        name: "mme_prefill_flash_fp8",
        env_var: "BANZ_LEVER_MME_PREFILL_FLASH_FP8",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Experimental,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "FP8 fast tile mode for causal tiled MME FlashAttention prefill.",
        gate_reason: "Experimental: Pass-5 FP8 MME FlashAttention tile mode pending cosine and needle verification.",
    },
    LeverDescriptor {
        id: LeverId::FwhtKFp8Mme,
        name: "fwht_k_fp8_mme",
        env_var: "BANZ_LEVER_FWHT_K_FP8_MME",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Experimental,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "K-Hadamard (FWHT) rotated single-scale FP8 MME linear projection path.",
        gate_reason: "Experimental: Pass-5 K-Hadamard single-scale FP8 MME path pending silicon logit parity receipt.",
    },
    LeverDescriptor {
        id: LeverId::DiagKScaleEq,
        name: "diag_k_scale_eq",
        env_var: "BANZ_LEVER_DIAG_K_SCALE_EQ",
        category: LeverCategory::Mme,
        value_type: LeverType::Bool,
        safety: LeverSafety::Experimental,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Diagonal per-K-block scale equalization smoothing outlier channels before FP8 MME GEMM.",
        gate_reason: "Experimental: Pass-5 diagonal per-K-block scale equalization pending calibration verification.",
    },
    LeverDescriptor {
        id: LeverId::Fp6WeightUnpack,
        name: "fp6_weight_unpack",
        env_var: "BANZ_LEVER_FP6_WEIGHT_UNPACK",
        category: LeverCategory::Mme,
        value_type: LeverType::Enum,
        safety: LeverSafety::Experimental,
        default_value: "off",
        allowed_values: FP6_VALUES,
        description: "Opt-in 6-bit packed weight unpack (fp6_e3m2 or int6) to SRAM; full FP8 remains default.",
        gate_reason: "Experimental: Pass-5 6-bit weight unpack path pending bit-exact unpack and quality receipt.",
    },
    LeverDescriptor {
        id: LeverId::Edma5SramPrefetch,
        name: "edma5_sram_prefetch",
        env_var: "BANZ_LEVER_EDMA5_SRAM_PREFETCH",
        category: LeverCategory::Memory,
        value_type: LeverType::Bool,
        safety: LeverSafety::Experimental,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Overlap static_qman_5edma HBM-to-SRAM async weight prefetch with active MME/TPC compute.",
        gate_reason: "Experimental: Pass-5 static_qman_5edma async prefetch overlap pending live SOB race verification.",
    },
    LeverDescriptor {
        id: LeverId::PrmoeGrp8Decode,
        name: "prmoe_grp8_decode",
        env_var: "BANZ_LEVER_PRMOE_GRP8_DECODE",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "8-token expert weight reuse grouping in prmoe_f8mac batched MoE decode.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::AdaptiveSpecDepth,
        name: "adaptive_spec_depth",
        env_var: "BANZ_LEVER_ADAPTIVE_SPEC_DEPTH",
        category: LeverCategory::Speculation,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Auto-select speculative draft block size by active batch B (b=8 1-4u, b=4 5-8u, b=2 9-12u, off 13+u).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::NativeMtpDraft,
        name: "native_mtp_draft",
        env_var: "BANZ_LEVER_NATIVE_MTP_DRAFT",
        category: LeverCategory::Speculation,
        value_type: LeverType::Bool,
        safety: LeverSafety::Experimental,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Optional native 1-layer MTP drafter head for models shipping embedded MTP weights.",
        gate_reason: "Experimental: Pass-5 native 1-layer MTP drafter head pending acceptance-rate silicon receipt.",
    },
    LeverDescriptor {
        id: LeverId::PromptLookupSpec,
        name: "prompt_lookup_spec",
        env_var: "BANZ_LEVER_PROMPT_LOOKUP_SPEC",
        category: LeverCategory::Speculation,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "false",
        allowed_values: BOOL_VALUES,
        description: "Lossless zero-weight n-gram prompt lookup speculative drafter.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::SlimDecodeSwigluElf,
        name: "slim_decode_swiglu_elf",
        env_var: "BANZ_LEVER_SLIM_DECODE_SWIGLU_ELF",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Pass-4 proven <24 KiB slim SwiGLU FP8 decode TPC ELF reducing L1 I-cache misses.",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::SlimDecodeSplitkvShort,
        name: "slim_decode_splitkv_short",
        env_var: "BANZ_LEVER_SLIM_DECODE_SPLITKV_SHORT",
        category: LeverCategory::Kv,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Pass-4 proven <24 KiB slim Split-KV decode TPC ELF for ctx < 2048 (full ELF for ctx >= 2048).",
        gate_reason: "",
    },
    // --- Wave-9 registry split levers (2, indices 76..77) ---
    LeverDescriptor {
        id: LeverId::PrmoeF8mac,
        name: "prmoe_f8mac",
        env_var: "BANZ_LEVER_PRMOE_F8MAC",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::Safe,
        default_value: "true",
        allowed_values: BOOL_VALUES,
        description: "Use native FP8-MAC per-route MoE GEMV kernel (banz_prmoe_f8mac_fast.o; replaces prmoe_swz_f8 alias).",
        gate_reason: "",
    },
    LeverDescriptor {
        id: LeverId::Qwen4SwzF8,
        name: "qwen4_swz_f8",
        env_var: "BANZ_LEVER_QWEN4_SWZ_F8",
        category: LeverCategory::Kernels,
        value_type: LeverType::Bool,
        safety: LeverSafety::HwFaultGated,
        default_value: "false",
        allowed_values: FAULT_GATED_VALUES,
        description: "Legacy Qwen4 SWZ256 MoE kernel layout (NO-GO, permanently locked off).",
        gate_reason: QWEN4_SWZ_F8_GATE_REASON,
    },
];

/// Error category returned by lever parsing, merging, and validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LeverErrorKind {
    InvalidArg,
    UnknownLever,
    InvalidValue,
    HwFaultGated,
    KvPolicyViolation,
    ExperimentalGated,
    JsonParseError,
}

/// Structured fail-closed error emitted by the speed lever registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeverError {
    pub kind: LeverErrorKind,
    pub lever_name: String,
    pub message: String,
}

impl LeverError {
    fn new(kind: LeverErrorKind, lever_name: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            kind,
            lever_name: lever_name.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for LeverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LeverError {}

/// Policy controls for applying lever overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApplyOptions {
    pub allow_experimental: bool,
    pub check_spec_kv_dtype: bool,
}

impl Default for ApplyOptions {
    fn default() -> Self {
        Self::permissive()
    }
}

impl ApplyOptions {
    /// Allows toggling `Experimental` levers ON with advisory warnings.
    /// `HwFaultGated` levers remain ALWAYS rejected fail-closed.
    pub const fn permissive() -> Self {
        Self {
            allow_experimental: true,
            check_spec_kv_dtype: true,
        }
    }

    /// Rejects enabling any `Experimental` lever in addition to `HwFaultGated`.
    pub const fn strict_production() -> Self {
        Self {
            allow_experimental: false,
            check_spec_kv_dtype: true,
        }
    }
}

/// Complete typed state of all 76 Intel Gaudi 2 speed levers and provenance metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeedLevers {
    // runtime (14)
    pub async_cached_ccb: bool,
    pub warm_tpc_icache: bool,
    pub barrier_collapse: bool,
    pub b2b_no_fence: bool,
    pub ecb_cmd_sfg: bool,
    pub high_priority_stream: bool,
    pub raw_fence_spin: bool,
    pub depth2_enqueue_ahead: bool,
    pub two_lane_directwave: bool,
    pub chained_step_ecb: bool,
    pub tpc_two_boxes: bool,
    pub resident_hot_swap: bool,
    pub tdp_600w_lock: bool,
    pub lean_numa1_pin: bool,

    // kernels (8)
    pub prmoe_swz_f8: bool,
    pub prmoe_expert_dedup: bool,
    pub prmoe_fp8_act: bool,
    pub fused_hc_post_norm: bool,
    pub fused_hc_pre_mix: bool,
    pub gdn_diag_inv16: bool,
    pub kda_prefill_causal: bool,
    pub ple_host_pdma_overlap: bool,

    // mme (7)
    pub ocp_fp8_div2: bool,
    pub dense_fp8_143: bool,
    pub lm_head_fp8_143: bool,
    pub mme_rmw_bf16_add: bool,
    pub mme_dual_out_03ff: bool,
    pub sram_lm_head_shortlist: ShortlistSize,
    pub sub4_weight_unpack: Sub4WeightUnpack,

    // memory (4)
    pub sram_arena_persist: bool,
    pub sram_hot_expert_pin: bool,
    pub static_qman_5edma: bool,
    pub dynamic_edma_wd_ctxt: bool,

    // speculation (4)
    pub drafter_mode: DrafterMode,
    pub dflash2_early_tap_overlap: bool,
    pub adaptive_curve_k: bool,
    pub ple_conv_spec_rollback: bool,

    // kv (4)
    pub kv_mode: KvMode,
    pub enforce_4bit_kv_policy: bool,
    pub cascade_prefix_attn: bool,
    pub prefix_prefill_skip: bool,

    // collectives (4)
    pub fast_ar_shm: bool,
    pub pdma_tx_bf16_add: bool,
    pub split_half_mme_ar: bool,
    pub direct_scaleup_nic: bool,

    // loader (4)
    pub skip_load_crc: bool,
    pub parallel_load_crc: bool,
    pub load_odirect: bool,
    pub pdma_4mib_double_buf: bool,

    // scheduler (4)
    pub nanoflow_mixed_step: bool,
    pub thinking_always_on: bool,
    pub preserve_thinking: bool,
    pub reasoning_effort: ReasoningEffort,

    // Pass-3 levers (11, indices 53..63)
    pub mme_grouped_moe_prefill: bool,
    pub mme_grouped_moe_decode: bool,
    pub mme_longctx_attn: bool,
    pub splitkv_int4_inline: bool,
    pub qo_side_fwht: bool,
    pub batched_dsa_indexer_mme: bool,
    pub decode_compact_elfs: bool,
    pub inner_layer_fusion: bool,
    pub expert_parallel_moe: ExpertParallelMode,
    pub batched_drafter_oncard: bool,
    pub hugepages_dma: bool,

    // Pass-5 levers (12, indices 64..75)
    pub mme_prefill_flash_attn: bool,
    pub mme_prefill_flash_fp8: bool,
    pub fwht_k_fp8_mme: bool,
    pub diag_k_scale_eq: bool,
    pub fp6_weight_unpack: Fp6WeightUnpack,
    pub edma5_sram_prefetch: bool,
    pub prmoe_grp8_decode: bool,
    pub adaptive_spec_depth: bool,
    pub native_mtp_draft: bool,
    pub prompt_lookup_spec: bool,
    pub slim_decode_swiglu_elf: bool,
    pub slim_decode_splitkv_short: bool,
    // Wave-9 registry split levers (2, indices 76..77)
    pub prmoe_f8mac: bool,
    pub qwen4_swz_f8: bool,

    // provenance & optional bound model_id
    pub sources: [LeverSource; SPEED_LEVER_COUNT],
    pub model_id: Option<String>,
}

impl Default for SpeedLevers {
    fn default() -> Self {
        Self {
            // runtime (14)
            async_cached_ccb: true,
            warm_tpc_icache: true,
            barrier_collapse: true,
            b2b_no_fence: false,
            ecb_cmd_sfg: true,
            high_priority_stream: true,
            raw_fence_spin: true,
            depth2_enqueue_ahead: true,
            two_lane_directwave: false,
            chained_step_ecb: false,
            tpc_two_boxes: false,
            resident_hot_swap: true,
            tdp_600w_lock: true,
            lean_numa1_pin: true,
            // kernels (8; +2 in Pass-3 section below = 10)
            prmoe_swz_f8: true,
            prmoe_expert_dedup: false,
            prmoe_fp8_act: true,
            fused_hc_post_norm: true,
            fused_hc_pre_mix: false,
            gdn_diag_inv16: true,
            kda_prefill_causal: true,
            ple_host_pdma_overlap: true,
            // mme (7)
            ocp_fp8_div2: true,
            dense_fp8_143: true,
            lm_head_fp8_143: true,
            mme_rmw_bf16_add: true,
            mme_dual_out_03ff: true,
            sram_lm_head_shortlist: ShortlistSize::Off,
            sub4_weight_unpack: Sub4WeightUnpack::Off,
            // memory (4)
            sram_arena_persist: true,
            sram_hot_expert_pin: false,
            static_qman_5edma: false,
            dynamic_edma_wd_ctxt: false,
            // speculation (4)
            drafter_mode: DrafterMode::Off,
            dflash2_early_tap_overlap: false,
            adaptive_curve_k: true,
            ple_conv_spec_rollback: true,
            // kv (4)
            kv_mode: KvMode::Int4,
            enforce_4bit_kv_policy: true,
            cascade_prefix_attn: false,
            prefix_prefill_skip: false,
            // collectives (4)
            fast_ar_shm: true,
            pdma_tx_bf16_add: true,
            split_half_mme_ar: false,
            direct_scaleup_nic: false,
            // loader (4)
            skip_load_crc: false,
            parallel_load_crc: true,
            load_odirect: true,
            pdma_4mib_double_buf: true,
            // scheduler (4)
            nanoflow_mixed_step: true,
            thinking_always_on: false,
            preserve_thinking: true,
            reasoning_effort: ReasoningEffort::High,
            // Pass-3 levers (11, indices 53..63)
            mme_grouped_moe_prefill: true,
            mme_grouped_moe_decode: true,
            mme_longctx_attn: true,
            splitkv_int4_inline: true,
            qo_side_fwht: true,
            batched_dsa_indexer_mme: true,
            decode_compact_elfs: true,
            inner_layer_fusion: true,
            expert_parallel_moe: ExpertParallelMode::Off,
            batched_drafter_oncard: true,
            hugepages_dma: false,
            // Pass-5 levers (12, indices 64..75)
            mme_prefill_flash_attn: false,
            mme_prefill_flash_fp8: false,
            fwht_k_fp8_mme: false,
            diag_k_scale_eq: false,
            fp6_weight_unpack: Fp6WeightUnpack::Off,
            edma5_sram_prefetch: false,
            prmoe_grp8_decode: false,
            adaptive_spec_depth: false,
            native_mtp_draft: false,
            prompt_lookup_spec: false,
            slim_decode_swiglu_elf: true,
            slim_decode_splitkv_short: true,
            // Wave-9 registry split levers (2, indices 76..77)
            prmoe_f8mac: true,
            qwen4_swz_f8: false,
            // metadata
            sources: [LeverSource::Default; SPEED_LEVER_COUNT],
            model_id: None,
        }
    }
}

/// Returns true if `model_id` identifies a GLM-family model (`glm-5.3-flash`, `glm53_flash`,
/// `zai-org/GLM-5.3-Flash`, etc.). Matches the final path segment case-insensitively.
pub fn is_glm_model_id(model_id: &str) -> bool {
    let trimmed = model_id.trim().trim_end_matches(['/', '\\']);
    let leaf = trimmed
        .rsplit_once(['/', '\\'])
        .map_or(trimmed, |(_, tail)| tail);
    normalize_key(leaf).starts_with("glm")
}

/// Returns known bits-per-element density for a KV cache dtype/mode name.
pub fn known_kv_dtype_bits_per_elem(raw: &str) -> Option<f64> {
    match normalize_key(raw).as_str() {
        "pure2bit" | "int2" => Some(2.125),
        "pure3bit" | "int3" => Some(3.125),
        "bit2_qjl1" | "bit2_plus_qjl1" => Some(3.25),
        "int4"
        | "fwht_int4"
        | "int4_symmetric_group32"
        | "int4_symmetric_group256"
        | "turboquant_fwht" => Some(4.0),
        "bit3_qjl1_425" | "bit3_plus_qjl1" | "bit3qjl1" => Some(4.25),
        "fp8" | "fp8_e4m3" | "fp8_e5m2" | "f8_e4m3" | "int8" => Some(8.0),
        "bf16" | "bfloat16" | "fp16" | "float16" => Some(16.0),
        "fp32" | "float32" => Some(32.0),
        _ => None,
    }
}

/// Validates a KV cache dtype string against the permanent `<= 4.0 bits/elem` policy.
pub fn check_kv_dtype_policy(raw_dtype: &str, enforce_4bit_policy: bool) -> Result<(), LeverError> {
    let trimmed = raw_dtype.trim();
    let Some(bits) = known_kv_dtype_bits_per_elem(trimmed) else {
        return Err(LeverError::new(
            LeverErrorKind::InvalidValue,
            "kv_mode",
            format!(
                "unrecognized KV cache dtype '{trimmed}'; allowed runtime kv_mode values: \
                 int4, fwht_int4, pure3bit"
            ),
        ));
    };
    if bits > MAX_POLICY_KV_BITS_PER_ELEM && enforce_4bit_policy {
        return Err(LeverError::new(
            LeverErrorKind::KvPolicyViolation,
            "kv_mode",
            format!(
                "KV mode '{trimmed}' ({} bits/elem) rejected by enforce_4bit_kv_policy \
                 (permanent <= 4.0 bits/elem KV ceiling); allowed modes: int4, fwht_int4, pure3bit",
                format_bits(bits)
            ),
        ));
    }
    Ok(())
}

/// Convenience helper parsing `"k=on,k2=off"` into an existing [`SpeedLevers`] instance.
pub fn parse_overrides(
    overrides_csv: &str,
    levers: &mut SpeedLevers,
    source: LeverSource,
    opts: ApplyOptions,
) -> Result<Vec<String>, LeverError> {
    levers.parse_overrides(overrides_csv, source, opts)
}

impl SpeedLevers {
    /// Returns the static 76-entry catalog descriptor table.
    pub const fn catalog() -> &'static [LeverDescriptor; SPEED_LEVER_COUNT] {
        &LEVER_CATALOG
    }

    /// Returns metadata for `id`.
    pub const fn descriptor(id: LeverId) -> &'static LeverDescriptor {
        &LEVER_CATALOG[id.index()]
    }

    /// Looks up a lever ID by canonical or hyphenated ASCII case-insensitive name.
    pub fn find_id(name: &str) -> Option<LeverId> {
        let key = normalize_key(name);
        LEVER_CATALOG.iter().find(|d| d.name == key).map(|d| d.id)
    }

    /// Returns the canonical string representation of a lever's current value.
    pub fn get_str(&self, id: LeverId) -> &'static str {
        if let Some(b) = self.bool_ref(id) {
            return if *b { "true" } else { "false" };
        }
        match id {
            LeverId::SramLmHeadShortlist => self.sram_lm_head_shortlist.as_str(),
            LeverId::Sub4WeightUnpack => self.sub4_weight_unpack.as_str(),
            LeverId::DrafterMode => self.drafter_mode.as_str(),
            LeverId::KvMode => self.kv_mode.as_str(),
            LeverId::ReasoningEffort => self.reasoning_effort.as_str(),
            LeverId::ExpertParallelMoe => self.expert_parallel_moe.as_str(),
            LeverId::Fp6WeightUnpack => self.fp6_weight_unpack.as_str(),
            _ => "",
        }
    }

    /// Looks up a lever by name and returns its current value as a canonical string.
    pub fn get_str_by_name(&self, name: &str) -> Option<&'static str> {
        Self::find_id(name).map(|id| self.get_str(id))
    }

    /// Returns true if the lever was explicitly overridden or differs from its default.
    pub fn is_overridden(&self, id: LeverId) -> bool {
        let idx = id.index();
        self.sources[idx] != LeverSource::Default
            || self.get_str(id) != LEVER_CATALOG[idx].default_value
    }

    /// Counts how many levers are overridden relative to built-in defaults.
    pub fn overridden_count(&self) -> usize {
        LEVER_CATALOG
            .iter()
            .filter(|d| self.is_overridden(d.id))
            .count()
    }

    /// Sets one lever atomically, returning any advisory warnings or a fail-closed error.
    pub fn set(
        &mut self,
        name: &str,
        value: &str,
        source: LeverSource,
        opts: ApplyOptions,
    ) -> Result<Vec<String>, LeverError> {
        let trimmed_name = name.trim();
        let Some(id) = Self::find_id(trimmed_name) else {
            return Err(LeverError::new(
                LeverErrorKind::UnknownLever,
                trimmed_name,
                format!("unknown speed lever '{trimmed_name}'"),
            ));
        };
        let desc = Self::descriptor(id);
        let idx = id.index();
        let mut warnings = Vec::new();

        if desc.value_type == LeverType::Bool {
            let Some(bval) = parse_bool_value(value) else {
                return Err(LeverError::new(
                    LeverErrorKind::InvalidValue,
                    desc.name,
                    format!(
                        "invalid boolean value '{}' for lever '{}'; expected on/off, true/false, \
                         or 1/0",
                        value.trim(),
                        desc.name
                    ),
                ));
            };
            if desc.safety == LeverSafety::HwFaultGated && bval {
                let msg = match id {
                    LeverId::Qwen4SwzF8 => QWEN4_SWZ_F8_NOGO_MESSAGE,
                    LeverId::B2bNoFence => B2B_NO_FENCE_NOGO_MESSAGE,
                    _ => EDMA_FAULT_MESSAGE,
                };
                return Err(LeverError::new(
                    LeverErrorKind::HwFaultGated,
                    desc.name,
                    msg,
                ));
            }
            if id == LeverId::Enforce4bitKvPolicy
                && !bval
                && source == LeverSource::ModelSpec
                && self.enforce_4bit_kv_policy
            {
                return Err(LeverError::new(
                    LeverErrorKind::KvPolicyViolation,
                    desc.name,
                    "model spec JSON cannot disable 'enforce_4bit_kv_policy' while it is active \
                     (permanent <= 4.0 bits/elem KV ceiling); disable explicitly via env, CLI, or \
                     runtime API for offline diagnostics only",
                ));
            }
            if desc.safety == LeverSafety::Experimental && bval {
                if !opts.allow_experimental {
                    return Err(LeverError::new(
                        LeverErrorKind::ExperimentalGated,
                        desc.name,
                        format!(
                            "experimental lever '{}' rejected under strict production policy: {}",
                            desc.name, desc.gate_reason
                        ),
                    ));
                }
                warnings.push(format!(
                    "enabled experimental lever '{}': {}",
                    desc.name, desc.gate_reason
                ));
            }
            if let Some(slot) = self.bool_mut(id) {
                *slot = bval;
            }
            self.sources[idx] = source;
            if id == LeverId::SkipLoadCrc && bval && self.parallel_load_crc {
                warnings.push(
                    "skip_load_crc=on supersedes parallel_load_crc=on during .bnzw loading"
                        .to_string(),
                );
            }
            return Ok(warnings);
        }

        let norm_val = normalize_key(value);
        match id {
            LeverId::SramLmHeadShortlist => {
                self.sram_lm_head_shortlist = match norm_val.as_str() {
                    "off" | "none" | "0" => ShortlistSize::Off,
                    "16k" => ShortlistSize::K16,
                    "32k" => ShortlistSize::K32,
                    _ => {
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidValue,
                            desc.name,
                            format!(
                                "invalid sram_lm_head_shortlist '{}'; expected one of: off, 16k, 32k",
                                value.trim()
                            ),
                        ));
                    }
                };
            }
            LeverId::Sub4WeightUnpack => {
                let parsed_sub4 = match norm_val.as_str() {
                    "off" | "none" => Sub4WeightUnpack::Off,
                    "int4" => Sub4WeightUnpack::Int4,
                    "mxfp4" => Sub4WeightUnpack::Mxfp4,
                    "nvfp4" => Sub4WeightUnpack::Nvfp4,
                    _ => {
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidValue,
                            desc.name,
                            format!(
                                "invalid sub4_weight_unpack '{}'; expected one of: off, int4, \
                                 mxfp4, nvfp4",
                                value.trim()
                            ),
                        ));
                    }
                };
                if desc.safety == LeverSafety::Experimental && parsed_sub4 != Sub4WeightUnpack::Off
                {
                    if !opts.allow_experimental {
                        return Err(LeverError::new(
                            LeverErrorKind::ExperimentalGated,
                            desc.name,
                            format!(
                                "experimental lever '{}' rejected under strict production policy: \
                                 {}",
                                desc.name, desc.gate_reason
                            ),
                        ));
                    }
                    warnings.push(format!(
                        "enabled experimental lever '{}': {}",
                        desc.name, desc.gate_reason
                    ));
                }
                self.sub4_weight_unpack = parsed_sub4;
            }
            LeverId::DrafterMode => {
                self.drafter_mode = match norm_val.as_str() {
                    "off" | "none" => DrafterMode::Off,
                    "mtp" => DrafterMode::Mtp,
                    "dflash2" => DrafterMode::DFlash2,
                    "dspine2" => DrafterMode::DSpine2,
                    "dfly2" => DrafterMode::DFly2,
                    "prompt_lookup" => DrafterMode::PromptLookup,
                    _ => {
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidValue,
                            desc.name,
                            format!(
                                "invalid drafter_mode '{}'; expected one of: off, mtp, dflash2, \
                                 dspine2, dfly2, prompt_lookup",
                                value.trim()
                            ),
                        ));
                    }
                };
            }
            LeverId::KvMode => {
                self.kv_mode = match norm_val.as_str() {
                    "int4" | "int4_symmetric_group32" | "int4_symmetric_group256" => KvMode::Int4,
                    "fwht_int4" | "turboquant_fwht" => KvMode::FwhtInt4,
                    "pure3bit" => KvMode::Pure3Bit,
                    _ => {
                        if let Some(bits) = known_kv_dtype_bits_per_elem(value)
                            && bits > MAX_POLICY_KV_BITS_PER_ELEM
                        {
                            if self.enforce_4bit_kv_policy {
                                return Err(LeverError::new(
                                    LeverErrorKind::KvPolicyViolation,
                                    desc.name,
                                    format!(
                                        "kv_mode '{}' ({} bits/elem) rejected by \
                                         enforce_4bit_kv_policy (permanent <= 4.0 bits/elem KV \
                                         ceiling); allowed modes: int4, fwht_int4, pure3bit",
                                        value.trim(),
                                        format_bits(bits)
                                    ),
                                ));
                            }
                            return Err(LeverError::new(
                                LeverErrorKind::InvalidValue,
                                desc.name,
                                format!(
                                    "kv_mode '{}' ({} bits/elem) is offline-diagnostic only and \
                                     not a supported runtime kv_mode; choose one of: int4, \
                                     fwht_int4, pure3bit",
                                    value.trim(),
                                    format_bits(bits)
                                ),
                            ));
                        }
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidValue,
                            desc.name,
                            format!(
                                "invalid kv_mode '{}'; expected one of: int4, fwht_int4, pure3bit",
                                value.trim()
                            ),
                        ));
                    }
                };
            }
            LeverId::ReasoningEffort => {
                self.reasoning_effort = match norm_val.as_str() {
                    "high" => ReasoningEffort::High,
                    "xhigh" => {
                        if let Some(mid) = self.model_id.as_deref()
                            && is_glm_model_id(mid)
                        {
                            warnings.push(format!(
                                "reasoning_effort='xhigh' auto-maps to wire effort 'max' for GLM \
                                 model '{mid}'"
                            ));
                        }
                        ReasoningEffort::XHigh
                    }
                    "max" => ReasoningEffort::Max,
                    "low" => ReasoningEffort::Low,
                    "off" if self.thinking_always_on => {
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidValue,
                            desc.name,
                            "reasoning_effort 'off' rejected because thinking_always_on=true \
                             (expected one of: high, xhigh, max, low)",
                        ));
                    }
                    _ => {
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidValue,
                            desc.name,
                            format!(
                                "invalid reasoning_effort '{}'; expected one of: high, xhigh, \
                                 max, low",
                                value.trim()
                            ),
                        ));
                    }
                };
            }
            LeverId::ExpertParallelMoe => {
                let parsed_ep = match norm_val.as_str() {
                    "off" | "none" => ExpertParallelMode::Off,
                    "ep2" => ExpertParallelMode::Ep2,
                    "ep4" => ExpertParallelMode::Ep4,
                    "ep8" => ExpertParallelMode::Ep8,
                    _ => {
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidValue,
                            desc.name,
                            format!(
                                "invalid expert_parallel_moe '{}'; expected one of: off, ep2, \
                                 ep4, ep8",
                                value.trim()
                            ),
                        ));
                    }
                };
                if desc.safety == LeverSafety::Experimental && parsed_ep != ExpertParallelMode::Off
                {
                    if !opts.allow_experimental {
                        return Err(LeverError::new(
                            LeverErrorKind::ExperimentalGated,
                            desc.name,
                            format!(
                                "experimental lever '{}' rejected under strict production policy: \
                                 {}",
                                desc.name, desc.gate_reason
                            ),
                        ));
                    }
                    warnings.push(format!(
                        "enabled experimental lever '{}': {}",
                        desc.name, desc.gate_reason
                    ));
                }
                self.expert_parallel_moe = parsed_ep;
            }
            LeverId::Fp6WeightUnpack => {
                let parsed_fp6 = match norm_val.as_str() {
                    "off" | "none" => Fp6WeightUnpack::Off,
                    "fp6_e3m2" => Fp6WeightUnpack::Fp6E3m2,
                    "int6" => Fp6WeightUnpack::Int6,
                    _ => {
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidValue,
                            desc.name,
                            format!(
                                "invalid fp6_weight_unpack '{}'; expected one of: off, fp6_e3m2, \
                                 int6",
                                value.trim()
                            ),
                        ));
                    }
                };
                if desc.safety == LeverSafety::Experimental && parsed_fp6 != Fp6WeightUnpack::Off {
                    if !opts.allow_experimental {
                        return Err(LeverError::new(
                            LeverErrorKind::ExperimentalGated,
                            desc.name,
                            format!(
                                "experimental lever '{}' rejected under strict production policy: \
                                 {}",
                                desc.name, desc.gate_reason
                            ),
                        ));
                    }
                    warnings.push(format!(
                        "enabled experimental lever '{}': {}",
                        desc.name, desc.gate_reason
                    ));
                }
                self.fp6_weight_unpack = parsed_fp6;
            }
            _ => unreachable!("all enum variants matched above"),
        }
        self.sources[idx] = source;
        Ok(warnings)
    }

    /// Parses comma- or semicolon-separated `k=v` overrides with atomic rollback on error.
    pub fn parse_overrides(
        &mut self,
        overrides_csv: &str,
        source: LeverSource,
        opts: ApplyOptions,
    ) -> Result<Vec<String>, LeverError> {
        let mut scratch = self.clone();
        let mut warnings = Vec::new();
        for raw_tok in overrides_csv.split([',', ';']) {
            let tok = raw_tok.trim();
            if tok.is_empty() {
                continue;
            }
            let Some((k, v)) = tok.split_once('=') else {
                return Err(LeverError::new(
                    LeverErrorKind::InvalidArg,
                    tok,
                    format!("malformed lever override '{tok}'; expected 'key=value'"),
                ));
            };
            let key = k.trim();
            let val = v.trim();
            if key.is_empty() || val.is_empty() {
                return Err(LeverError::new(
                    LeverErrorKind::InvalidArg,
                    key,
                    format!(
                        "malformed lever override '{tok}'; both key and value must be non-empty"
                    ),
                ));
            }
            warnings.extend(scratch.set(key, val, source, opts)?);
        }
        *self = scratch;
        Ok(warnings)
    }

    /// Extracts and applies `--lever k=v`, `--lever=k=v`, `--levers a=1,b=0`, and `--levers=...`
    /// from `args`, returning `(remaining_args, warnings)`. Atomic rollback on error.
    pub fn apply_cli_args<S: AsRef<str>>(
        &mut self,
        args: &[S],
        opts: ApplyOptions,
    ) -> Result<(Vec<String>, Vec<String>), LeverError> {
        let mut scratch = self.clone();
        let mut remaining = Vec::new();
        let mut warnings = Vec::new();
        let mut i = 0;

        while i < args.len() {
            let arg = args[i].as_ref();
            if arg == "--lever" || arg == "--levers" {
                let Some(next) = args.get(i + 1) else {
                    return Err(LeverError::new(
                        LeverErrorKind::InvalidArg,
                        arg,
                        format!("flag '{arg}' requires a 'key=value' argument"),
                    ));
                };
                i += 1;
                let val = next.as_ref();
                if arg == "--lever" {
                    let Some((k, v)) = val.split_once('=') else {
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidArg,
                            val,
                            format!("flag '--lever' expects 'key=value', got '{val}'"),
                        ));
                    };
                    warnings.extend(scratch.set(k, v, LeverSource::Cli, opts)?);
                } else {
                    warnings.extend(scratch.parse_overrides(val, LeverSource::Cli, opts)?);
                }
            } else if let Some(val) = arg.strip_prefix("--lever=") {
                let Some((k, v)) = val.split_once('=') else {
                    return Err(LeverError::new(
                        LeverErrorKind::InvalidArg,
                        val,
                        format!("flag '--lever=' expects 'key=value', got '{val}'"),
                    ));
                };
                warnings.extend(scratch.set(k, v, LeverSource::Cli, opts)?);
            } else if let Some(val) = arg.strip_prefix("--levers=") {
                warnings.extend(scratch.parse_overrides(val, LeverSource::Cli, opts)?);
            } else {
                remaining.push(arg.to_string());
            }
            i += 1;
        }

        *self = scratch;
        Ok((remaining, warnings))
    }

    /// Applies environment overrides (`BANZ_LEVERS` then sorted `BANZ_LEVER_*`) from an iterator
    /// of `(key, value)` pairs. Pure and safe for concurrent unit tests. Atomic rollback on error.
    pub fn apply_env_pairs<I, K, V>(
        &mut self,
        env_pairs: I,
        opts: ApplyOptions,
    ) -> Result<Vec<String>, LeverError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        const PREFIX: &str = "BANZ_LEVER_";
        const BULK: &str = "BANZ_LEVERS";

        let mut bulk_values: Vec<String> = Vec::new();
        let mut singles: Vec<(String, String)> = Vec::new();

        for (k, v) in env_pairs {
            let ks = k.as_ref();
            if ks == BULK {
                bulk_values.push(v.as_ref().to_string());
            } else if ks.len() > PREFIX.len() && ks.starts_with(PREFIX) {
                singles.push((ks.to_string(), v.as_ref().to_string()));
            }
        }
        singles.sort_by(|a, b| a.0.cmp(&b.0));

        let mut scratch = self.clone();
        let mut warnings = Vec::new();

        for bulk in &bulk_values {
            warnings.extend(scratch.parse_overrides(bulk, LeverSource::Env, opts)?);
        }
        for (env_key, env_val) in &singles {
            let suffix = &env_key[PREFIX.len()..];
            match scratch.set(suffix, env_val, LeverSource::Env, opts) {
                Ok(w) => warnings.extend(w),
                Err(mut err) => {
                    err.message = format!("env {env_key}: {}", err.message);
                    return Err(err);
                }
            }
        }

        *self = scratch;
        Ok(warnings)
    }

    /// Applies environment overrides from raw `OsString` pairs, silently skipping unrelated
    /// non-UTF-8 variables without panicking and failing closed if a `BANZ_LEVERS` or
    /// `BANZ_LEVER_*` variable contains a non-UTF-8 value. Atomic rollback on error.
    pub fn apply_env_os_pairs<I>(
        &mut self,
        env_pairs: I,
        opts: ApplyOptions,
    ) -> Result<Vec<String>, LeverError>
    where
        I: IntoIterator<Item = (OsString, OsString)>,
    {
        const PREFIX: &str = "BANZ_LEVER_";
        const BULK: &str = "BANZ_LEVERS";

        let mut utf8_pairs: Vec<(String, String)> = Vec::new();
        for (raw_k, raw_v) in env_pairs {
            let Ok(k) = raw_k.into_string() else {
                continue;
            };
            if k == BULK || (k.len() > PREFIX.len() && k.starts_with(PREFIX)) {
                let Ok(v) = raw_v.into_string() else {
                    return Err(LeverError::new(
                        LeverErrorKind::InvalidValue,
                        &k,
                        format!("env {k}: value is not valid UTF-8"),
                    ));
                };
                utf8_pairs.push((k, v));
            }
        }
        self.apply_env_pairs(utf8_pairs, opts)
    }

    /// Applies `BANZ_LEVERS` and `BANZ_LEVER_*` from the live process environment using
    /// `std::env::vars_os()` (never panics on unrelated non-UTF-8 env vars; zero `unsafe`).
    pub fn apply_process_env(&mut self, opts: ApplyOptions) -> Result<Vec<String>, LeverError> {
        self.apply_env_os_pairs(std::env::vars_os(), opts)
    }

    /// Merges a flat JSON object (`{"prmoe_swz_f8": true, "kv_mode": "fwht_int4"}`).
    /// Atomic rollback on error.
    pub fn merge_levers_json(
        &mut self,
        json_utf8: &str,
        source: LeverSource,
        opts: ApplyOptions,
    ) -> Result<Vec<String>, LeverError> {
        let mut parser = MiniJsonParser::new(json_utf8);
        let entries = parser.parse_levers_object()?;
        if !parser.at_end() {
            return Err(LeverError::new(
                LeverErrorKind::JsonParseError,
                "",
                "unexpected trailing content after JSON levers object",
            ));
        }
        self.apply_json_entries(&entries, source, opts)
    }

    /// Merges a full `schema_version = 1` model spec JSON (reads optional `"model_id"`, optional
    /// `"levers"` object, and validates optional `"kv_cache.dtype"` against 4-bit KV policy).
    /// Atomic rollback on error.
    pub fn merge_model_spec_json(
        &mut self,
        json_utf8: &str,
        opts: ApplyOptions,
    ) -> Result<Vec<String>, LeverError> {
        let mut parser = MiniJsonParser::new(json_utf8);
        let (spec_model_id, spec_kv_dtype, entries) = parser.parse_model_spec()?;
        if !parser.at_end() {
            return Err(LeverError::new(
                LeverErrorKind::JsonParseError,
                "",
                "unexpected trailing content after model spec JSON",
            ));
        }

        // Validate declared kv_cache.dtype against the pre-merge policy BEFORE applying
        // the model spec's own levers so a spec cannot switch off its own 4-bit check.
        if opts.check_spec_kv_dtype
            && let Some(dtype) = spec_kv_dtype
            && let Err(mut err) = check_kv_dtype_policy(&dtype, self.enforce_4bit_kv_policy)
        {
            err.message = format!("model spec kv_cache.dtype: {}", err.message);
            return Err(err);
        }

        let mut scratch = self.clone();
        if let Some(mid) = spec_model_id
            && !mid.is_empty()
        {
            scratch.model_id = Some(mid);
        }
        let warnings = scratch.apply_json_entries(&entries, LeverSource::ModelSpec, opts)?;

        *self = scratch;
        Ok(warnings)
    }

    /// Validates the full struct (including catching direct `pub` field mutations).
    pub fn validate(&self, opts: ApplyOptions) -> Result<Vec<String>, LeverError> {
        if self.dynamic_edma_wd_ctxt {
            return Err(LeverError::new(
                LeverErrorKind::HwFaultGated,
                "dynamic_edma_wd_ctxt",
                EDMA_FAULT_MESSAGE,
            ));
        }
        if self.qwen4_swz_f8 {
            return Err(LeverError::new(
                LeverErrorKind::HwFaultGated,
                "qwen4_swz_f8",
                QWEN4_SWZ_F8_NOGO_MESSAGE,
            ));
        }
        if self.b2b_no_fence {
            return Err(LeverError::new(
                LeverErrorKind::HwFaultGated,
                "b2b_no_fence",
                B2B_NO_FENCE_NOGO_MESSAGE,
            ));
        }
        if self.enforce_4bit_kv_policy && self.kv_mode.bits_per_elem() > MAX_POLICY_KV_BITS_PER_ELEM
        {
            return Err(LeverError::new(
                LeverErrorKind::KvPolicyViolation,
                "kv_mode",
                "kv_mode exceeds permanent <= 4.0 bits/elem KV policy",
            ));
        }
        if !opts.allow_experimental {
            for desc in &LEVER_CATALOG {
                if self.is_experimental_active(desc) {
                    return Err(LeverError::new(
                        LeverErrorKind::ExperimentalGated,
                        desc.name,
                        format!(
                            "experimental lever '{}' is enabled under strict production policy: {}",
                            desc.name, desc.gate_reason
                        ),
                    ));
                }
            }
        }
        Ok(self.active_warnings())
    }

    /// Collects non-fatal advisory warnings for currently active settings.
    pub fn active_warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        for desc in &LEVER_CATALOG {
            if self.is_experimental_active(desc) {
                out.push(format!(
                    "experimental lever '{}' is ON: {}",
                    desc.name, desc.gate_reason
                ));
            }
        }
        if self.skip_load_crc && self.parallel_load_crc {
            out.push(
                "skip_load_crc=on supersedes parallel_load_crc=on during .bnzw loading".to_string(),
            );
        }
        if self.reasoning_effort == ReasoningEffort::XHigh
            && let Some(mid) = self.model_id.as_deref()
            && is_glm_model_id(mid)
        {
            out.push(format!(
                "reasoning_effort='xhigh' auto-maps to wire effort 'max' for GLM model '{mid}'"
            ));
        }
        out
    }

    /// Resolves `reasoning_effort` for wire prompt emission (`xhigh -> max` for GLM models).
    /// Treats `Some("")` and whitespace-only overrides identically to `None` (falls back to
    /// bound `model_id`, matching C++ `SpeedLevers::resolved_reasoning_effort`).
    pub fn resolved_reasoning_effort(&self, model_id_override: Option<&str>) -> ReasoningEffort {
        let target = model_id_override
            .filter(|s| !s.trim().is_empty())
            .or(self.model_id.as_deref())
            .unwrap_or("");
        if self.reasoning_effort == ReasoningEffort::XHigh && is_glm_model_id(target) {
            ReasoningEffort::Max
        } else {
            self.reasoning_effort
        }
    }

    /// Returns the resolved wire reasoning effort string.
    pub fn resolved_reasoning_effort_str(&self, model_id_override: Option<&str>) -> &'static str {
        self.resolved_reasoning_effort(model_id_override).as_str()
    }

    /// Returns `"skip"`, `"parallel"`, or `"serial"` for `.bnzw` load CRC behavior.
    pub const fn effective_load_crc_mode(&self) -> &'static str {
        if self.skip_load_crc {
            "skip"
        } else if self.parallel_load_crc {
            "parallel"
        } else {
            "serial"
        }
    }

    /// Returns compact flat JSON (`{"async_cached_ccb":true,...}`).
    pub fn to_flat_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push('{');
        for (i, desc) in LEVER_CATALOG.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_escaped(&mut out, desc.name);
            out.push(':');
            if desc.value_type == LeverType::Bool {
                let b = self.bool_ref(desc.id).copied().unwrap_or(false);
                out.push_str(if b { "true" } else { "false" });
            } else {
                push_json_escaped(&mut out, self.get_str(desc.id));
            }
        }
        out.push('}');
        out
    }

    /// Exports the full `/v1/engine/levers` JSON payload (1:1 schema match with C++ `to_json`).
    pub fn to_endpoint_json(&self) -> String {
        self.to_json(true)
    }

    /// Serializes the lever registry to JSON, optionally omitting verbose catalog descriptions.
    pub fn to_json(&self, include_catalog_details: bool) -> String {
        let mut safe_cnt = 0usize;
        let mut exp_cnt = 0usize;
        let mut exp_on_cnt = 0usize;
        let mut gated_cnt = 0usize;

        for desc in &LEVER_CATALOG {
            match desc.safety {
                LeverSafety::Safe => safe_cnt += 1,
                LeverSafety::Experimental => {
                    exp_cnt += 1;
                    if self.is_experimental_active(desc) {
                        exp_on_cnt += 1;
                    }
                }
                LeverSafety::HwFaultGated => gated_cnt += 1,
            }
        }

        let warnings = self.active_warnings();
        let mut out = String::with_capacity(if include_catalog_details { 20480 } else { 4096 });
        out.push_str("{\"schema_version\":");
        out.push_str(&SPEED_LEVERS_SCHEMA_VERSION.to_string());
        out.push_str(",\"lever_count\":");
        out.push_str(&SPEED_LEVER_COUNT.to_string());
        out.push_str(",\"model_id\":");
        match self.model_id.as_deref() {
            Some(mid) if !mid.is_empty() => push_json_escaped(&mut out, mid),
            _ => out.push_str("null"),
        }
        out.push_str(",\"resolved_reasoning_effort\":");
        push_json_escaped(&mut out, self.resolved_reasoning_effort_str(None));
        out.push_str(",\"effective_load_crc_mode\":");
        push_json_escaped(&mut out, self.effective_load_crc_mode());
        out.push_str(",\"kv_bits_per_elem\":");
        out.push_str(&format_bits(self.kv_mode.bits_per_elem()));
        out.push_str(",\"summary\":{\"safe\":");
        out.push_str(&safe_cnt.to_string());
        out.push_str(",\"experimental\":");
        out.push_str(&exp_cnt.to_string());
        out.push_str(",\"experimental_enabled\":");
        out.push_str(&exp_on_cnt.to_string());
        out.push_str(",\"hw_fault_gated\":");
        out.push_str(&gated_cnt.to_string());
        out.push_str(",\"overridden\":");
        out.push_str(&self.overridden_count().to_string());
        out.push_str("},\"warnings\":[");
        for (i, w) in warnings.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_escaped(&mut out, w);
        }
        out.push_str("],\"levers\":[");
        for (i, desc) in LEVER_CATALOG.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_json_escaped(&mut out, desc.name);
            out.push_str(",\"category\":");
            push_json_escaped(&mut out, desc.category.as_str());
            out.push_str(",\"type\":");
            push_json_escaped(&mut out, desc.value_type.as_str());
            out.push_str(",\"value\":");
            if desc.value_type == LeverType::Bool {
                let b = self.bool_ref(desc.id).copied().unwrap_or(false);
                out.push_str(if b { "true" } else { "false" });
            } else {
                push_json_escaped(&mut out, self.get_str(desc.id));
            }
            out.push_str(",\"default\":");
            if desc.value_type == LeverType::Bool {
                out.push_str(desc.default_value);
            } else {
                push_json_escaped(&mut out, desc.default_value);
            }
            out.push_str(",\"source\":");
            push_json_escaped(&mut out, self.sources[i].as_str());
            out.push_str(",\"overridden\":");
            out.push_str(if self.is_overridden(desc.id) {
                "true"
            } else {
                "false"
            });
            out.push_str(",\"safety\":");
            push_json_escaped(&mut out, desc.safety.as_str());
            if desc.id == LeverId::ReasoningEffort {
                out.push_str(",\"wire_value\":");
                push_json_escaped(&mut out, self.resolved_reasoning_effort_str(None));
            }
            if include_catalog_details {
                out.push_str(",\"allowed_values\":[");
                for (j, av) in desc.allowed_values.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    push_json_escaped(&mut out, av);
                }
                out.push_str("],\"env_var\":");
                push_json_escaped(&mut out, desc.env_var);
                out.push_str(",\"description\":");
                push_json_escaped(&mut out, desc.description);
                if !desc.gate_reason.is_empty() {
                    out.push_str(",\"gate_reason\":");
                    push_json_escaped(&mut out, desc.gate_reason);
                }
            }
            out.push('}');
        }
        out.push_str("]}");
        out
    }

    /// Convenience builder applying layers in canonical order:
    /// `Default` -> `model_spec_json` -> `env_pairs` -> `cli_args`.
    pub fn resolve_layered<I, K, V, S>(
        model_spec_json: Option<&str>,
        env_pairs: I,
        cli_args: &[S],
        opts: ApplyOptions,
    ) -> Result<(Self, Vec<String>, Vec<String>), LeverError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
        S: AsRef<str>,
    {
        let mut levers = Self::default();
        let mut warnings = Vec::new();
        if let Some(spec) = model_spec_json {
            warnings.extend(levers.merge_model_spec_json(spec, opts)?);
        }
        warnings.extend(levers.apply_env_pairs(env_pairs, opts)?);
        let (remaining, cli_warn) = levers.apply_cli_args(cli_args, opts)?;
        warnings.extend(cli_warn);
        levers.validate(opts)?;
        Ok((levers, remaining, warnings))
    }

    fn apply_json_entries(
        &mut self,
        entries: &[JsonScalarEntry],
        source: LeverSource,
        opts: ApplyOptions,
    ) -> Result<Vec<String>, LeverError> {
        let mut scratch = self.clone();
        let mut warnings = Vec::new();
        for entry in entries {
            let Some(id) = Self::find_id(&entry.key) else {
                return Err(LeverError::new(
                    LeverErrorKind::UnknownLever,
                    &entry.key,
                    format!("unknown speed lever '{}' in JSON levers object", entry.key),
                ));
            };
            let desc = Self::descriptor(id);
            let val_str = match &entry.val {
                JsonScalar::Bool(b) => {
                    if desc.value_type == LeverType::Enum {
                        return Err(LeverError::new(
                            LeverErrorKind::InvalidValue,
                            desc.name,
                            format!(
                                "enum lever '{}' requires a JSON string value (allowed: {})",
                                desc.name,
                                desc.allowed_values.join(",")
                            ),
                        ));
                    }
                    if *b { "true" } else { "false" }
                }
                JsonScalar::Str(s) => s.as_str(),
            };
            warnings.extend(scratch.set(desc.name, val_str, source, opts)?);
        }
        *self = scratch;
        Ok(warnings)
    }

    fn is_experimental_active(&self, desc: &LeverDescriptor) -> bool {
        if desc.safety != LeverSafety::Experimental {
            return false;
        }
        match desc.value_type {
            LeverType::Bool => self.bool_ref(desc.id).copied().unwrap_or(false),
            LeverType::Enum => self.get_str(desc.id) != desc.default_value,
        }
    }

    fn bool_ref(&self, id: LeverId) -> Option<&bool> {
        Some(match id {
            LeverId::AsyncCachedCcb => &self.async_cached_ccb,
            LeverId::WarmTpcIcache => &self.warm_tpc_icache,
            LeverId::BarrierCollapse => &self.barrier_collapse,
            LeverId::B2bNoFence => &self.b2b_no_fence,
            LeverId::EcbCmdSfg => &self.ecb_cmd_sfg,
            LeverId::HighPriorityStream => &self.high_priority_stream,
            LeverId::RawFenceSpin => &self.raw_fence_spin,
            LeverId::Depth2EnqueueAhead => &self.depth2_enqueue_ahead,
            LeverId::TwoLaneDirectwave => &self.two_lane_directwave,
            LeverId::ChainedStepEcb => &self.chained_step_ecb,
            LeverId::TpcTwoBoxes => &self.tpc_two_boxes,
            LeverId::ResidentHotSwap => &self.resident_hot_swap,
            LeverId::Tdp600wLock => &self.tdp_600w_lock,
            LeverId::LeanNuma1Pin => &self.lean_numa1_pin,
            LeverId::PrmoeSwzF8 => &self.prmoe_swz_f8,
            LeverId::PrmoeExpertDedup => &self.prmoe_expert_dedup,
            LeverId::PrmoeFp8Act => &self.prmoe_fp8_act,
            LeverId::FusedHcPostNorm => &self.fused_hc_post_norm,
            LeverId::FusedHcPreMix => &self.fused_hc_pre_mix,
            LeverId::GdnDiagInv16 => &self.gdn_diag_inv16,
            LeverId::KdaPrefillCausal => &self.kda_prefill_causal,
            LeverId::PleHostPdmaOverlap => &self.ple_host_pdma_overlap,
            LeverId::OcpFp8Div2 => &self.ocp_fp8_div2,
            LeverId::DenseFp8143 => &self.dense_fp8_143,
            LeverId::LmHeadFp8143 => &self.lm_head_fp8_143,
            LeverId::MmeRmwBf16Add => &self.mme_rmw_bf16_add,
            LeverId::MmeDualOut03ff => &self.mme_dual_out_03ff,
            LeverId::SramArenaPersist => &self.sram_arena_persist,
            LeverId::SramHotExpertPin => &self.sram_hot_expert_pin,
            LeverId::StaticQman5edma => &self.static_qman_5edma,
            LeverId::DynamicEdmaWdCtxt => &self.dynamic_edma_wd_ctxt,
            LeverId::Dflash2EarlyTapOverlap => &self.dflash2_early_tap_overlap,
            LeverId::AdaptiveCurveK => &self.adaptive_curve_k,
            LeverId::PleConvSpecRollback => &self.ple_conv_spec_rollback,
            LeverId::Enforce4bitKvPolicy => &self.enforce_4bit_kv_policy,
            LeverId::CascadePrefixAttn => &self.cascade_prefix_attn,
            LeverId::PrefixPrefillSkip => &self.prefix_prefill_skip,
            LeverId::FastArShm => &self.fast_ar_shm,
            LeverId::PdmaTxBf16Add => &self.pdma_tx_bf16_add,
            LeverId::SplitHalfMmeAr => &self.split_half_mme_ar,
            LeverId::DirectScaleupNic => &self.direct_scaleup_nic,
            LeverId::SkipLoadCrc => &self.skip_load_crc,
            LeverId::ParallelLoadCrc => &self.parallel_load_crc,
            LeverId::LoadOdirect => &self.load_odirect,
            LeverId::Pdma4mibDoubleBuf => &self.pdma_4mib_double_buf,
            LeverId::NanoflowMixedStep => &self.nanoflow_mixed_step,
            LeverId::ThinkingAlwaysOn => &self.thinking_always_on,
            LeverId::PreserveThinking => &self.preserve_thinking,
            LeverId::MmeGroupedMoePrefill => &self.mme_grouped_moe_prefill,
            LeverId::MmeGroupedMoeDecode => &self.mme_grouped_moe_decode,
            LeverId::MmeLongctxAttn => &self.mme_longctx_attn,
            LeverId::SplitkvInt4Inline => &self.splitkv_int4_inline,
            LeverId::QoSideFwht => &self.qo_side_fwht,
            LeverId::BatchedDsaIndexerMme => &self.batched_dsa_indexer_mme,
            LeverId::DecodeCompactElfs => &self.decode_compact_elfs,
            LeverId::InnerLayerFusion => &self.inner_layer_fusion,
            LeverId::BatchedDrafterOncard => &self.batched_drafter_oncard,
            LeverId::HugepagesDma => &self.hugepages_dma,
            LeverId::MmePrefillFlashAttn => &self.mme_prefill_flash_attn,
            LeverId::MmePrefillFlashFp8 => &self.mme_prefill_flash_fp8,
            LeverId::FwhtKFp8Mme => &self.fwht_k_fp8_mme,
            LeverId::DiagKScaleEq => &self.diag_k_scale_eq,
            LeverId::Edma5SramPrefetch => &self.edma5_sram_prefetch,
            LeverId::PrmoeGrp8Decode => &self.prmoe_grp8_decode,
            LeverId::AdaptiveSpecDepth => &self.adaptive_spec_depth,
            LeverId::NativeMtpDraft => &self.native_mtp_draft,
            LeverId::PromptLookupSpec => &self.prompt_lookup_spec,
            LeverId::SlimDecodeSwigluElf => &self.slim_decode_swiglu_elf,
            LeverId::SlimDecodeSplitkvShort => &self.slim_decode_splitkv_short,
            LeverId::PrmoeF8mac => &self.prmoe_f8mac,
            LeverId::Qwen4SwzF8 => &self.qwen4_swz_f8,
            LeverId::SramLmHeadShortlist
            | LeverId::Sub4WeightUnpack
            | LeverId::DrafterMode
            | LeverId::KvMode
            | LeverId::ReasoningEffort
            | LeverId::ExpertParallelMoe
            | LeverId::Fp6WeightUnpack => return None,
        })
    }

    fn bool_mut(&mut self, id: LeverId) -> Option<&mut bool> {
        Some(match id {
            LeverId::AsyncCachedCcb => &mut self.async_cached_ccb,
            LeverId::WarmTpcIcache => &mut self.warm_tpc_icache,
            LeverId::BarrierCollapse => &mut self.barrier_collapse,
            LeverId::B2bNoFence => &mut self.b2b_no_fence,
            LeverId::EcbCmdSfg => &mut self.ecb_cmd_sfg,
            LeverId::HighPriorityStream => &mut self.high_priority_stream,
            LeverId::RawFenceSpin => &mut self.raw_fence_spin,
            LeverId::Depth2EnqueueAhead => &mut self.depth2_enqueue_ahead,
            LeverId::TwoLaneDirectwave => &mut self.two_lane_directwave,
            LeverId::ChainedStepEcb => &mut self.chained_step_ecb,
            LeverId::TpcTwoBoxes => &mut self.tpc_two_boxes,
            LeverId::ResidentHotSwap => &mut self.resident_hot_swap,
            LeverId::Tdp600wLock => &mut self.tdp_600w_lock,
            LeverId::LeanNuma1Pin => &mut self.lean_numa1_pin,
            LeverId::PrmoeSwzF8 => &mut self.prmoe_swz_f8,
            LeverId::PrmoeExpertDedup => &mut self.prmoe_expert_dedup,
            LeverId::PrmoeFp8Act => &mut self.prmoe_fp8_act,
            LeverId::FusedHcPostNorm => &mut self.fused_hc_post_norm,
            LeverId::FusedHcPreMix => &mut self.fused_hc_pre_mix,
            LeverId::GdnDiagInv16 => &mut self.gdn_diag_inv16,
            LeverId::KdaPrefillCausal => &mut self.kda_prefill_causal,
            LeverId::PleHostPdmaOverlap => &mut self.ple_host_pdma_overlap,
            LeverId::OcpFp8Div2 => &mut self.ocp_fp8_div2,
            LeverId::DenseFp8143 => &mut self.dense_fp8_143,
            LeverId::LmHeadFp8143 => &mut self.lm_head_fp8_143,
            LeverId::MmeRmwBf16Add => &mut self.mme_rmw_bf16_add,
            LeverId::MmeDualOut03ff => &mut self.mme_dual_out_03ff,
            LeverId::SramArenaPersist => &mut self.sram_arena_persist,
            LeverId::SramHotExpertPin => &mut self.sram_hot_expert_pin,
            LeverId::StaticQman5edma => &mut self.static_qman_5edma,
            LeverId::DynamicEdmaWdCtxt => &mut self.dynamic_edma_wd_ctxt,
            LeverId::Dflash2EarlyTapOverlap => &mut self.dflash2_early_tap_overlap,
            LeverId::AdaptiveCurveK => &mut self.adaptive_curve_k,
            LeverId::PleConvSpecRollback => &mut self.ple_conv_spec_rollback,
            LeverId::Enforce4bitKvPolicy => &mut self.enforce_4bit_kv_policy,
            LeverId::CascadePrefixAttn => &mut self.cascade_prefix_attn,
            LeverId::PrefixPrefillSkip => &mut self.prefix_prefill_skip,
            LeverId::FastArShm => &mut self.fast_ar_shm,
            LeverId::PdmaTxBf16Add => &mut self.pdma_tx_bf16_add,
            LeverId::SplitHalfMmeAr => &mut self.split_half_mme_ar,
            LeverId::DirectScaleupNic => &mut self.direct_scaleup_nic,
            LeverId::SkipLoadCrc => &mut self.skip_load_crc,
            LeverId::ParallelLoadCrc => &mut self.parallel_load_crc,
            LeverId::LoadOdirect => &mut self.load_odirect,
            LeverId::Pdma4mibDoubleBuf => &mut self.pdma_4mib_double_buf,
            LeverId::NanoflowMixedStep => &mut self.nanoflow_mixed_step,
            LeverId::ThinkingAlwaysOn => &mut self.thinking_always_on,
            LeverId::PreserveThinking => &mut self.preserve_thinking,
            LeverId::MmeGroupedMoePrefill => &mut self.mme_grouped_moe_prefill,
            LeverId::MmeGroupedMoeDecode => &mut self.mme_grouped_moe_decode,
            LeverId::MmeLongctxAttn => &mut self.mme_longctx_attn,
            LeverId::SplitkvInt4Inline => &mut self.splitkv_int4_inline,
            LeverId::QoSideFwht => &mut self.qo_side_fwht,
            LeverId::BatchedDsaIndexerMme => &mut self.batched_dsa_indexer_mme,
            LeverId::DecodeCompactElfs => &mut self.decode_compact_elfs,
            LeverId::InnerLayerFusion => &mut self.inner_layer_fusion,
            LeverId::BatchedDrafterOncard => &mut self.batched_drafter_oncard,
            LeverId::HugepagesDma => &mut self.hugepages_dma,
            LeverId::MmePrefillFlashAttn => &mut self.mme_prefill_flash_attn,
            LeverId::MmePrefillFlashFp8 => &mut self.mme_prefill_flash_fp8,
            LeverId::FwhtKFp8Mme => &mut self.fwht_k_fp8_mme,
            LeverId::DiagKScaleEq => &mut self.diag_k_scale_eq,
            LeverId::Edma5SramPrefetch => &mut self.edma5_sram_prefetch,
            LeverId::PrmoeGrp8Decode => &mut self.prmoe_grp8_decode,
            LeverId::AdaptiveSpecDepth => &mut self.adaptive_spec_depth,
            LeverId::NativeMtpDraft => &mut self.native_mtp_draft,
            LeverId::PromptLookupSpec => &mut self.prompt_lookup_spec,
            LeverId::SlimDecodeSwigluElf => &mut self.slim_decode_swiglu_elf,
            LeverId::SlimDecodeSplitkvShort => &mut self.slim_decode_splitkv_short,
            LeverId::PrmoeF8mac => &mut self.prmoe_f8mac,
            LeverId::Qwen4SwzF8 => &mut self.qwen4_swz_f8,
            LeverId::SramLmHeadShortlist
            | LeverId::Sub4WeightUnpack
            | LeverId::DrafterMode
            | LeverId::KvMode
            | LeverId::ReasoningEffort
            | LeverId::ExpertParallelMoe
            | LeverId::Fp6WeightUnpack => return None,
        })
    }
}

fn normalize_key(raw: &str) -> String {
    raw.trim()
        .chars()
        .map(|c| {
            if c == '-' {
                '_'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

fn parse_bool_value(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" | "enable" | "enabled" => Some(true),
        "off" | "false" | "0" | "no" | "disable" | "disabled" => Some(false),
        _ => None,
    }
}

fn format_bits(bits: f64) -> String {
    if bits.fract() == 0.0 {
        format!("{bits:.1}")
    } else if (bits * 4.0).fract() == 0.0 {
        format!("{bits:.2}")
    } else {
        format!("{bits:.3}")
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------------------------------------------------------------------------
// Minimal strict RFC 8259 JSON parser (zero external crate dependencies)
// ---------------------------------------------------------------------------

enum JsonScalar {
    Bool(bool),
    Str(String),
}

struct JsonScalarEntry {
    key: String,
    val: JsonScalar,
}

type ModelSpecExtract = (Option<String>, Option<String>, Vec<JsonScalarEntry>);

struct MiniJsonParser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> MiniJsonParser<'a> {
    const MAX_DEPTH: usize = 64;

    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> LeverError {
        LeverError::new(
            LeverErrorKind::JsonParseError,
            "",
            format!("{} (byte offset {})", msg.into(), self.pos),
        )
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn at_end(&mut self) -> bool {
        self.skip_ws();
        self.pos == self.bytes.len()
    }

    fn consume(&mut self, expected: u8) -> bool {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn starts_with(&self, literal: &str) -> bool {
        self.src.get(self.pos..).is_some_and(|rest| rest.starts_with(literal))
    }

    fn parse_hex4(&mut self) -> Result<u32, LeverError> {
        let Some(slice) = self.src.get(self.pos..self.pos + 4) else {
            return Err(self.err("truncated \\uXXXX escape in JSON string"));
        };
        let mut val = 0u32;
        for b in slice.bytes() {
            val <<= 4;
            val |= match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (10 + (b - b'a')) as u32,
                b'A'..=b'F' => (10 + (b - b'A')) as u32,
                _ => return Err(self.err("invalid hex digit in \\uXXXX escape")),
            };
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, LeverError> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(self.err("expected '\"' to start JSON string"));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(rest) = self.src.get(self.pos..) {
            let mut chars = rest.chars();
            let Some(ch) = chars.next() else {
                break;
            };
            self.pos += ch.len_utf8();
            if ch == '"' {
                return Ok(out);
            }
            if (ch as u32) < 0x20 {
                return Err(self.err("unescaped control character in JSON string"));
            }
            if ch != '\\' {
                out.push(ch);
                continue;
            }
            let Some(&esc) = self.bytes.get(self.pos) else {
                return Err(self.err("unterminated escape sequence in JSON string"));
            };
            self.pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{08}'),
                b'f' => out.push('\u{0C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let mut cp = self.parse_hex4()?;
                    if (0xD800..=0xDBFF).contains(&cp) {
                        if !self.starts_with("\\u") {
                            return Err(self.err("unpaired high UTF-16 surrogate in JSON string"));
                        }
                        self.pos += 2;
                        let low = self.parse_hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(self.err("invalid low UTF-16 surrogate in JSON string"));
                        }
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                    } else if (0xDC00..=0xDFFF).contains(&cp) {
                        return Err(self.err("unexpected low UTF-16 surrogate in JSON string"));
                    }
                    let Some(decoded) = char::from_u32(cp) else {
                        return Err(self.err("invalid Unicode scalar in \\uXXXX escape"));
                    };
                    out.push(decoded);
                }
                _ => return Err(self.err("invalid escape character in JSON string")),
            }
        }
        Err(self.err("unterminated JSON string"))
    }

    fn parse_bool(&mut self) -> Result<bool, LeverError> {
        self.skip_ws();
        if self.starts_with("true") {
            self.pos += 4;
            Ok(true)
        } else if self.starts_with("false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(self.err("expected JSON boolean"))
        }
    }

    fn skip_number(&mut self) -> Result<(), LeverError> {
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid JSON number")),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(self.err("invalid fraction in JSON number"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(self.err("invalid exponent in JSON number"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(())
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), LeverError> {
        if depth > Self::MAX_DEPTH {
            return Err(self.err("JSON nesting depth exceeds limit (64)"));
        }
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(self.err("unexpected end of JSON input"));
        };
        match b {
            b'"' => {
                let _ = self.parse_string()?;
                Ok(())
            }
            b'{' => {
                self.pos += 1;
                if self.consume(b'}') {
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    if !self.consume(b':') {
                        return Err(self.err("expected ':' in JSON object"));
                    }
                    self.skip_value(depth + 1)?;
                    if self.consume(b',') {
                        continue;
                    }
                    if self.consume(b'}') {
                        return Ok(());
                    }
                    return Err(self.err("expected ',' or '}' in JSON object"));
                }
            }
            b'[' => {
                self.pos += 1;
                if self.consume(b']') {
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    if self.consume(b',') {
                        continue;
                    }
                    if self.consume(b']') {
                        return Ok(());
                    }
                    return Err(self.err("expected ',' or ']' in JSON array"));
                }
            }
            b't' if self.starts_with("true") => {
                self.pos += 4;
                Ok(())
            }
            b'f' if self.starts_with("false") => {
                self.pos += 5;
                Ok(())
            }
            b'n' if self.starts_with("null") => {
                self.pos += 4;
                Ok(())
            }
            b'-' | b'0'..=b'9' => self.skip_number(),
            _ => Err(self.err("unexpected token in JSON value")),
        }
    }

    fn parse_levers_object(&mut self) -> Result<Vec<JsonScalarEntry>, LeverError> {
        if !self.consume(b'{') {
            return Err(self.err("expected '{' for levers JSON object"));
        }
        let mut out = Vec::new();
        if self.consume(b'}') {
            return Ok(out);
        }
        let mut seen_raw = HashSet::new();
        let mut seen_norm = HashSet::new();
        loop {
            let key = self.parse_string()?;
            let norm = normalize_key(&key);
            if !seen_raw.insert(key.clone()) || !seen_norm.insert(norm) {
                return Err(self.err(format!(
                    "duplicate lever key '{key}' in levers JSON object"
                )));
            }
            if !self.consume(b':') {
                return Err(self.err("expected ':' after lever key in JSON object"));
            }
            self.skip_ws();
            let val = match self.bytes.get(self.pos) {
                Some(b'"') => JsonScalar::Str(self.parse_string()?),
                Some(b't' | b'f') => JsonScalar::Bool(self.parse_bool()?),
                _ => {
                    return Err(self.err(format!(
                        "lever '{key}' must have a JSON boolean or string value"
                    )));
                }
            };
            out.push(JsonScalarEntry { key, val });
            if self.consume(b',') {
                continue;
            }
            if self.consume(b'}') {
                return Ok(out);
            }
            return Err(self.err("expected ',' or '}' in levers JSON object"));
        }
    }

    fn parse_kv_cache_object(&mut self) -> Result<Option<String>, LeverError> {
        if !self.consume(b'{') {
            return Err(self.err("'kv_cache' must be a JSON object"));
        }
        let mut dtype = None;
        if self.consume(b'}') {
            return Ok(dtype);
        }
        let mut seen_keys = HashSet::new();
        loop {
            let key = self.parse_string()?;
            if !seen_keys.insert(key.clone()) {
                return Err(self.err(format!("duplicate key '{key}' in kv_cache object")));
            }
            if !self.consume(b':') {
                return Err(self.err("expected ':' in kv_cache object"));
            }
            if key == "dtype" {
                dtype = Some(
                    self.parse_string()
                        .map_err(|_| self.err("'kv_cache.dtype' must be a JSON string"))?,
                );
            } else {
                self.skip_value(2)?;
            }
            if self.consume(b',') {
                continue;
            }
            if self.consume(b'}') {
                return Ok(dtype);
            }
            return Err(self.err("expected ',' or '}' in kv_cache object"));
        }
    }

    fn parse_model_spec(&mut self) -> Result<ModelSpecExtract, LeverError> {
        if !self.consume(b'{') {
            return Err(self.err("expected top-level '{' in model spec JSON"));
        }
        let mut model_id = None;
        let mut kv_dtype = None;
        let mut levers = Vec::new();
        if self.consume(b'}') {
            return Ok((model_id, kv_dtype, levers));
        }
        let mut seen_keys = HashSet::new();
        loop {
            let key = self.parse_string()?;
            if !seen_keys.insert(key.clone()) {
                return Err(self.err(format!(
                    "duplicate top-level key '{key}' in model spec JSON"
                )));
            }
            if !self.consume(b':') {
                return Err(self.err("expected ':' after top-level key in model spec JSON"));
            }
            match key.as_str() {
                "model_id" => {
                    model_id = Some(
                        self.parse_string()
                            .map_err(|_| self.err("'model_id' must be a JSON string"))?,
                    );
                }
                "levers" => {
                    levers = self.parse_levers_object()?;
                }
                "kv_cache" => {
                    kv_dtype = self.parse_kv_cache_object()?;
                }
                _ => self.skip_value(1)?,
            }
            if self.consume(b',') {
                continue;
            }
            if self.consume(b'}') {
                return Ok((model_id, kv_dtype, levers));
            }
            return Err(self.err("expected ',' or '}' in top-level model spec JSON"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_json(payload: &str) {
        let mut p = MiniJsonParser::new(payload);
        p.skip_value(0).expect("valid RFC 8259 JSON payload");
        assert!(p.at_end(), "no trailing tokens in JSON payload");
    }

    #[test]
    fn catalog_integrity_and_exact_counts() {
        let cat = SpeedLevers::catalog();
        assert_eq!(cat.len(), 78);
        assert_eq!(SPEED_LEVER_CATEGORY_COUNT, 9);

        let defaults = SpeedLevers::default();
        let mut names = HashSet::new();
        let mut envs = HashSet::new();
        let mut per_cat = [0usize; 9];
        let mut bools = 0usize;
        let mut enums = 0usize;
        let mut safe = 0usize;
        let mut experimental = 0usize;
        let mut gated = 0usize;

        for (i, d) in cat.iter().enumerate() {
            assert_eq!(d.id.index(), i);
            assert!(names.insert(d.name), "duplicate lever {}", d.name);
            assert!(envs.insert(d.env_var), "duplicate env {}", d.env_var);
            assert!(d.env_var.starts_with("BANZ_LEVER_"));
            assert!(!d.description.is_empty());
            assert!(!d.allowed_values.is_empty());
            assert_eq!(defaults.get_str(d.id), d.default_value);
            assert_eq!(defaults.get_str_by_name(d.name), Some(d.default_value));
            assert!(!defaults.is_overridden(d.id));
            assert!(!d.description.contains('\u{2014}'));
            assert!(!d.description.contains('\u{2013}'));

            per_cat[d.category as usize] += 1;
            match d.value_type {
                LeverType::Bool => bools += 1,
                LeverType::Enum => enums += 1,
            }
            match d.safety {
                LeverSafety::Safe => {
                    safe += 1;
                    assert!(d.gate_reason.is_empty());
                }
                LeverSafety::Experimental => {
                    experimental += 1;
                    match d.value_type {
                        LeverType::Bool => assert_eq!(d.default_value, "false"),
                        LeverType::Enum => assert_eq!(d.default_value, "off"),
                    }
                    assert!(!d.gate_reason.is_empty());
                }
                LeverSafety::HwFaultGated => {
                    gated += 1;
                    assert_eq!(d.default_value, "false");
                    assert!(
                        d.name == "dynamic_edma_wd_ctxt"
                            || d.name == "qwen4_swz_f8"
                            || d.name == "b2b_no_fence",
                        "unexpected HwFaultGated lever {}",
                        d.name
                    );
                    if d.name == "dynamic_edma_wd_ctxt" {
                        assert!(d.gate_reason.contains("SILICON_GATES_PASS3_RECEIPT.md"));
                    } else {
                        assert!(!d.gate_reason.is_empty());
                    }
                }
            }
        }

        assert_eq!(per_cat[LeverCategory::Runtime as usize], 14);
        assert_eq!(per_cat[LeverCategory::Kernels as usize], 14);
        assert_eq!(per_cat[LeverCategory::Mme as usize], 16);
        assert_eq!(per_cat[LeverCategory::Memory as usize], 5);
        assert_eq!(per_cat[LeverCategory::Speculation as usize], 8);
        assert_eq!(per_cat[LeverCategory::Kv as usize], 7);
        assert_eq!(per_cat[LeverCategory::Collectives as usize], 5);
        assert_eq!(per_cat[LeverCategory::Loader as usize], 5);
        assert_eq!(per_cat[LeverCategory::Scheduler as usize], 4);

        assert_eq!(bools, 71);
        assert_eq!(enums, 7);
        assert_eq!(safe, 63);
        assert_eq!(experimental, 12);
        assert_eq!(gated, 3);
        assert_eq!(defaults.overridden_count(), 0);
        assert!(!defaults.static_qman_5edma);
        assert!(!defaults.fused_hc_pre_mix);
        assert!(defaults.prmoe_f8mac);
        assert!(!defaults.qwen4_swz_f8);
        assert!(!defaults.tpc_two_boxes);
        assert!(defaults.resident_hot_swap);
        assert!(defaults.prmoe_fp8_act);
        assert!(defaults.mme_grouped_moe_prefill);
        assert!(defaults.mme_grouped_moe_decode);
        assert!(defaults.mme_longctx_attn);
        assert!(defaults.splitkv_int4_inline);
        assert!(defaults.qo_side_fwht);
        assert!(defaults.batched_dsa_indexer_mme);
        assert!(defaults.decode_compact_elfs);
        assert!(defaults.inner_layer_fusion);
        assert_eq!(defaults.expert_parallel_moe, ExpertParallelMode::Off);
        assert!(defaults.batched_drafter_oncard);
        assert!(!defaults.hugepages_dma);
        // Pass-5 levers (indices 64..75)
        assert!(!defaults.mme_prefill_flash_attn);
        assert!(!defaults.mme_prefill_flash_fp8);
        assert!(!defaults.fwht_k_fp8_mme);
        assert!(!defaults.diag_k_scale_eq);
        assert_eq!(defaults.fp6_weight_unpack, Fp6WeightUnpack::Off);
        assert!(!defaults.edma5_sram_prefetch);
        assert!(!defaults.prmoe_grp8_decode);
        assert!(!defaults.adaptive_spec_depth);
        assert!(!defaults.native_mtp_draft);
        assert!(!defaults.prompt_lookup_spec);
        assert!(defaults.slim_decode_swiglu_elf);
        assert!(defaults.slim_decode_splitkv_short);
        assert!(defaults.validate(ApplyOptions::strict_production()).is_ok());
    }

    #[test]
    fn cli_flags_and_csv_overrides_with_atomic_rollback() {
        let mut l = SpeedLevers::default();
        let args = [
            "--serve",
            "--lever",
            "async_cached_ccb=off",
            "--lever=warm-tpc-icache=false",
            "--bind",
            "127.0.0.1:8080",
            "--levers",
            "sram_lm_head_shortlist=32k,sub4_weight_unpack=nvfp4,drafter_mode=dflash2",
            "--levers=kv_mode=fwht_int4;skip_load_crc=1",
        ];
        let (rest, warns) = l.apply_cli_args(&args, ApplyOptions::default()).unwrap();
        assert_eq!(rest, vec!["--serve", "--bind", "127.0.0.1:8080"]);
        assert!(!l.async_cached_ccb);
        assert!(!l.warm_tpc_icache);
        assert_eq!(l.sram_lm_head_shortlist, ShortlistSize::K32);
        assert_eq!(l.sub4_weight_unpack, Sub4WeightUnpack::Nvfp4);
        assert_eq!(l.drafter_mode, DrafterMode::DFlash2);
        assert_eq!(l.kv_mode, KvMode::FwhtInt4);
        assert!(l.skip_load_crc);
        assert_eq!(l.effective_load_crc_mode(), "skip");
        assert!(!warns.is_empty());
        assert_eq!(l.sources[LeverId::KvMode.index()], LeverSource::Cli);

        // Standalone helper + atomic rollback on unknown key.
        let err = parse_overrides(
            "fast_ar_shm=off,does_not_exist=on",
            &mut l,
            LeverSource::RuntimeApi,
            ApplyOptions::permissive(),
        )
        .unwrap_err();
        assert_eq!(err.kind, LeverErrorKind::UnknownLever);
        assert!(l.fast_ar_shm, "atomic rollback preserved fast_ar_shm");
        assert!(err.to_string().contains("does_not_exist"));

        // Exercise remaining enum variants & serial CRC mode.
        l.parse_overrides(
            "sram_lm_head_shortlist=16k,sub4_weight_unpack=int4,drafter_mode=mtp,\
             kv_mode=pure3bit,reasoning_effort=low,skip_load_crc=off,parallel_load_crc=off",
            LeverSource::Cli,
            ApplyOptions::permissive(),
        )
        .unwrap();
        assert_eq!(l.sram_lm_head_shortlist, ShortlistSize::K16);
        assert_eq!(l.sub4_weight_unpack, Sub4WeightUnpack::Int4);
        assert_eq!(l.drafter_mode, DrafterMode::Mtp);
        assert_eq!(l.kv_mode, KvMode::Pure3Bit);
        assert_eq!(l.kv_mode.bits_per_elem(), 3.125);
        assert_eq!(l.reasoning_effort, ReasoningEffort::Low);
        assert_eq!(l.effective_load_crc_mode(), "serial");
        l.set("sub4_weight_unpack", "mxfp4", LeverSource::Cli, ApplyOptions::permissive())
            .unwrap();
        l.set("drafter_mode", "dspine2", LeverSource::Cli, ApplyOptions::permissive())
            .unwrap();
        l.set("drafter_mode", "dfly2", LeverSource::Cli, ApplyOptions::permissive())
            .unwrap();
        l.set(
            "drafter_mode",
            "prompt_lookup",
            LeverSource::Cli,
            ApplyOptions::permissive(),
        )
        .unwrap();
    }

    #[test]
    fn env_overrides_and_layered_precedence() {
        let spec = r#"{
            "schema_version": 1,
            "model_id": "glm-5.3-flash",
            "kv_cache": {"dtype": "int4_symmetric_group32"},
            "levers": {
                "sram_lm_head_shortlist": "16k",
                "kv_mode": "fwht_int4",
                "reasoning_effort": "xhigh",
                "prmoe_swz_f8": true
            }
        }"#;
        let env = [
            ("PATH", "/usr/bin"),
            ("BANZ_LEVERS", "sram_lm_head_shortlist=off,drafter_mode=dspine2"),
            ("BANZ_LEVER_SRAM_LM_HEAD_SHORTLIST", "32k"),
        ];
        let cli = ["--lever", "drafter_mode=dflash2", "--port", "9000"];

        let (levers, rest, warns) =
            SpeedLevers::resolve_layered(Some(spec), env, &cli, ApplyOptions::permissive())
                .unwrap();
        assert_eq!(rest, vec!["--port", "9000"]);
        assert_eq!(levers.model_id.as_deref(), Some("glm-5.3-flash"));
        assert_eq!(levers.sram_lm_head_shortlist, ShortlistSize::K32);
        assert_eq!(
            levers.sources[LeverId::SramLmHeadShortlist.index()],
            LeverSource::Env
        );
        assert_eq!(levers.drafter_mode, DrafterMode::DFlash2);
        assert_eq!(levers.sources[LeverId::DrafterMode.index()], LeverSource::Cli);
        assert_eq!(
            levers.sources[LeverId::KvMode.index()],
            LeverSource::ModelSpec
        );
        assert_eq!(levers.resolved_reasoning_effort(None), ReasoningEffort::Max);
        assert_eq!(levers.resolved_reasoning_effort_str(None), "max");
        assert_eq!(
            levers.resolved_reasoning_effort_str(Some("qwen4-35b-a3b")),
            "xhigh"
        );
        assert!(warns.iter().any(|w| w.contains("xhigh") && w.contains("max")));

        // Unknown BANZ_LEVER_* fails closed to prevent silent typos.
        let mut l = SpeedLevers::default();
        let err = l
            .apply_env_pairs([("BANZ_LEVER_BOGUS_FLAG", "on")], ApplyOptions::permissive())
            .unwrap_err();
        assert_eq!(err.kind, LeverErrorKind::UnknownLever);
        assert!(err.message.contains("BANZ_LEVER_BOGUS_FLAG"));

        // Safe process env scan works when no invalid BANZ_LEVER_* vars are present.
        let mut proc_l = SpeedLevers::default();
        assert!(proc_l.apply_process_env(ApplyOptions::permissive()).is_ok());
    }

    #[test]
    fn hw_fault_gated_edma_always_rejected_fail_closed() {
        let mut l = SpeedLevers::default();
        assert!(
            l.set(
                "dynamic_edma_wd_ctxt",
                "off",
                LeverSource::Cli,
                ApplyOptions::permissive()
            )
            .is_ok()
        );

        let err = l
            .set(
                "dynamic_edma_wd_ctxt",
                "on",
                LeverSource::Cli,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(err.kind, LeverErrorKind::HwFaultGated);
        assert!(err.message.contains("SILICON_GATES_PASS3_RECEIPT.md"));
        assert!(!err.message.contains("static_qman_5edma"));
        assert!(!l.dynamic_edma_wd_ctxt);

        let qerr = l
            .set("qwen4_swz_f8", "on", LeverSource::Cli, ApplyOptions::permissive())
            .unwrap_err();
        assert_eq!(qerr.kind, LeverErrorKind::HwFaultGated);
        assert!(!l.qwen4_swz_f8);

        let b2b_err = l
            .set("b2b_no_fence", "on", LeverSource::Cli, ApplyOptions::permissive())
            .unwrap_err();
        assert_eq!(b2b_err.kind, LeverErrorKind::HwFaultGated);
        assert!(!l.b2b_no_fence);

        let env_err = l
            .apply_env_pairs(
                [("BANZ_LEVER_DYNAMIC_EDMA_WD_CTXT", "true")],
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(env_err.kind, LeverErrorKind::HwFaultGated);

        let json_err = l
            .merge_model_spec_json(
                r#"{"model_id":"rogue","levers":{"dynamic_edma_wd_ctxt":true}}"#,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(json_err.kind, LeverErrorKind::HwFaultGated);
        assert!(l.model_id.is_none());

        l.dynamic_edma_wd_ctxt = true;
        let val_err = l.validate(ApplyOptions::permissive()).unwrap_err();
        assert_eq!(val_err.kind, LeverErrorKind::HwFaultGated);
        assert!(val_err.message.contains("SILICON_GATES_PASS3_RECEIPT.md"));
    }

    #[test]
    fn experimental_gates_and_4bit_kv_policy() {
        let mut l = SpeedLevers::default();
        // Silicon-proven promoted levers succeed under strict production policy.
        assert!(
            l.set(
                "prmoe_fp8_act",
                "on",
                LeverSource::Cli,
                ApplyOptions::strict_production(),
            )
            .unwrap()
            .is_empty()
        );
        assert!(
            l.set(
                "resident_hot_swap",
                "on",
                LeverSource::Cli,
                ApplyOptions::strict_production(),
            )
            .unwrap()
            .is_empty()
        );
        // Experimental enum lever defaults OFF and allows setting "off" in strict mode.
        assert!(
            l.set(
                "expert_parallel_moe",
                "off",
                LeverSource::Cli,
                ApplyOptions::strict_production(),
            )
            .unwrap()
            .is_empty()
        );
        let e1 = l
            .set(
                "expert_parallel_moe",
                "ep4",
                LeverSource::Cli,
                ApplyOptions::strict_production(),
            )
            .unwrap_err();
        assert_eq!(e1.kind, LeverErrorKind::ExperimentalGated);
        assert_eq!(l.expert_parallel_moe, ExpertParallelMode::Off);
        let ep_bad = l
            .set(
                "expert_parallel_moe",
                "ep16",
                LeverSource::Cli,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(ep_bad.kind, LeverErrorKind::InvalidValue);

        let ep_warns = l
            .set(
                "expert_parallel_moe",
                "ep2",
                LeverSource::Cli,
                ApplyOptions::permissive(),
            )
            .unwrap();
        assert!(!ep_warns.is_empty());
        assert_eq!(l.expert_parallel_moe, ExpertParallelMode::Ep2);
        assert_eq!(
            l.validate(ApplyOptions::strict_production())
                .unwrap_err()
                .kind,
            LeverErrorKind::ExperimentalGated
        );
        l.set(
            "expert_parallel_moe",
            "off",
            LeverSource::Cli,
            ApplyOptions::permissive(),
        )
        .unwrap();

        let e2 = l
            .set(
                "chained_step_ecb",
                "on",
                LeverSource::Cli,
                ApplyOptions::strict_production(),
            )
            .unwrap_err();
        assert_eq!(e2.kind, LeverErrorKind::ExperimentalGated);
        assert!(e2.message.contains("N-2"));

        let warns = l
            .set(
                "chained_step_ecb",
                "on",
                LeverSource::Cli,
                ApplyOptions::permissive(),
            )
            .unwrap();
        assert!(!warns.is_empty());
        assert!(l.validate(ApplyOptions::strict_production()).is_err());

        for bad in [
            "bf16",
            "fp16",
            "fp32",
            "fp8",
            "fp8_e4m3",
            "int8",
            "bit3_qjl1_425",
            "bit3_plus_qjl1",
        ] {
            let err = l
                .set("kv_mode", bad, LeverSource::Cli, ApplyOptions::permissive())
                .unwrap_err();
            assert_eq!(err.kind, LeverErrorKind::KvPolicyViolation);
            assert!(err.message.contains("enforce_4bit_kv_policy"));
        }

        let spec_err = l
            .merge_model_spec_json(
                r#"{"model_id":"legacy","kv_cache":{"dtype":"bf16","block_tokens":128}}"#,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(spec_err.kind, LeverErrorKind::KvPolicyViolation);

        assert_eq!(
            check_kv_dtype_policy("bit3_qjl1_425", true)
                .unwrap_err()
                .kind,
            LeverErrorKind::KvPolicyViolation
        );
        assert!(check_kv_dtype_policy("bit3_qjl1_425", false).is_ok());

        l.set(
            "thinking_always_on",
            "on",
            LeverSource::Cli,
            ApplyOptions::permissive(),
        )
        .unwrap();
        let off_err = l
            .set(
                "reasoning_effort",
                "off",
                LeverSource::Cli,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert!(off_err.message.contains("thinking_always_on"));
    }

    #[test]
    fn endpoint_json_export_and_flat_roundtrip() {
        let mut l = SpeedLevers {
            model_id: Some("glm-5.3-flash".to_string()),
            ..SpeedLevers::default()
        };
        l.parse_overrides(
            "kv_mode=fwht_int4,reasoning_effort=xhigh,warm_tpc_icache=off,\
             sram_lm_head_shortlist=32k,sub4_weight_unpack=int4,\
             drafter_mode=prompt_lookup,chained_step_ecb=on,\
             expert_parallel_moe=ep4,hugepages_dma=on,qo_side_fwht=off",
            LeverSource::Cli,
            ApplyOptions::permissive(),
        )
        .unwrap();

        let flat = l.to_flat_json();
        assert_valid_json(&flat);
        let mut roundtrip = SpeedLevers::default();
        roundtrip
            .merge_levers_json(&flat, LeverSource::RuntimeApi, ApplyOptions::permissive())
            .unwrap();
        assert_eq!(roundtrip.kv_mode, KvMode::FwhtInt4);
        assert_eq!(roundtrip.reasoning_effort, ReasoningEffort::XHigh);
        assert!(!roundtrip.warm_tpc_icache);
        assert_eq!(roundtrip.sram_lm_head_shortlist, ShortlistSize::K32);
        assert_eq!(roundtrip.sub4_weight_unpack, Sub4WeightUnpack::Int4);
        assert_eq!(roundtrip.drafter_mode, DrafterMode::PromptLookup);
        assert!(roundtrip.chained_step_ecb);
        assert_eq!(roundtrip.expert_parallel_moe, ExpertParallelMode::Ep4);
        assert!(roundtrip.hugepages_dma);
        assert!(!roundtrip.qo_side_fwht);
        assert!(!roundtrip.dynamic_edma_wd_ctxt);

        let endpoint = l.to_endpoint_json();
        assert_valid_json(&endpoint);
        assert!(endpoint.contains("\"schema_version\":1"));
        assert!(endpoint.contains("\"lever_count\":78"));
        assert!(endpoint.contains("\"model_id\":\"glm-5.3-flash\""));
        assert!(endpoint.contains("\"resolved_reasoning_effort\":\"max\""));
        assert!(endpoint.contains("\"wire_value\":\"max\""));
        assert!(endpoint.contains(
            "\"safe\":63,\"experimental\":12,\"experimental_enabled\":3,\"hw_fault_gated\":3,\"overridden\":10"
        ));
        assert!(endpoint.contains("SILICON_GATES_PASS3_RECEIPT.md"));
        assert!(!endpoint.contains('\u{2014}'));
        assert!(!endpoint.contains('\u{2013}'));

        let compact = l.to_json(false);
        assert_valid_json(&compact);
        assert!(compact.len() < endpoint.len());
    }

    #[test]
    fn merges_shipped_qwen4_and_glm53_specs() {
        let env_root = std::env::var("BANZ_REPO_ROOT").ok();
        for fname in ["qwen4_35b_a3b.json", "glm53_flash.json"] {
            let mut candidates: Vec<String> = Vec::new();
            if let Some(ref root) = env_root
                && !root.is_empty()
            {
                candidates.push(format!("{root}/models/{fname}"));
            }
            candidates.push(format!("../models/{fname}"));
            candidates.push(format!("models/{fname}"));
            candidates.push(format!("../../models/{fname}"));
            if let Some(content) = candidates
                .iter()
                .find_map(|p| std::fs::read_to_string(p).ok())
            {
                let mut l = SpeedLevers::default();
                l.merge_model_spec_json(&content, ApplyOptions::strict_production())
                    .expect("shipped model JSON merges cleanly");
                assert!(l.model_id.is_some());
                assert!(!l.tpc_two_boxes);
                assert!(l.prmoe_fp8_act);
                assert!(l.resident_hot_swap);
                assert!(l.mme_grouped_moe_prefill);
                assert!(l.qo_side_fwht);
                if l.model_id.as_deref() == Some("glm-5.3-flash") {
                    assert!(!l.splitkv_int4_inline);
                    assert!(l.hugepages_dma);
                } else {
                    assert!(l.splitkv_int4_inline);
                    assert!(!l.hugepages_dma);
                }
            }
        }

        let mut l = SpeedLevers::default();
        assert_eq!(
            l.merge_levers_json(r#"{"kv_mode":true}"#, LeverSource::ModelSpec, ApplyOptions::default())
                .unwrap_err()
                .kind,
            LeverErrorKind::InvalidValue
        );
        assert_eq!(
            l.merge_levers_json(
                r#"{"async_cached_ccb":true} trailing"#,
                LeverSource::ModelSpec,
                ApplyOptions::default()
            )
            .unwrap_err()
            .kind,
            LeverErrorKind::JsonParseError
        );
    }

    #[test]
    fn opus_audit_p1_and_p2_regression_guards() {
        // P1-3: model spec cannot disable its own 4-bit KV policy check.
        let mut l = SpeedLevers::default();
        let self_disable_bf16 = l
            .merge_model_spec_json(
                r#"{"model_id":"sneaky","levers":{"enforce_4bit_kv_policy":false},"kv_cache":{"dtype":"bf16"}}"#,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(self_disable_bf16.kind, LeverErrorKind::KvPolicyViolation);
        assert!(l.enforce_4bit_kv_policy);
        assert!(l.model_id.is_none());

        let self_disable_only = l
            .merge_model_spec_json(
                r#"{"model_id":"sneaky2","kv_cache":{"dtype":"int4_symmetric_group32"},"levers":{"enforce_4bit_kv_policy":false}}"#,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(self_disable_only.kind, LeverErrorKind::KvPolicyViolation);
        assert!(self_disable_only.message.contains("model spec JSON cannot disable"));
        assert!(l.enforce_4bit_kv_policy);

        // Pre-disabled via CLI/RuntimeApi still permits diagnostic spec merge.
        let mut diag = SpeedLevers::default();
        diag.set(
            "enforce_4bit_kv_policy",
            "off",
            LeverSource::Cli,
            ApplyOptions::permissive(),
        )
        .unwrap();
        assert!(
            diag.merge_model_spec_json(
                r#"{"model_id":"diag","kv_cache":{"dtype":"bf16"},"levers":{"enforce_4bit_kv_policy":false}}"#,
                ApplyOptions::permissive(),
            )
            .is_ok()
        );

        // P1-4: duplicate JSON keys rejected identically across model_spec, kv_cache, and levers.
        let dup_kv = l
            .merge_model_spec_json(
                r#"{"kv_cache":{"dtype":"bf16"},"kv_cache":{}}"#,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(dup_kv.kind, LeverErrorKind::JsonParseError);
        assert!(dup_kv.message.contains("duplicate top-level key 'kv_cache'"));

        let dup_levers = l
            .merge_model_spec_json(
                r#"{"levers":{"warm_tpc_icache":false},"levers":{"warm_tpc_icache":true}}"#,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(dup_levers.kind, LeverErrorKind::JsonParseError);
        assert!(dup_levers.message.contains("duplicate top-level key 'levers'"));

        let dup_dtype = l
            .merge_model_spec_json(
                r#"{"kv_cache":{"dtype":"bf16","dtype":"int4"}}"#,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(dup_dtype.kind, LeverErrorKind::JsonParseError);
        assert!(dup_dtype.message.contains("duplicate key 'dtype'"));

        let dup_lever_key = l
            .merge_levers_json(
                r#"{"warm_tpc_icache":true,"warm_tpc_icache":false}"#,
                LeverSource::ModelSpec,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(dup_lever_key.kind, LeverErrorKind::JsonParseError);
        assert!(dup_lever_key.message.contains("duplicate lever key"));

        let dup_lever_alias = l
            .merge_levers_json(
                r#"{"warm_tpc_icache":true,"warm-tpc-icache":false}"#,
                LeverSource::ModelSpec,
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(dup_lever_alias.kind, LeverErrorKind::JsonParseError);

        // P1-5: non-UTF-8 unrelated env vars are skipped via OsString without panicking;
        // non-UTF-8 value on a BANZ_LEVER_* key fails closed cleanly.
        #[cfg(windows)]
        let invalid_os = {
            use std::os::windows::ffi::OsStringExt;
            OsString::from_wide(&[0xD800])
        };
        #[cfg(unix)]
        let invalid_os = {
            use std::os::unix::ffi::OsStringExt;
            OsString::from_vec(vec![0xFF, 0xFE])
        };

        let mut env_l = SpeedLevers::default();
        env_l
            .apply_env_os_pairs(
                vec![
                    (invalid_os.clone(), OsString::from("ignored")),
                    (OsString::from("UNRELATED_BIN_VAR"), invalid_os.clone()),
                    (OsString::from("BANZ_LEVER_KV_MODE"), OsString::from("fwht_int4")),
                ],
                ApplyOptions::permissive(),
            )
            .expect("unrelated non-UTF-8 env vars must be skipped");
        assert_eq!(env_l.kv_mode, KvMode::FwhtInt4);

        let bad_val_err = env_l
            .apply_env_os_pairs(
                vec![(OsString::from("BANZ_LEVER_KV_MODE"), invalid_os)],
                ApplyOptions::permissive(),
            )
            .unwrap_err();
        assert_eq!(bad_val_err.kind, LeverErrorKind::InvalidValue);
        assert!(bad_val_err.message.contains("not valid UTF-8"));

        // P2 #4: repo-qualified GLM model IDs match case-insensitively on final segment.
        assert!(is_glm_model_id("zai-org/GLM-5.3-Flash"));
        assert!(is_glm_model_id("zai-org/GLM-5.3-Flash/"));
        assert!(is_glm_model_id("org/sub/glm53_flash"));
        assert!(!is_glm_model_id("glm-org/qwen4-35b-a3b"));
        assert!(!is_glm_model_id("/"));

        // P2 #5: Some("") and whitespace fall back to bound model_id (matching C++).
        let mut eff = SpeedLevers {
            model_id: Some("zai-org/GLM-5.3-Flash".to_string()),
            ..SpeedLevers::default()
        };
        eff.set(
            "reasoning_effort",
            "xhigh",
            LeverSource::Cli,
            ApplyOptions::permissive(),
        )
        .unwrap();
        assert_eq!(eff.resolved_reasoning_effort_str(None), "max");
        assert_eq!(eff.resolved_reasoning_effort_str(Some("")), "max");
        assert_eq!(eff.resolved_reasoning_effort_str(Some("   ")), "max");
        assert_eq!(
            eff.resolved_reasoning_effort_str(Some("zai-org/GLM-5.3-Flash")),
            "max"
        );
        assert_eq!(
            eff.resolved_reasoning_effort_str(Some("Qwen/Qwen4-35B-A3B")),
            "xhigh"
        );
    }

    #[test]
    fn pass5_12_levers_safety_enum_and_backward_compat() {
        let mut l = SpeedLevers::default();
        for safe_name in [
            "prmoe_grp8_decode",
            "adaptive_spec_depth",
            "prompt_lookup_spec",
            "mme_prefill_flash_attn",
            "prefix_prefill_skip",
            "direct_scaleup_nic",
        ] {
            let w = l
                .set(safe_name, "on", LeverSource::Cli, ApplyOptions::strict_production())
                .unwrap();
            assert!(w.is_empty(), "unexpected warning for {safe_name}: {w:?}");
        }
        for slim_name in ["slim_decode_swiglu_elf", "slim_decode_splitkv_short"] {
            assert!(
                l.set(slim_name, "off", LeverSource::Cli, ApplyOptions::strict_production())
                    .unwrap()
                    .is_empty()
            );
            assert!(
                l.set(slim_name, "on", LeverSource::Cli, ApplyOptions::strict_production())
                    .unwrap()
                    .is_empty()
            );
        }
        for exp_bool in [
            "mme_prefill_flash_fp8",
            "fwht_k_fp8_mme",
            "diag_k_scale_eq",
            "edma5_sram_prefetch",
            "native_mtp_draft",
        ] {
            let err = l
                .set(exp_bool, "on", LeverSource::Cli, ApplyOptions::strict_production())
                .unwrap_err();
            assert_eq!(err.kind, LeverErrorKind::ExperimentalGated);
            let warns = l
                .set(exp_bool, "on", LeverSource::Cli, ApplyOptions::permissive())
                .unwrap();
            assert!(!warns.is_empty());
        }
        assert!(
            l.set(
                "fp6_weight_unpack",
                "off",
                LeverSource::Cli,
                ApplyOptions::strict_production()
            )
            .unwrap()
            .is_empty()
        );
        assert_eq!(
            l.set(
                "fp6_weight_unpack",
                "fp6_e3m2",
                LeverSource::Cli,
                ApplyOptions::strict_production()
            )
            .unwrap_err()
            .kind,
            LeverErrorKind::ExperimentalGated
        );
        let fp6_w = l
            .set(
                "fp6_weight_unpack",
                "fp6-e3m2",
                LeverSource::Cli,
                ApplyOptions::permissive(),
            )
            .unwrap();
        assert!(!fp6_w.is_empty());
        assert_eq!(l.fp6_weight_unpack, Fp6WeightUnpack::Fp6E3m2);
        l.set(
            "fp6_weight_unpack",
            "int6",
            LeverSource::Cli,
            ApplyOptions::permissive(),
        )
        .unwrap();
        assert_eq!(l.fp6_weight_unpack, Fp6WeightUnpack::Int6);
        assert_eq!(
            l.set(
                "fp6_weight_unpack",
                "fp5",
                LeverSource::Cli,
                ApplyOptions::permissive()
            )
            .unwrap_err()
            .kind,
            LeverErrorKind::InvalidValue
        );
        let flat = l.to_flat_json();
        let mut rt = SpeedLevers::default();
        rt.merge_levers_json(&flat, LeverSource::RuntimeApi, ApplyOptions::permissive())
            .unwrap();
        assert_eq!(rt.fp6_weight_unpack, Fp6WeightUnpack::Int6);
        assert!(rt.mme_prefill_flash_attn);
        assert!(rt.mme_prefill_flash_fp8);
        assert!(rt.fwht_k_fp8_mme);
        assert!(rt.diag_k_scale_eq);
        assert!(rt.edma5_sram_prefetch);
        assert!(rt.prmoe_grp8_decode);
        assert!(rt.adaptive_spec_depth);
        assert!(rt.native_mtp_draft);
        assert!(rt.prompt_lookup_spec);
        assert!(rt.slim_decode_swiglu_elf);
        assert!(rt.slim_decode_splitkv_short);
        assert!(!rt.dynamic_edma_wd_ctxt);
        assert!(rt.enforce_4bit_kv_policy);
        assert_eq!(rt.sub4_weight_unpack, Sub4WeightUnpack::Off);

        // sub4_weight_unpack is Experimental (full FP8 weights policy lock).
        let mut s4 = SpeedLevers::default();
        assert!(
            s4.set(
                "sub4_weight_unpack",
                "off",
                LeverSource::Cli,
                ApplyOptions::strict_production()
            )
            .unwrap()
            .is_empty()
        );
        for mode in ["int4", "mxfp4", "nvfp4"] {
            assert_eq!(
                s4.set(
                    "sub4_weight_unpack",
                    mode,
                    LeverSource::Cli,
                    ApplyOptions::strict_production()
                )
                .unwrap_err()
                .kind,
                LeverErrorKind::ExperimentalGated
            );
            assert_eq!(s4.sub4_weight_unpack, Sub4WeightUnpack::Off);
        }
        assert_eq!(
            s4.merge_model_spec_json(
                r#"{"model_id":"sneaky-sub4","levers":{"sub4_weight_unpack":"nvfp4"}}"#,
                ApplyOptions::strict_production()
            )
            .unwrap_err()
            .kind,
            LeverErrorKind::ExperimentalGated
        );
        assert_eq!(
            s4.apply_env_pairs(
                [("BANZ_LEVER_SUB4_WEIGHT_UNPACK", "mxfp4")],
                ApplyOptions::strict_production()
            )
            .unwrap_err()
            .kind,
            LeverErrorKind::ExperimentalGated
        );
        let s4_w = s4
            .set(
                "sub4_weight_unpack",
                "int4",
                LeverSource::Cli,
                ApplyOptions::permissive(),
            )
            .unwrap();
        assert!(!s4_w.is_empty());
        assert_eq!(s4.sub4_weight_unpack, Sub4WeightUnpack::Int4);
        assert_eq!(
            s4.validate(ApplyOptions::strict_production())
                .unwrap_err()
                .kind,
            LeverErrorKind::ExperimentalGated
        );
    }
}
