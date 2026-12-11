// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Unified Toggleable Speed Lever Registry & Model-Spec Override System.

#include "banz/speed_levers.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <stdlib.h>
#elif defined(__APPLE__)
#include <crt_externs.h>
#else
extern char** environ;
#endif

namespace banz {
namespace {

constexpr std::string_view kEdmaFaultMessage =
    "lever 'dynamic_edma_wd_ctxt' is hardware-fault-gated (HwFaultGated) on Intel Gaudi 2: "
    "Dynamic ECB EdmaWdCtxt triggers EDMA0..2_CORE HBW Read RRESP / Write BRESP faults due to "
    "missing companion Static QMAN SRC/DST_BASE setup (see SILICON_GATES_PASS3_RECEIPT.md, "
    "Gate C-WD). Keep disabled (TPC/PDMA copy paths are default).";

constexpr std::string_view kEdmaGateReason =
    "Triggers EDMA0..2_CORE HBW Read RRESP / Write BRESP faults on Gaudi 2 "
    "(SILICON_GATES_PASS3_RECEIPT.md, Gate C-WD); always rejected fail-closed.";

constexpr std::string_view kQwen4SwzF8NoGoMessage =
    "lever 'qwen4_swz_f8' is hardware-fault/no-go-gated (HwFaultGated) on Qwen4: "
    "SWZ256 weight layout is incompatible with live Qwen4 MoE kernels and permanently locked off. "
    "Use 'prmoe_f8mac=on' for native FP8 per-route MoE GEMV.";

constexpr std::string_view kQwen4SwzF8GateReason =
    "Qwen4 SWZ256 MoE layout is NO-GO (incompatible with live FP8 per-route MoE kernels); "
    "always rejected fail-closed.";

constexpr std::string_view kB2bNoFenceNoGoMessage =
    "lever 'b2b_no_fence' is hardware-fault/no-go-gated (HwFaultGated) on Intel Gaudi 2: "
    "unfenced ALLOC_BARRIER_V2 (b2b_exec_with_no_fence=1) causes silent compute race / output corruption "
    "and is permanently disabled across all models.";

constexpr std::string_view kB2bNoFenceGateReason =
    "Unfenced ALLOC_BARRIER_V2 (b2b_exec_with_no_fence=1) causes silent compute race on Gaudi 2; "
    "always rejected fail-closed.";

const std::array<LeverDescriptor, kSpeedLeverCount> kCatalog = {{
    // --- runtime (14) ---
    {LeverId::AsyncCachedCcb, "async_cached_ccb", "BANZ_LEVER_ASYNC_CACHED_CCB",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Single-doorbell cached host-ECB/CCB submission on the compute stream.", ""},
    {LeverId::WarmTpcIcache, "warm_tpc_icache", "BANZ_LEVER_WARM_TPC_ICACHE",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Keep the 64 KiB TPC I-cache warm across dispatches; invalidate only on ELF epoch change.", ""},
    {LeverId::BarrierCollapse, "barrier_collapse", "BANZ_LEVER_BARRIER_COLLAPSE",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Collapse serial barriers into smart {MME|TPC} overlap barrier groups (Qwen4-only; no-op on GLM-5.3).", ""},
    {LeverId::B2bNoFence, "b2b_no_fence", "BANZ_LEVER_B2B_NO_FENCE",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::HwFaultGated, "false", "off",
     "Unfenced ALLOC_BARRIER_V2 bit 25 (b2b_exec_with_no_fence=1; permanently locked off for Gaudi 2 safety).",
     kB2bNoFenceGateReason},
    {LeverId::EcbCmdSfg, "ecb_cmd_sfg", "BANZ_LEVER_ECB_CMD_SFG",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Emit ECB_CMD_SFG mid-layer external signals for zero-host-wait chaining (Qwen4-only; no-op on GLM-5.3).", ""},
    {LeverId::HighPriorityStream, "high_priority_stream", "BANZ_LEVER_HIGH_PRIORITY_STREAM",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Route decode compute stream submissions to the high-priority ARC queue.", ""},
    {LeverId::RawFenceSpin, "raw_fence_spin", "BANZ_LEVER_RAW_FENCE_SPIN",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Poll volatile 64-bit host_fence_counters directly in userspace (~2 ns) instead of ioctl.", ""},
    {LeverId::Depth2EnqueueAhead, "depth2_enqueue_ahead", "BANZ_LEVER_DEPTH2_ENQUEUE_AHEAD",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Double-buffered flight_slot 0/1 Depth-2 async enqueue-ahead host pipeline.", ""},
    {LeverId::TwoLaneDirectwave, "two_lane_directwave", "BANZ_LEVER_TWO_LANE_DIRECTWAVE",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Experimental, "false", "on,off",
     "Two-lane DirectWave draft and verify overlap across dual streams (monotonic shared-SO-set SOB probe).",
     "Experimental: pending live dual-stream SOB silicon validation."},
    {LeverId::ChainedStepEcb, "chained_step_ecb", "BANZ_LEVER_CHAINED_STEP_ECB",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Experimental, "false", "on,off",
     "Whole-step single-doorbell chained ARC ECB execution image (Qwen4-only; no-op on GLM-5.3).",
     "Experimental: default OFF until N-2 producer-ordinal threshold is live verified."},
    {LeverId::TpcTwoBoxes, "tpc_two_boxes", "BANZ_LEVER_TPC_TWO_BOXES",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Enable ARC tpc_wd_ctxt_t::enable_two_boxes (default OFF: exact 1-box-per-TPC is faster on Gaudi 2).", ""},
    {LeverId::ResidentHotSwap, "resident_hot_swap", "BANZ_LEVER_RESIDENT_HOT_SWAP",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Keep .bnzw weight arena resident in HBM while hot-reloading TPC ELFs (live-verified 3.98 ms 28-ELF swap).", ""},
    {LeverId::Tdp600wLock, "tdp_600w_lock", "BANZ_LEVER_TDP_600W_LOCK",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Lock HL-225 OAM cards to 600W P0 TDP via HLML for stable sustained clocks.", ""},
    {LeverId::LeanNuma1Pin, "lean_numa1_pin", "BANZ_LEVER_LEAN_NUMA1_PIN",
     LeverCategory::Runtime, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Pin Node A rank workers, FastArShm SHM, and Engram host DDR to card-local NUMA 1.", ""},

    // --- kernels (8) ---
    {LeverId::PrmoeSwzF8, "prmoe_swz_f8", "BANZ_LEVER_PRMOE_SWZ_F8",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Deprecated alias for prmoe_f8mac (GLM) / split from locked-off qwen4_swz_f8 (Wave 9).", ""},
    {LeverId::PrmoeExpertDedup, "prmoe_expert_dedup", "BANZ_LEVER_PRMOE_EXPERT_DEDUP",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Experimental, "false", "on,off",
     "Group batched MoE routes sharing an expert to reuse loaded FP8 weight tiles in registers.",
     "Experimental: batched route-grouping kernel path under active tuning."},
    {LeverId::PrmoeFp8Act, "prmoe_fp8_act", "BANZ_LEVER_PRMOE_FP8_ACT",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Quantize per-route MoE activations to FP8 (fp8_fmt=1; live-verified 1.43-1.78x via banz_prmoe_f8mac_fast.o).", ""},
    {LeverId::FusedHcPostNorm, "fused_hc_post_norm", "BANZ_LEVER_FUSED_HC_POST_NORM",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Fuse 4-stream hyper-connection post-mix with RMSNorm in one TPC pass.", ""},
    {LeverId::FusedHcPreMix, "fused_hc_pre_mix", "BANZ_LEVER_FUSED_HC_PRE_MIX",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Fuse 4-stream hyper-connection pre-mix / collapse to eliminate standalone residual passes.", ""},
    {LeverId::GdnDiagInv16, "gdn_diag_inv16", "BANZ_LEVER_GDN_DIAG_INV16",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Use 16x16 lower-triangular diagonal block inverse TPC kernel for GDN chunked prefill.", ""},
    {LeverId::KdaPrefillCausal, "kda_prefill_causal", "BANZ_LEVER_KDA_PREFILL_CAUSAL",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Use causal upper-triangular-skip decay-dot TPC kernel for KDA prefill (Gate A2 verified).", ""},
    {LeverId::PleHostPdmaOverlap, "ple_host_pdma_overlap", "BANZ_LEVER_PLE_HOST_PDMA_OVERLAP",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Overlap async pdma_tx0 host-DDR PLE/Engram N-gram row prefetch with prior-layer compute.", ""},

    // --- mme (7) ---
    {LeverId::OcpFp8Div2, "ocp_fp8_div2", "BANZ_LEVER_OCP_FP8_DIV2",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Load-time SIMD halving of OCP E4M3FN weights (exact for exp >= 2 normals; RNE on subnormals, scale *= 2).", ""},
    {LeverId::DenseFp8143, "dense_fp8_143", "BANZ_LEVER_DENSE_FP8_143",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Run dense linear projections on MME in native FP8_143 per permanent FP8/4-bit weight policy.", ""},
    {LeverId::LmHeadFp8143, "lm_head_fp8_143", "BANZ_LEVER_LM_HEAD_FP8_143",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Run final lm_head vocabulary projection on MME in native FP8_143.", ""},
    {LeverId::MmeRmwBf16Add, "mme_rmw_bf16_add", "BANZ_LEVER_MME_RMW_BF16_ADD",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Use MME AXI hardware RMW BF16 ADD (USER_DATA = 0x03F0340Du; Gate D1 bit-exact).", ""},
    {LeverId::MmeDualOut03ff, "mme_dual_out_03ff", "BANZ_LEVER_MME_DUAL_OUT_03FF",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Use MME dual-output Cout0+Cout1 with non-aliasing mask 0x03FF (never broken 0x63FF; Gate D2).", ""},
    {LeverId::SramLmHeadShortlist, "sram_lm_head_shortlist", "BANZ_LEVER_SRAM_LM_HEAD_SHORTLIST",
     LeverCategory::Mme, LeverType::Enum, LeverSafety::Safe, "off", "off,16k,32k",
     "Pin hot-token FP8 lm_head shortlist rows inside the 48 MiB on-chip SRAM arena.", ""},
    {LeverId::Sub4WeightUnpack, "sub4_weight_unpack", "BANZ_LEVER_SUB4_WEIGHT_UNPACK",
     LeverCategory::Mme, LeverType::Enum, LeverSafety::Experimental, "off", "off,int4,mxfp4,nvfp4",
     "On-the-fly 24-TPC 4-bit weight unpack straight into 48 MiB SRAM (bit-exact Pass 2).",
     "Experimental: full FP8 weights policy lock; sub-4-bit weight unpack requires explicit allow_experimental opt-in."},

    // --- memory (4) ---
    {LeverId::SramArenaPersist, "sram_arena_persist", "BANZ_LEVER_SRAM_ARENA_PERSIST",
     LeverCategory::Memory, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Maintain persistent 48 MiB on-chip SRAM arena above the 64 KiB bottom guard.", ""},
    {LeverId::SramHotExpertPin, "sram_hot_expert_pin", "BANZ_LEVER_SRAM_HOT_EXPERT_PIN",
     LeverCategory::Memory, LeverType::Bool, LeverSafety::Experimental, "false", "on,off",
     "Pin frequently routed MoE expert tiles in SRAM banks when arena headroom allows.",
     "Experimental: model-dependent SRAM budget tuning still in progress."},
    {LeverId::StaticQman5edma, "static_qman_5edma", "BANZ_LEVER_STATIC_QMAN_5EDMA",
     LeverCategory::Memory, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Use 5 compute_edma engines via Static QMAN (COMMIT=0x80000001u) for HBM-to-SRAM prefetch (Gate C1/C2).", ""},
    {LeverId::DynamicEdmaWdCtxt, "dynamic_edma_wd_ctxt", "BANZ_LEVER_DYNAMIC_EDMA_WD_CTXT",
     LeverCategory::Memory, LeverType::Bool, LeverSafety::HwFaultGated, "false", "off",
     "Dynamic ECB EdmaWdCtxt ping-pong (blocked fail-closed on Gaudi 2; keep disabled).",
     kEdmaGateReason},

    // --- speculation (4) ---
    {LeverId::DrafterMode, "drafter_mode", "BANZ_LEVER_DRAFTER_MODE",
     LeverCategory::Speculation, LeverType::Enum, LeverSafety::Safe, "off",
     "off,mtp,dflash2,dspine2,dfly2,prompt_lookup",
     "Speculative decoding drafter backend (off until drafter weights or prompt lookup are enabled).", ""},
    {LeverId::Dflash2EarlyTapOverlap, "dflash2_early_tap_overlap", "BANZ_LEVER_DFLASH2_EARLY_TAP_OVERLAP",
     LeverCategory::Speculation, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Tap early target hidden layers to overlap DFlash2 drafting with tail target layers.",
     ""},
    {LeverId::AdaptiveCurveK, "adaptive_curve_k", "BANZ_LEVER_ADAPTIVE_CURVE_K",
     LeverCategory::Speculation, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Online CurveK throughput-curve estimator adapting draft width K(B) to batch size.", ""},
    {LeverId::PleConvSpecRollback, "ple_conv_spec_rollback", "BANZ_LEVER_PLE_CONV_SPEC_ROLLBACK",
     LeverCategory::Speculation, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Atomic (1+K) CoW state snapshot and rollback across KDA/GDN/PLE Conv1d and KV cache.", ""},

    // --- kv (4) ---
    {LeverId::KvMode, "kv_mode", "BANZ_LEVER_KV_MODE",
     LeverCategory::Kv, LeverType::Enum, LeverSafety::Safe, "int4", "int4,fwht_int4,pure3bit",
     "Active <= 4-bit paged KV cache codec (symmetric INT4, TurboQuant FWHT INT4, or 3-bit FWHT).", ""},
    {LeverId::Enforce4bitKvPolicy, "enforce_4bit_kv_policy", "BANZ_LEVER_ENFORCE_4BIT_KV_POLICY",
     LeverCategory::Kv, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Permanent <= 4-bit KV policy clamp rejecting > 4.0 b/elem modes such as bf16 or bit3_qjl1_425.", ""},
    {LeverId::CascadePrefixAttn, "cascade_prefix_attn", "BANZ_LEVER_CASCADE_PREFIX_ATTN",
     LeverCategory::Kv, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Two-stage shared-prefix cascade attention over resident INT4 KV blocks.",
     ""},
    {LeverId::PrefixPrefillSkip, "prefix_prefill_skip", "BANZ_LEVER_PREFIX_PREFILL_SKIP",
     LeverCategory::Kv, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Skip prefill compute on exact matched prefix KV checkpoints (promoted Safe in Wave 9).",
     ""},

    // --- collectives (4) ---
    {LeverId::FastArShm, "fast_ar_shm", "BANZ_LEVER_FAST_AR_SHM",
     LeverCategory::Collectives, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "PCIe-SHM AVX-512 FastArShm AllReduce for messages <= 512 KiB/rank (Gate 2 bit-exact).", ""},
    {LeverId::PdmaTxBf16Add, "pdma_tx_bf16_add", "BANZ_LEVER_PDMA_TX_BF16_ADD",
     LeverCategory::Collectives, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Use pdma_tx0 hardware in-flight H2D BF16 ADD reduction (Gate D3 bit-exact, 0.0 us overhead).", ""},
    {LeverId::SplitHalfMmeAr, "split_half_mme_ar", "BANZ_LEVER_SPLIT_HALF_MME_AR",
     LeverCategory::Collectives, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Micro-pipeline split-half O_proj / MoE_down MME compute with FastArShm reduction.",
     ""},
    {LeverId::DirectScaleupNic, "direct_scaleup_nic", "BANZ_LEVER_DIRECT_SCALEUP_NIC",
     LeverCategory::Collectives, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Direct 2.1 Tbps RoCEv2 scale-up NIC AllReduce for multi-card TP4/TP8 (promoted Safe in Wave 9).",
     ""},

    // --- loader (4) ---
    {LeverId::SkipLoadCrc, "skip_load_crc", "BANZ_LEVER_SKIP_LOAD_CRC",
     LeverCategory::Loader, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Skip per-tensor CRC32 during .bnzw load for maximum warm speed (2.10 s / 18.87 GB/s in Gate E).", ""},
    {LeverId::ParallelLoadCrc, "parallel_load_crc", "BANZ_LEVER_PARALLEL_LOAD_CRC",
     LeverCategory::Loader, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Verify .bnzw tensor CRC32 across <= 8 worker threads (6.03 s vs 26.14 s serial in Gate E).", ""},
    {LeverId::LoadOdirect, "load_odirect", "BANZ_LEVER_LOAD_ODIRECT",
     LeverCategory::Loader, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Use O_DIRECT aligned reads for cold NVMe .bnzw loads (6.50 s in Gate E, avoids page-cache thrash).", ""},
    {LeverId::Pdma4mibDoubleBuf, "pdma_4mib_double_buf", "BANZ_LEVER_PDMA_4MIB_DOUBLE_BUF",
     LeverCategory::Loader, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Double-buffered 4 MiB PDMA H2D staging ring (~100% PCIe Gen4 x16 throughput).", ""},

    // --- scheduler (4) ---
    {LeverId::NanoflowMixedStep, "nanoflow_mixed_step", "BANZ_LEVER_NANOFLOW_MIXED_STEP",
     LeverCategory::Scheduler, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Bucketed mixed prefill+decode micro-batching with active-decode tier caps.", ""},
    {LeverId::ThinkingAlwaysOn, "thinking_always_on", "BANZ_LEVER_THINKING_ALWAYS_ON",
     LeverCategory::Scheduler, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Force reasoning/thinking mode enabled on every request.", ""},
    {LeverId::PreserveThinking, "preserve_thinking", "BANZ_LEVER_PRESERVE_THINKING",
     LeverCategory::Scheduler, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Preserve prior-turn reasoning traces across multi-turn chats (clear_thinking=false on GLM).", ""},
    {LeverId::ReasoningEffort, "reasoning_effort", "BANZ_LEVER_REASONING_EFFORT",
     LeverCategory::Scheduler, LeverType::Enum, LeverSafety::Safe, "high", "high,xhigh,max,low",
     "Default reasoning effort (high/xhigh/max/low; auto-maps xhigh -> max on GLM models).", ""},

    // --- Pass-3 levers (11, indices 53..63) ---
    {LeverId::MmeGroupedMoePrefill, "mme_grouped_moe_prefill", "BANZ_LEVER_MME_GROUPED_MOE_PREFILL",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Run routed MoE prefill on MME matrix engine with grouped tiles (threshold tunable via moe_mme_min_tokens=32..256).", ""},
    {LeverId::MmeGroupedMoeDecode, "mme_grouped_moe_decode", "BANZ_LEVER_MME_GROUPED_MOE_DECODE",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Route high-batch MoE decode (B >= 8 or q >= 8) to MME grouped FP8xFP8 when faster than TPC GEMV.", ""},
    {LeverId::MmeLongctxAttn, "mme_longctx_attn", "BANZ_LEVER_MME_LONGCTX_ATTN",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Run long-context attention (Q@K^T and P@V) via tiled SRAM INT4-unpack + MME matrix engine to bypass TPC VPU pipeline stall.", ""},
    {LeverId::SplitkvInt4Inline, "splitkv_int4_inline", "BANZ_LEVER_SPLITKV_INT4_INLINE",
     LeverCategory::Kv, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Use 24-TPC inline-INT4 Split-KV attention (-DSKV_NO_L0CS, Mode 0 GQA / Mode 1 shared-latent MLA, drops BF16 KV dequant scratch).", ""},
    {LeverId::QoSideFwht, "qo_side_fwht", "BANZ_LEVER_QO_SIDE_FWHT",
     LeverCategory::Kv, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Apply orthogonal FWHT-128 on Q and O vectors instead of cached K/V (1,841x rotation overhead reduction).", ""},
    {LeverId::BatchedDsaIndexerMme, "batched_dsa_indexer_mme", "BANZ_LEVER_BATCHED_DSA_INDEXER_MME",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Batch multi-user DSA lightning sparse indexer projections and scoring on MME with optional FP8 compressed kpool.", ""},
    {LeverId::DecodeCompactElfs, "decode_compact_elfs", "BANZ_LEVER_DECODE_COMPACT_ELFS",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Load < 32 KiB decode-only specialized TPC ELFs to prevent 64 KiB L1 I-cache thrashing across back-to-back ops.", ""},
    {LeverId::InnerLayerFusion, "inner_layer_fusion", "BANZ_LEVER_INNER_LAYER_FUSION",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Enable fused inner-layer norm/quant/residual kernels and PreparedChain barrier-epoch snapshots.", ""},
    {LeverId::ExpertParallelMoe, "expert_parallel_moe", "BANZ_LEVER_EXPERT_PARALLEL_MOE",
     LeverCategory::Collectives, LeverType::Enum, LeverSafety::Experimental, "off", "off,ep2,ep4,ep8",
     "Shard MoE experts across ranks via Expert Parallelism all-to-all for wider GEMM tiles.",
     "Experimental: pending multi-card EP all-to-all silicon parity receipt."},
    {LeverId::BatchedDrafterOncard, "batched_drafter_oncard", "BANZ_LEVER_BATCHED_DRAFTER_ONCARD",
     LeverCategory::Speculation, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Batch multi-user speculative drafting (B > 1) with on-card mtp_verify_advance zero-host-sync rollback.", ""},
    {LeverId::HugepagesDma, "hugepages_dma", "BANZ_LEVER_HUGEPAGES_DMA",
     LeverCategory::Loader, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Opt-in MADV_HUGEPAGE / MAP_HUGETLB (automatic standard-page fallback if no hugepages reserved) for host DMA and weight staging.", ""},

    // --- Pass-5 levers (12, indices 64..75) ---
    {LeverId::MmePrefillFlashAttn, "mme_prefill_flash_attn", "BANZ_LEVER_MME_PREFILL_FLASH_ATTN",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Causal tiled MME FlashAttention prefill bypassing quadratic HBM score materialization (promoted Safe in Wave 9).",
     ""},
    {LeverId::MmePrefillFlashFp8, "mme_prefill_flash_fp8", "BANZ_LEVER_MME_PREFILL_FLASH_FP8",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Experimental, "false", "on,off",
     "FP8 fast tile mode for causal tiled MME FlashAttention prefill.",
     "Experimental: Pass-5 FP8 MME FlashAttention tile mode pending cosine and needle verification."},
    {LeverId::FwhtKFp8Mme, "fwht_k_fp8_mme", "BANZ_LEVER_FWHT_K_FP8_MME",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Experimental, "false", "on,off",
     "K-Hadamard (FWHT) rotated single-scale FP8 MME linear projection path.",
     "Experimental: Pass-5 K-Hadamard single-scale FP8 MME path pending silicon logit parity receipt."},
    {LeverId::DiagKScaleEq, "diag_k_scale_eq", "BANZ_LEVER_DIAG_K_SCALE_EQ",
     LeverCategory::Mme, LeverType::Bool, LeverSafety::Experimental, "false", "on,off",
     "Diagonal per-K-block scale equalization smoothing outlier channels before FP8 MME GEMM.",
     "Experimental: Pass-5 diagonal per-K-block scale equalization pending calibration verification."},
    {LeverId::Fp6WeightUnpack, "fp6_weight_unpack", "BANZ_LEVER_FP6_WEIGHT_UNPACK",
     LeverCategory::Mme, LeverType::Enum, LeverSafety::Experimental, "off", "off,fp6_e3m2,int6",
     "Opt-in 6-bit packed weight unpack (fp6_e3m2 or int6) to SRAM; full FP8 remains default.",
     "Experimental: Pass-5 6-bit weight unpack path pending bit-exact unpack and quality receipt."},
    {LeverId::Edma5SramPrefetch, "edma5_sram_prefetch", "BANZ_LEVER_EDMA5_SRAM_PREFETCH",
     LeverCategory::Memory, LeverType::Bool, LeverSafety::Experimental, "false", "on,off",
     "Overlap static_qman_5edma HBM-to-SRAM async weight prefetch with active MME/TPC compute.",
     "Experimental: Pass-5 static_qman_5edma async prefetch overlap pending live SOB race verification."},
    {LeverId::PrmoeGrp8Decode, "prmoe_grp8_decode", "BANZ_LEVER_PRMOE_GRP8_DECODE",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "8-token expert weight reuse grouping in prmoe_f8mac batched MoE decode.", ""},
    {LeverId::AdaptiveSpecDepth, "adaptive_spec_depth", "BANZ_LEVER_ADAPTIVE_SPEC_DEPTH",
     LeverCategory::Speculation, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Auto-select speculative draft block size by active batch B (b=8 1-4u, b=4 5-8u, b=2 9-12u, off 13+u).", ""},
    {LeverId::NativeMtpDraft, "native_mtp_draft", "BANZ_LEVER_NATIVE_MTP_DRAFT",
     LeverCategory::Speculation, LeverType::Bool, LeverSafety::Experimental, "false", "on,off",
     "Optional native 1-layer MTP drafter head for models shipping embedded MTP weights.",
     "Experimental: Pass-5 native 1-layer MTP drafter head pending acceptance-rate silicon receipt."},
    {LeverId::PromptLookupSpec, "prompt_lookup_spec", "BANZ_LEVER_PROMPT_LOOKUP_SPEC",
     LeverCategory::Speculation, LeverType::Bool, LeverSafety::Safe, "false", "on,off",
     "Lossless zero-weight n-gram prompt lookup speculative drafter.", ""},
    {LeverId::SlimDecodeSwigluElf, "slim_decode_swiglu_elf", "BANZ_LEVER_SLIM_DECODE_SWIGLU_ELF",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Pass-4 proven <24 KiB slim SwiGLU FP8 decode TPC ELF reducing L1 I-cache misses.", ""},
    {LeverId::SlimDecodeSplitkvShort, "slim_decode_splitkv_short", "BANZ_LEVER_SLIM_DECODE_SPLITKV_SHORT",
     LeverCategory::Kv, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Pass-4 proven <24 KiB slim Split-KV decode TPC ELF for ctx < 2048 (full ELF for ctx >= 2048).", ""},

    // --- Wave-9 registry split levers (2, indices 76..77) ---
    {LeverId::PrmoeF8mac, "prmoe_f8mac", "BANZ_LEVER_PRMOE_F8MAC",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off",
     "Use native FP8-MAC per-route MoE GEMV kernel (banz_prmoe_f8mac_fast.o; replaces prmoe_swz_f8 alias).", ""},
    {LeverId::Qwen4SwzF8, "qwen4_swz_f8", "BANZ_LEVER_QWEN4_SWZ_F8",
     LeverCategory::Kernels, LeverType::Bool, LeverSafety::HwFaultGated, "false", "off",
     "Legacy Qwen4 SWZ256 MoE kernel layout (NO-GO, permanently locked off).",
     kQwen4SwzF8GateReason},
}};

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

std::string normalize_key(std::string_view raw) {
    const std::string_view t = trim_ascii(raw);
    std::string out;
    out.reserve(t.size());
    for (char ch : t) {
        if (ch == '-') {
            out.push_back('_');
        } else {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    return out;
}

std::string to_lower_ascii(std::string_view raw) {
    const std::string_view t = trim_ascii(raw);
    std::string out;
    out.reserve(t.size());
    for (char ch : t) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::optional<bool> parse_bool_value(std::string_view raw) noexcept {
    const std::string v = to_lower_ascii(raw);
    if (v == "on" || v == "true" || v == "1" || v == "yes" || v == "enable" || v == "enabled") {
        return true;
    }
    if (v == "off" || v == "false" || v == "0" || v == "no" || v == "disable" || v == "disabled") {
        return false;
    }
    return std::nullopt;
}

LeverResult make_error(LeverStatus status, std::string_view lever, std::string msg) {
    LeverResult r;
    r.status = status;
    r.lever_name = std::string(lever);
    r.error = std::move(msg);
    return r;
}

void write_c_error(char* buf, size_t len, std::string_view msg) noexcept {
    if (!buf || len == 0) {
        return;
    }
    const size_t n = std::min(msg.size(), len - 1);
    if (n > 0) {
        std::memcpy(buf, msg.data(), n);
    }
    buf[n] = '\0';
}

BanzLeverStatus to_c_status(LeverStatus s) noexcept {
    return static_cast<BanzLeverStatus>(static_cast<uint8_t>(s));
}

bool* bool_slot(SpeedLevers& l, LeverId id) noexcept {
    switch (id) {
        case LeverId::AsyncCachedCcb:         return &l.async_cached_ccb;
        case LeverId::WarmTpcIcache:          return &l.warm_tpc_icache;
        case LeverId::BarrierCollapse:        return &l.barrier_collapse;
        case LeverId::B2bNoFence:             return &l.b2b_no_fence;
        case LeverId::EcbCmdSfg:              return &l.ecb_cmd_sfg;
        case LeverId::HighPriorityStream:     return &l.high_priority_stream;
        case LeverId::RawFenceSpin:           return &l.raw_fence_spin;
        case LeverId::Depth2EnqueueAhead:     return &l.depth2_enqueue_ahead;
        case LeverId::TwoLaneDirectwave:      return &l.two_lane_directwave;
        case LeverId::ChainedStepEcb:         return &l.chained_step_ecb;
        case LeverId::TpcTwoBoxes:            return &l.tpc_two_boxes;
        case LeverId::ResidentHotSwap:        return &l.resident_hot_swap;
        case LeverId::Tdp600wLock:            return &l.tdp_600w_lock;
        case LeverId::LeanNuma1Pin:           return &l.lean_numa1_pin;
        case LeverId::PrmoeSwzF8:             return &l.prmoe_swz_f8;
        case LeverId::PrmoeExpertDedup:       return &l.prmoe_expert_dedup;
        case LeverId::PrmoeFp8Act:            return &l.prmoe_fp8_act;
        case LeverId::FusedHcPostNorm:        return &l.fused_hc_post_norm;
        case LeverId::FusedHcPreMix:          return &l.fused_hc_pre_mix;
        case LeverId::GdnDiagInv16:           return &l.gdn_diag_inv16;
        case LeverId::KdaPrefillCausal:       return &l.kda_prefill_causal;
        case LeverId::PleHostPdmaOverlap:     return &l.ple_host_pdma_overlap;
        case LeverId::OcpFp8Div2:             return &l.ocp_fp8_div2;
        case LeverId::DenseFp8143:            return &l.dense_fp8_143;
        case LeverId::LmHeadFp8143:           return &l.lm_head_fp8_143;
        case LeverId::MmeRmwBf16Add:          return &l.mme_rmw_bf16_add;
        case LeverId::MmeDualOut03ff:         return &l.mme_dual_out_03ff;
        case LeverId::SramArenaPersist:       return &l.sram_arena_persist;
        case LeverId::SramHotExpertPin:       return &l.sram_hot_expert_pin;
        case LeverId::StaticQman5edma:        return &l.static_qman_5edma;
        case LeverId::DynamicEdmaWdCtxt:      return &l.dynamic_edma_wd_ctxt;
        case LeverId::Dflash2EarlyTapOverlap: return &l.dflash2_early_tap_overlap;
        case LeverId::AdaptiveCurveK:         return &l.adaptive_curve_k;
        case LeverId::PleConvSpecRollback:    return &l.ple_conv_spec_rollback;
        case LeverId::Enforce4bitKvPolicy:    return &l.enforce_4bit_kv_policy;
        case LeverId::CascadePrefixAttn:      return &l.cascade_prefix_attn;
        case LeverId::PrefixPrefillSkip:      return &l.prefix_prefill_skip;
        case LeverId::FastArShm:              return &l.fast_ar_shm;
        case LeverId::PdmaTxBf16Add:          return &l.pdma_tx_bf16_add;
        case LeverId::SplitHalfMmeAr:         return &l.split_half_mme_ar;
        case LeverId::DirectScaleupNic:       return &l.direct_scaleup_nic;
        case LeverId::SkipLoadCrc:            return &l.skip_load_crc;
        case LeverId::ParallelLoadCrc:        return &l.parallel_load_crc;
        case LeverId::LoadOdirect:            return &l.load_odirect;
        case LeverId::Pdma4mibDoubleBuf:      return &l.pdma_4mib_double_buf;
        case LeverId::NanoflowMixedStep:      return &l.nanoflow_mixed_step;
        case LeverId::ThinkingAlwaysOn:       return &l.thinking_always_on;
        case LeverId::PreserveThinking:       return &l.preserve_thinking;
        case LeverId::MmeGroupedMoePrefill:   return &l.mme_grouped_moe_prefill;
        case LeverId::MmeGroupedMoeDecode:    return &l.mme_grouped_moe_decode;
        case LeverId::MmeLongctxAttn:         return &l.mme_longctx_attn;
        case LeverId::SplitkvInt4Inline:      return &l.splitkv_int4_inline;
        case LeverId::QoSideFwht:             return &l.qo_side_fwht;
        case LeverId::BatchedDsaIndexerMme:   return &l.batched_dsa_indexer_mme;
        case LeverId::DecodeCompactElfs:      return &l.decode_compact_elfs;
        case LeverId::InnerLayerFusion:       return &l.inner_layer_fusion;
        case LeverId::BatchedDrafterOncard:   return &l.batched_drafter_oncard;
        case LeverId::HugepagesDma:           return &l.hugepages_dma;
        case LeverId::MmePrefillFlashAttn:    return &l.mme_prefill_flash_attn;
        case LeverId::MmePrefillFlashFp8:     return &l.mme_prefill_flash_fp8;
        case LeverId::FwhtKFp8Mme:            return &l.fwht_k_fp8_mme;
        case LeverId::DiagKScaleEq:           return &l.diag_k_scale_eq;
        case LeverId::Edma5SramPrefetch:      return &l.edma5_sram_prefetch;
        case LeverId::PrmoeGrp8Decode:        return &l.prmoe_grp8_decode;
        case LeverId::AdaptiveSpecDepth:      return &l.adaptive_spec_depth;
        case LeverId::NativeMtpDraft:         return &l.native_mtp_draft;
        case LeverId::PromptLookupSpec:       return &l.prompt_lookup_spec;
        case LeverId::SlimDecodeSwigluElf:    return &l.slim_decode_swiglu_elf;
        case LeverId::SlimDecodeSplitkvShort: return &l.slim_decode_splitkv_short;
        case LeverId::PrmoeF8mac:             return &l.prmoe_f8mac;
        case LeverId::Qwen4SwzF8:             return &l.qwen4_swz_f8;
        case LeverId::SramLmHeadShortlist:
        case LeverId::Sub4WeightUnpack:
        case LeverId::DrafterMode:
        case LeverId::KvMode:
        case LeverId::ReasoningEffort:
        case LeverId::ExpertParallelMoe:
        case LeverId::Fp6WeightUnpack:
            return nullptr;
    }
    return nullptr;
}

const bool* bool_slot(const SpeedLevers& l, LeverId id) noexcept {
    return bool_slot(const_cast<SpeedLevers&>(l), id);
}

bool is_experimental_active(const SpeedLevers& l, const LeverDescriptor& d) noexcept {
    if (d.safety != LeverSafety::Experimental) {
        return false;
    }
    if (d.type == LeverType::Bool) {
        const bool* ptr = bool_slot(l, d.id);
        return ptr && *ptr;
    }
    return l.get_string(d.id) != d.default_value;
}

std::string format_bits(double bits) {
    char buf[32];
    if (bits == static_cast<double>(static_cast<int>(bits))) {
        std::snprintf(buf, sizeof(buf), "%.1f", bits);
    } else if (bits * 4.0 == static_cast<double>(static_cast<int>(bits * 4.0))) {
        std::snprintf(buf, sizeof(buf), "%.2f", bits);
    } else {
        std::snprintf(buf, sizeof(buf), "%.3f", bits);
    }
    return std::string(buf);
}

void append_json_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char esc[8];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
                    out += esc;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void append_csv_json_array(std::string& out, std::string_view csv) {
    out.push_back('[');
    bool first = true;
    size_t pos = 0;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string_view item =
            (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!item.empty()) {
            if (!first) {
                out.push_back(',');
            }
            first = false;
            append_json_escaped(out, item);
        }
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1;
    }
    out.push_back(']');
}

// ---------------------------------------------------------------------------
// Minimal strict clean-room RFC 8259 JSON parser (zero external dependencies)
// ---------------------------------------------------------------------------
struct JsonScalarEntry {
    std::string key;
    bool        is_bool = false;
    bool        bool_val = false;
    std::string str_val;
};

class MiniJsonParser {
public:
    static constexpr int kMaxDepth = 64;

    explicit MiniJsonParser(std::string_view input) noexcept : src_(input) {}

    [[nodiscard]] const std::string& error() const noexcept { return err_; }

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    [[nodiscard]] bool at_end() noexcept {
        skip_ws();
        return pos_ == src_.size();
    }

    [[nodiscard]] bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return fail("expected '\"' to start JSON string");
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                return fail("unescaped control character in JSON string");
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= src_.size()) {
                return fail("unterminated escape sequence in JSON string");
            }
            const char esc = src_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) {
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
                            return fail("unpaired high UTF-16 surrogate in JSON string");
                        }
                        pos_ += 2;
                        uint32_t low = 0;
                        if (!parse_hex4(low)) {
                            return false;
                        }
                        if (low < 0xDC00u || low > 0xDFFFu) {
                            return fail("invalid low UTF-16 surrogate in JSON string");
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return fail("unexpected low UTF-16 surrogate in JSON string");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return fail("invalid escape character in JSON string");
            }
        }
        return fail("unterminated JSON string");
    }

    [[nodiscard]] bool parse_bool(bool& out) {
        skip_ws();
        if (src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out = true;
            return true;
        }
        if (src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out = false;
            return true;
        }
        return fail("expected JSON boolean");
    }

    [[nodiscard]] bool skip_value(int depth) {
        if (depth > kMaxDepth) {
            return fail("JSON nesting depth exceeds limit (64)");
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return fail("unexpected end of JSON input");
        }
        const char c = src_[pos_];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_string(k)) {
                    return false;
                }
                if (!consume(':')) {
                    return fail("expected ':' in JSON object");
                }
                if (!skip_value(depth + 1)) {
                    return false;
                }
                skip_ws();
                if (consume(',')) {
                    continue;
                }
                if (consume('}')) {
                    return true;
                }
                return fail("expected ',' or '}' in JSON object");
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                if (!skip_value(depth + 1)) {
                    return false;
                }
                skip_ws();
                if (consume(',')) {
                    continue;
                }
                if (consume(']')) {
                    return true;
                }
                return fail("expected ',' or ']' in JSON array");
            }
        }
        if (c == 't' && src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return true;
        }
        if (c == 'f' && src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return true;
        }
        if (c == 'n' && src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return skip_number();
        }
        return fail("unexpected token in JSON value");
    }

    [[nodiscard]] bool parse_levers_object(std::vector<JsonScalarEntry>& out) {
        if (!consume('{')) {
            return fail("expected '{' for levers JSON object");
        }
        skip_ws();
        if (consume('}')) {
            return true;
        }
        std::unordered_set<std::string> seen_raw;
        std::unordered_set<std::string> seen_norm;
        while (true) {
            JsonScalarEntry entry;
            if (!parse_string(entry.key)) {
                return false;
            }
            const std::string norm = normalize_key(entry.key);
            if (!seen_raw.insert(entry.key).second || !seen_norm.insert(norm).second) {
                return fail("duplicate lever key '" + entry.key + "' in levers JSON object");
            }
            if (!consume(':')) {
                return fail("expected ':' after lever key in JSON object");
            }
            skip_ws();
            if (pos_ >= src_.size()) {
                return fail("unexpected end of JSON input in levers object");
            }
            const char c = src_[pos_];
            if (c == '"') {
                entry.is_bool = false;
                if (!parse_string(entry.str_val)) {
                    return false;
                }
            } else if (c == 't' || c == 'f') {
                entry.is_bool = true;
                if (!parse_bool(entry.bool_val)) {
                    return false;
                }
            } else {
                return fail("lever '" + entry.key +
                            "' must have a JSON boolean or string value");
            }
            out.push_back(std::move(entry));
            skip_ws();
            if (consume(',')) {
                continue;
            }
            if (consume('}')) {
                return true;
            }
            return fail("expected ',' or '}' in levers JSON object");
        }
    }

    [[nodiscard]] bool parse_model_spec(std::optional<std::string>& model_id,
                                        std::optional<std::string>& kv_dtype,
                                        std::vector<JsonScalarEntry>& levers) {
        if (!consume('{')) {
            return fail("expected top-level '{' in model spec JSON");
        }
        skip_ws();
        if (consume('}')) {
            return true;
        }
        std::unordered_set<std::string> seen_keys;
        while (true) {
            std::string key;
            if (!parse_string(key)) {
                return false;
            }
            if (!seen_keys.insert(key).second) {
                return fail("duplicate top-level key '" + key + "' in model spec JSON");
            }
            if (!consume(':')) {
                return fail("expected ':' after top-level key in model spec JSON");
            }
            if (key == "model_id") {
                std::string mid;
                if (!parse_string(mid)) {
                    return fail("'model_id' must be a JSON string");
                }
                model_id = std::move(mid);
            } else if (key == "levers") {
                if (!parse_levers_object(levers)) {
                    return false;
                }
            } else if (key == "kv_cache") {
                if (!parse_kv_cache_object(kv_dtype)) {
                    return false;
                }
            } else {
                if (!skip_value(1)) {
                    return false;
                }
            }
            skip_ws();
            if (consume(',')) {
                continue;
            }
            if (consume('}')) {
                return true;
            }
            return fail("expected ',' or '}' in top-level model spec JSON");
        }
    }

private:
    std::string_view src_;
    size_t           pos_ = 0;
    std::string      err_;

    bool fail(std::string msg) {
        err_ = std::move(msg) + " (byte offset " + std::to_string(pos_) + ")";
        return false;
    }

    bool consume(char expected) noexcept {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > src_.size()) {
            return fail("truncated \\uXXXX escape in JSON string");
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char ch = src_[pos_++];
            v <<= 4u;
            if (ch >= '0' && ch <= '9') {
                v |= static_cast<uint32_t>(ch - '0');
            } else if (ch >= 'a' && ch <= 'f') {
                v |= static_cast<uint32_t>(10 + (ch - 'a'));
            } else if (ch >= 'A' && ch <= 'F') {
                v |= static_cast<uint32_t>(10 + (ch - 'A'));
            } else {
                return fail("invalid hex digit in \\uXXXX escape");
            }
        }
        out = v;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool skip_number() {
        if (pos_ < src_.size() && src_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= src_.size()) {
            return fail("incomplete JSON number");
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return fail("invalid JSON number");
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return fail("invalid fraction in JSON number");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return fail("invalid exponent in JSON number");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }
        return true;
    }

    bool parse_kv_cache_object(std::optional<std::string>& kv_dtype) {
        if (!consume('{')) {
            return fail("'kv_cache' must be a JSON object");
        }
        skip_ws();
        if (consume('}')) {
            return true;
        }
        std::unordered_set<std::string> seen_keys;
        while (true) {
            std::string key;
            if (!parse_string(key)) {
                return false;
            }
            if (!seen_keys.insert(key).second) {
                return fail("duplicate key '" + key + "' in kv_cache object");
            }
            if (!consume(':')) {
                return fail("expected ':' in kv_cache object");
            }
            if (key == "dtype") {
                std::string dt;
                if (!parse_string(dt)) {
                    return fail("'kv_cache.dtype' must be a JSON string");
                }
                kv_dtype = std::move(dt);
            } else {
                if (!skip_value(2)) {
                    return false;
                }
            }
            skip_ws();
            if (consume(',')) {
                continue;
            }
            if (consume('}')) {
                return true;
            }
            return fail("expected ',' or '}' in kv_cache object");
        }
    }
};

LeverResult apply_json_entries(SpeedLevers& target,
                               const std::vector<JsonScalarEntry>& entries,
                               LeverSource source,
                               LeverApplyOptions opts) {
    SpeedLevers scratch = target;
    LeverResult aggregate;
    for (const auto& entry : entries) {
        const auto id_opt = SpeedLevers::find_id(entry.key);
        if (!id_opt.has_value()) {
            return make_error(LeverStatus::UnknownLever, entry.key,
                              "unknown speed lever '" + entry.key + "' in JSON levers object");
        }
        const auto& desc = SpeedLevers::descriptor(*id_opt);
        if (desc.type == LeverType::Enum && entry.is_bool) {
            return make_error(LeverStatus::InvalidValue, desc.name,
                              "enum lever '" + std::string(desc.name) +
                                  "' requires a JSON string value (allowed: " +
                                  std::string(desc.allowed_values_csv) + ")");
        }
        const std::string_view val_sv =
            entry.is_bool ? (entry.bool_val ? std::string_view("true") : std::string_view("false"))
                          : std::string_view(entry.str_val);
        LeverResult step = scratch.set(desc.name, val_sv, source, opts);
        if (!step.ok()) {
            return step;
        }
        aggregate.warnings.insert(aggregate.warnings.end(),
                                  step.warnings.begin(),
                                  step.warnings.end());
    }
    target = std::move(scratch);
    return aggregate;
}

} // namespace

// ---------------------------------------------------------------------------
// Enum stringification & helpers
// ---------------------------------------------------------------------------

std::string_view to_string(LeverCategory cat) noexcept {
    switch (cat) {
        case LeverCategory::Runtime:     return "runtime";
        case LeverCategory::Kernels:     return "kernels";
        case LeverCategory::Mme:         return "mme";
        case LeverCategory::Memory:      return "memory";
        case LeverCategory::Speculation: return "speculation";
        case LeverCategory::Kv:          return "kv";
        case LeverCategory::Collectives: return "collectives";
        case LeverCategory::Loader:      return "loader";
        case LeverCategory::Scheduler:   return "scheduler";
    }
    return "unknown";
}

std::string_view to_string(LeverType ty) noexcept {
    switch (ty) {
        case LeverType::Bool: return "bool";
        case LeverType::Enum: return "enum";
    }
    return "unknown";
}

std::string_view to_string(LeverSafety safety) noexcept {
    switch (safety) {
        case LeverSafety::Safe:         return "safe";
        case LeverSafety::Experimental: return "experimental";
        case LeverSafety::HwFaultGated: return "hw_fault_gated";
    }
    return "unknown";
}

std::string_view to_string(LeverSource src) noexcept {
    switch (src) {
        case LeverSource::Default:    return "default";
        case LeverSource::ModelSpec:  return "model_spec";
        case LeverSource::Env:        return "env";
        case LeverSource::Cli:        return "cli";
        case LeverSource::RuntimeApi: return "runtime_api";
    }
    return "unknown";
}

std::string_view to_string(ShortlistSize v) noexcept {
    switch (v) {
        case ShortlistSize::Off: return "off";
        case ShortlistSize::K16: return "16k";
        case ShortlistSize::K32: return "32k";
    }
    return "off";
}

std::string_view to_string(Sub4WeightUnpack v) noexcept {
    switch (v) {
        case Sub4WeightUnpack::Off:   return "off";
        case Sub4WeightUnpack::Int4:  return "int4";
        case Sub4WeightUnpack::Mxfp4: return "mxfp4";
        case Sub4WeightUnpack::Nvfp4: return "nvfp4";
    }
    return "off";
}

std::string_view to_string(DrafterMode v) noexcept {
    switch (v) {
        case DrafterMode::Off:          return "off";
        case DrafterMode::Mtp:          return "mtp";
        case DrafterMode::DFlash2:      return "dflash2";
        case DrafterMode::DSpine2:      return "dspine2";
        case DrafterMode::DFly2:        return "dfly2";
        case DrafterMode::PromptLookup: return "prompt_lookup";
    }
    return "off";
}

std::string_view to_string(KvMode v) noexcept {
    switch (v) {
        case KvMode::Int4:     return "int4";
        case KvMode::FwhtInt4: return "fwht_int4";
        case KvMode::Pure3Bit: return "pure3bit";
    }
    return "int4";
}

std::string_view to_string(ReasoningEffort v) noexcept {
    switch (v) {
        case ReasoningEffort::High:  return "high";
        case ReasoningEffort::XHigh: return "xhigh";
        case ReasoningEffort::Max:   return "max";
        case ReasoningEffort::Low:   return "low";
    }
    return "high";
}

std::string_view to_string(ExpertParallelMode v) noexcept {
    switch (v) {
        case ExpertParallelMode::Off: return "off";
        case ExpertParallelMode::Ep2: return "ep2";
        case ExpertParallelMode::Ep4: return "ep4";
        case ExpertParallelMode::Ep8: return "ep8";
    }
    return "off";
}

std::string_view to_string(Fp6WeightUnpack v) noexcept {
    switch (v) {
        case Fp6WeightUnpack::Off:     return "off";
        case Fp6WeightUnpack::Fp6E3m2: return "fp6_e3m2";
        case Fp6WeightUnpack::Int6:    return "int6";
    }
    return "off";
}

bool is_glm_model_id(std::string_view model_id) noexcept {
    std::string_view trimmed = trim_ascii(model_id);
    while (!trimmed.empty() && (trimmed.back() == '/' || trimmed.back() == '\\')) {
        trimmed.remove_suffix(1);
    }
    const size_t sep = trimmed.find_last_of("/\\");
    const std::string_view leaf =
        (sep == std::string_view::npos) ? trimmed : trimmed.substr(sep + 1);
    const std::string norm = normalize_key(leaf);
    return norm.rfind("glm", 0) == 0;
}

std::optional<double> known_kv_dtype_bits_per_elem(std::string_view raw) noexcept {
    const std::string v = normalize_key(raw);
    if (v == "pure2bit" || v == "int2") {
        return 2.125;
    }
    if (v == "pure3bit" || v == "int3") {
        return 3.125;
    }
    if (v == "bit2_qjl1" || v == "bit2_plus_qjl1") {
        return 3.25;
    }
    if (v == "int4" || v == "fwht_int4" || v == "int4_symmetric_group32" ||
        v == "int4_symmetric_group256" || v == "turboquant_fwht") {
        return 4.0;
    }
    if (v == "bit3_qjl1_425" || v == "bit3_plus_qjl1" || v == "bit3qjl1") {
        return 4.25;
    }
    if (v == "fp8" || v == "fp8_e4m3" || v == "fp8_e5m2" || v == "f8_e4m3" || v == "int8") {
        return 8.0;
    }
    if (v == "bf16" || v == "bfloat16" || v == "fp16" || v == "float16") {
        return 16.0;
    }
    if (v == "fp32" || v == "float32") {
        return 32.0;
    }
    return std::nullopt;
}

LeverResult check_kv_dtype_policy(std::string_view raw_dtype, bool enforce_4bit_policy) {
    const std::optional<double> bits = known_kv_dtype_bits_per_elem(raw_dtype);
    if (!bits.has_value()) {
        return make_error(LeverStatus::InvalidValue, "kv_mode",
                          "unrecognized KV cache dtype '" + std::string(trim_ascii(raw_dtype)) +
                              "'; allowed runtime kv_mode values: int4, fwht_int4, pure3bit");
    }
    if (*bits > kMaxPolicyKvBitsPerElem && enforce_4bit_policy) {
        return make_error(LeverStatus::KvPolicyViolation, "kv_mode",
                          "KV mode '" + std::string(trim_ascii(raw_dtype)) + "' (" +
                              format_bits(*bits) +
                              " bits/elem) rejected by enforce_4bit_kv_policy "
                              "(permanent <= 4.0 bits/elem KV ceiling); allowed modes: "
                              "int4, fwht_int4, pure3bit");
    }
    return {};
}

// ---------------------------------------------------------------------------
// SpeedLevers methods
// ---------------------------------------------------------------------------

const std::array<LeverDescriptor, kSpeedLeverCount>& SpeedLevers::catalog() noexcept {
    return kCatalog;
}

const LeverDescriptor& SpeedLevers::descriptor(LeverId id) noexcept {
    const size_t idx = static_cast<size_t>(id);
    return kCatalog[idx < kSpeedLeverCount ? idx : 0u];
}

std::optional<LeverId> SpeedLevers::find_id(std::string_view name) noexcept {
    const std::string key = normalize_key(name);
    for (const auto& d : kCatalog) {
        if (d.name == key) {
            return d.id;
        }
    }
    return std::nullopt;
}

std::string_view SpeedLevers::get_string(LeverId id) const noexcept {
    if (const bool* ptr = bool_slot(*this, id)) {
        return *ptr ? "true" : "false";
    }
    switch (id) {
        case LeverId::SramLmHeadShortlist: return to_string(sram_lm_head_shortlist);
        case LeverId::Sub4WeightUnpack:    return to_string(sub4_weight_unpack);
        case LeverId::DrafterMode:         return to_string(drafter_mode);
        case LeverId::KvMode:              return to_string(kv_mode);
        case LeverId::ReasoningEffort:     return to_string(reasoning_effort);
        case LeverId::ExpertParallelMoe:   return to_string(expert_parallel_moe);
        case LeverId::Fp6WeightUnpack:     return to_string(fp6_weight_unpack);
        default:                           return "";
    }
}

std::optional<std::string_view> SpeedLevers::get_string(std::string_view name) const noexcept {
    const auto id = find_id(name);
    if (!id.has_value()) {
        return std::nullopt;
    }
    return get_string(*id);
}

bool SpeedLevers::is_overridden(LeverId id) const noexcept {
    const size_t idx = static_cast<size_t>(id);
    return sources[idx] != LeverSource::Default || get_string(id) != kCatalog[idx].default_value;
}

size_t SpeedLevers::overridden_count() const noexcept {
    size_t count = 0;
    for (const auto& d : kCatalog) {
        if (is_overridden(d.id)) {
            ++count;
        }
    }
    return count;
}

LeverResult SpeedLevers::set(std::string_view name,
                             std::string_view value,
                             LeverSource source,
                             LeverApplyOptions opts) {
    const auto id_opt = find_id(name);
    if (!id_opt.has_value()) {
        return make_error(LeverStatus::UnknownLever, trim_ascii(name),
                          "unknown speed lever '" + std::string(trim_ascii(name)) + "'");
    }
    const LeverId id = *id_opt;
    const LeverDescriptor& desc = descriptor(id);
    const size_t idx = static_cast<size_t>(id);
    LeverResult res;
    res.lever_name = std::string(desc.name);

    if (desc.type == LeverType::Bool) {
        const auto parsed = parse_bool_value(value);
        if (!parsed.has_value()) {
            return make_error(LeverStatus::InvalidValue, desc.name,
                              "invalid boolean value '" + std::string(trim_ascii(value)) +
                                  "' for lever '" + std::string(desc.name) +
                                  "'; expected on/off, true/false, or 1/0");
        }
        const bool bval = *parsed;
        if (desc.safety == LeverSafety::HwFaultGated && bval) {
            const std::string_view msg =
                (id == LeverId::Qwen4SwzF8) ? kQwen4SwzF8NoGoMessage :
                (id == LeverId::B2bNoFence) ? kB2bNoFenceNoGoMessage :
                kEdmaFaultMessage;
            return make_error(LeverStatus::HwFaultGated, desc.name, std::string(msg));
        }
        if (id == LeverId::Enforce4bitKvPolicy && !bval && source == LeverSource::ModelSpec &&
            enforce_4bit_kv_policy) {
            return make_error(
                LeverStatus::KvPolicyViolation, desc.name,
                "model spec JSON cannot disable 'enforce_4bit_kv_policy' while it is active "
                "(permanent <= 4.0 bits/elem KV ceiling); disable explicitly via env, CLI, or "
                "runtime API for offline diagnostics only");
        }
        if (desc.safety == LeverSafety::Experimental && bval) {
            if (!opts.allow_experimental) {
                return make_error(LeverStatus::ExperimentalGated, desc.name,
                                  "experimental lever '" + std::string(desc.name) +
                                      "' rejected under strict production policy: " +
                                      std::string(desc.gate_reason));
            }
            res.warnings.push_back("enabled experimental lever '" + std::string(desc.name) +
                                   "': " + std::string(desc.gate_reason));
        }
        bool* slot = bool_slot(*this, id);
        if (!slot) {
            return make_error(LeverStatus::InvalidArg, desc.name,
                              "internal bool dispatch error");
        }
        *slot = bval;
        sources[idx] = source;
        if (id == LeverId::SkipLoadCrc && bval && parallel_load_crc) {
            res.warnings.push_back(
                "skip_load_crc=on supersedes parallel_load_crc=on during .bnzw loading");
        }
        return res;
    }

    const std::string v = normalize_key(value);
    switch (id) {
        case LeverId::SramLmHeadShortlist:
            if (v == "off" || v == "none" || v == "0") {
                sram_lm_head_shortlist = ShortlistSize::Off;
            } else if (v == "16k") {
                sram_lm_head_shortlist = ShortlistSize::K16;
            } else if (v == "32k") {
                sram_lm_head_shortlist = ShortlistSize::K32;
            } else {
                return make_error(LeverStatus::InvalidValue, desc.name,
                                  "invalid sram_lm_head_shortlist '" +
                                      std::string(trim_ascii(value)) +
                                      "'; expected one of: off, 16k, 32k");
            }
            sources[idx] = source;
            return res;

        case LeverId::Sub4WeightUnpack: {
            Sub4WeightUnpack parsed_sub4 = Sub4WeightUnpack::Off;
            if (v == "off" || v == "none") {
                parsed_sub4 = Sub4WeightUnpack::Off;
            } else if (v == "int4") {
                parsed_sub4 = Sub4WeightUnpack::Int4;
            } else if (v == "mxfp4") {
                parsed_sub4 = Sub4WeightUnpack::Mxfp4;
            } else if (v == "nvfp4") {
                parsed_sub4 = Sub4WeightUnpack::Nvfp4;
            } else {
                return make_error(LeverStatus::InvalidValue, desc.name,
                                  "invalid sub4_weight_unpack '" +
                                      std::string(trim_ascii(value)) +
                                      "'; expected one of: off, int4, mxfp4, nvfp4");
            }
            if (desc.safety == LeverSafety::Experimental &&
                parsed_sub4 != Sub4WeightUnpack::Off) {
                if (!opts.allow_experimental) {
                    return make_error(LeverStatus::ExperimentalGated, desc.name,
                                      "experimental lever '" + std::string(desc.name) +
                                          "' rejected under strict production policy: " +
                                          std::string(desc.gate_reason));
                }
                res.warnings.push_back("enabled experimental lever '" + std::string(desc.name) +
                                       "': " + std::string(desc.gate_reason));
            }
            sub4_weight_unpack = parsed_sub4;
            sources[idx] = source;
            return res;
        }

        case LeverId::DrafterMode:
            if (v == "off" || v == "none") {
                drafter_mode = DrafterMode::Off;
            } else if (v == "mtp") {
                drafter_mode = DrafterMode::Mtp;
            } else if (v == "dflash2") {
                drafter_mode = DrafterMode::DFlash2;
            } else if (v == "dspine2") {
                drafter_mode = DrafterMode::DSpine2;
            } else if (v == "dfly2") {
                drafter_mode = DrafterMode::DFly2;
            } else if (v == "prompt_lookup") {
                drafter_mode = DrafterMode::PromptLookup;
            } else {
                return make_error(LeverStatus::InvalidValue, desc.name,
                                  "invalid drafter_mode '" + std::string(trim_ascii(value)) +
                                      "'; expected one of: off, mtp, dflash2, dspine2, dfly2, "
                                      "prompt_lookup");
            }
            sources[idx] = source;
            return res;

        case LeverId::KvMode:
            if (v == "int4" || v == "int4_symmetric_group32" || v == "int4_symmetric_group256") {
                kv_mode = KvMode::Int4;
            } else if (v == "fwht_int4" || v == "turboquant_fwht") {
                kv_mode = KvMode::FwhtInt4;
            } else if (v == "pure3bit") {
                kv_mode = KvMode::Pure3Bit;
            } else {
                const auto bits = known_kv_dtype_bits_per_elem(value);
                if (bits.has_value() && *bits > kMaxPolicyKvBitsPerElem) {
                    if (enforce_4bit_kv_policy) {
                        return make_error(LeverStatus::KvPolicyViolation, desc.name,
                                          "kv_mode '" + std::string(trim_ascii(value)) + "' (" +
                                              format_bits(*bits) +
                                              " bits/elem) rejected by enforce_4bit_kv_policy "
                                              "(permanent <= 4.0 bits/elem KV ceiling); allowed "
                                              "modes: int4, fwht_int4, pure3bit");
                    }
                    return make_error(LeverStatus::InvalidValue, desc.name,
                                      "kv_mode '" + std::string(trim_ascii(value)) + "' (" +
                                          format_bits(*bits) +
                                          " bits/elem) is offline-diagnostic only and not a "
                                          "supported runtime kv_mode; choose one of: "
                                          "int4, fwht_int4, pure3bit");
                }
                return make_error(LeverStatus::InvalidValue, desc.name,
                                  "invalid kv_mode '" + std::string(trim_ascii(value)) +
                                      "'; expected one of: int4, fwht_int4, pure3bit");
            }
            sources[idx] = source;
            return res;

        case LeverId::ReasoningEffort:
            if (v == "high") {
                reasoning_effort = ReasoningEffort::High;
            } else if (v == "xhigh") {
                reasoning_effort = ReasoningEffort::XHigh;
                if (is_glm_model_id(model_id)) {
                    res.warnings.push_back(
                        "reasoning_effort='xhigh' auto-maps to wire effort 'max' for GLM model '" +
                        model_id + "'");
                }
            } else if (v == "max") {
                reasoning_effort = ReasoningEffort::Max;
            } else if (v == "low") {
                reasoning_effort = ReasoningEffort::Low;
            } else if (v == "off" && thinking_always_on) {
                return make_error(LeverStatus::InvalidValue, desc.name,
                                  "reasoning_effort 'off' rejected because thinking_always_on=true "
                                  "(expected one of: high, xhigh, max, low)");
            } else {
                return make_error(LeverStatus::InvalidValue, desc.name,
                                  "invalid reasoning_effort '" + std::string(trim_ascii(value)) +
                                      "'; expected one of: high, xhigh, max, low");
            }
            sources[idx] = source;
            return res;

        case LeverId::ExpertParallelMoe: {
            ExpertParallelMode parsed_ep = ExpertParallelMode::Off;
            if (v == "off" || v == "none") {
                parsed_ep = ExpertParallelMode::Off;
            } else if (v == "ep2") {
                parsed_ep = ExpertParallelMode::Ep2;
            } else if (v == "ep4") {
                parsed_ep = ExpertParallelMode::Ep4;
            } else if (v == "ep8") {
                parsed_ep = ExpertParallelMode::Ep8;
            } else {
                return make_error(LeverStatus::InvalidValue, desc.name,
                                  "invalid expert_parallel_moe '" +
                                      std::string(trim_ascii(value)) +
                                      "'; expected one of: off, ep2, ep4, ep8");
            }
            if (desc.safety == LeverSafety::Experimental &&
                parsed_ep != ExpertParallelMode::Off) {
                if (!opts.allow_experimental) {
                    return make_error(LeverStatus::ExperimentalGated, desc.name,
                                      "experimental lever '" + std::string(desc.name) +
                                          "' rejected under strict production policy: " +
                                          std::string(desc.gate_reason));
                }
                res.warnings.push_back("enabled experimental lever '" + std::string(desc.name) +
                                       "': " + std::string(desc.gate_reason));
            }
            expert_parallel_moe = parsed_ep;
            sources[idx] = source;
            return res;
        }

        case LeverId::Fp6WeightUnpack: {
            Fp6WeightUnpack parsed_fp6 = Fp6WeightUnpack::Off;
            if (v == "off" || v == "none") {
                parsed_fp6 = Fp6WeightUnpack::Off;
            } else if (v == "fp6_e3m2") {
                parsed_fp6 = Fp6WeightUnpack::Fp6E3m2;
            } else if (v == "int6") {
                parsed_fp6 = Fp6WeightUnpack::Int6;
            } else {
                return make_error(LeverStatus::InvalidValue, desc.name,
                                  "invalid fp6_weight_unpack '" +
                                      std::string(trim_ascii(value)) +
                                      "'; expected one of: off, fp6_e3m2, int6");
            }
            if (desc.safety == LeverSafety::Experimental &&
                parsed_fp6 != Fp6WeightUnpack::Off) {
                if (!opts.allow_experimental) {
                    return make_error(LeverStatus::ExperimentalGated, desc.name,
                                      "experimental lever '" + std::string(desc.name) +
                                          "' rejected under strict production policy: " +
                                          std::string(desc.gate_reason));
                }
                res.warnings.push_back("enabled experimental lever '" + std::string(desc.name) +
                                       "': " + std::string(desc.gate_reason));
            }
            fp6_weight_unpack = parsed_fp6;
            sources[idx] = source;
            return res;
        }

        default:
            return make_error(LeverStatus::InvalidArg, desc.name, "internal enum dispatch error");
    }
}

LeverResult SpeedLevers::parse_overrides(std::string_view overrides_csv,
                                         LeverSource source,
                                         LeverApplyOptions opts) {
    SpeedLevers scratch = *this;
    LeverResult aggregate;

    size_t pos = 0;
    while (pos < overrides_csv.size()) {
        size_t sep = overrides_csv.find_first_of(",;", pos);
        if (sep == std::string_view::npos) {
            sep = overrides_csv.size();
        }
        const std::string_view tok = trim_ascii(overrides_csv.substr(pos, sep - pos));
        pos = (sep < overrides_csv.size()) ? sep + 1 : overrides_csv.size();
        if (tok.empty()) {
            continue;
        }
        const size_t eq = tok.find('=');
        if (eq == std::string_view::npos) {
            return make_error(LeverStatus::InvalidArg, tok,
                              "malformed lever override '" + std::string(tok) +
                                  "'; expected 'key=value'");
        }
        const std::string_view key = trim_ascii(tok.substr(0, eq));
        const std::string_view val = trim_ascii(tok.substr(eq + 1));
        if (key.empty() || val.empty()) {
            return make_error(LeverStatus::InvalidArg, key,
                              "malformed lever override '" + std::string(tok) +
                                  "'; both key and value must be non-empty");
        }
        LeverResult step = scratch.set(key, val, source, opts);
        if (!step.ok()) {
            return step;
        }
        aggregate.warnings.insert(aggregate.warnings.end(),
                                  step.warnings.begin(),
                                  step.warnings.end());
    }

    *this = std::move(scratch);
    return aggregate;
}

LeverResult SpeedLevers::apply_cli_args(std::span<const std::string_view> args,
                                        std::vector<std::string>* remaining_args,
                                        LeverApplyOptions opts) {
    SpeedLevers scratch = *this;
    std::vector<std::string> passthrough;
    LeverResult aggregate;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        if (arg == "--lever" || arg == "--levers") {
            if (i + 1 >= args.size()) {
                return make_error(LeverStatus::InvalidArg, arg,
                                  "flag '" + std::string(arg) + "' requires a 'key=value' argument");
            }
            const std::string_view val = args[++i];
            LeverResult step = (arg == "--lever")
                                   ? [&]() {
                                         const size_t eq = val.find('=');
                                         if (eq == std::string_view::npos) {
                                             return make_error(
                                                 LeverStatus::InvalidArg, val,
                                                 "flag '--lever' expects 'key=value', got '" +
                                                     std::string(val) + "'");
                                         }
                                         return scratch.set(val.substr(0, eq), val.substr(eq + 1),
                                                            LeverSource::Cli, opts);
                                     }()
                                   : scratch.parse_overrides(val, LeverSource::Cli, opts);
            if (!step.ok()) {
                return step;
            }
            aggregate.warnings.insert(aggregate.warnings.end(),
                                      step.warnings.begin(),
                                      step.warnings.end());
        } else if (arg.rfind("--lever=", 0) == 0) {
            const std::string_view val = arg.substr(8);
            const size_t eq = val.find('=');
            if (eq == std::string_view::npos) {
                return make_error(LeverStatus::InvalidArg, val,
                                  "flag '--lever=' expects 'key=value', got '" +
                                      std::string(val) + "'");
            }
            LeverResult step =
                scratch.set(val.substr(0, eq), val.substr(eq + 1), LeverSource::Cli, opts);
            if (!step.ok()) {
                return step;
            }
            aggregate.warnings.insert(aggregate.warnings.end(),
                                      step.warnings.begin(),
                                      step.warnings.end());
        } else if (arg.rfind("--levers=", 0) == 0) {
            LeverResult step =
                scratch.parse_overrides(arg.substr(9), LeverSource::Cli, opts);
            if (!step.ok()) {
                return step;
            }
            aggregate.warnings.insert(aggregate.warnings.end(),
                                      step.warnings.begin(),
                                      step.warnings.end());
        } else if (remaining_args) {
            passthrough.emplace_back(arg);
        }
    }

    *this = std::move(scratch);
    if (remaining_args) {
        remaining_args->insert(remaining_args->end(),
                               std::make_move_iterator(passthrough.begin()),
                               std::make_move_iterator(passthrough.end()));
    }
    return aggregate;
}

LeverResult SpeedLevers::apply_env_pairs(
    std::span<const std::pair<std::string, std::string>> env_pairs,
    LeverApplyOptions opts) {
    constexpr std::string_view kPrefix = "BANZ_LEVER_";
    constexpr std::string_view kBulk = "BANZ_LEVERS";

    std::vector<std::string_view> bulk_values;
    std::vector<std::pair<std::string, std::string_view>> singles;

    for (const auto& [k, v] : env_pairs) {
        if (k == kBulk) {
            bulk_values.push_back(v);
        } else if (k.size() > kPrefix.size() &&
                   std::string_view(k).substr(0, kPrefix.size()) == kPrefix) {
            singles.emplace_back(k, std::string_view(v));
        }
    }

    std::sort(singles.begin(), singles.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    SpeedLevers scratch = *this;
    LeverResult aggregate;

    for (std::string_view bulk : bulk_values) {
        LeverResult step = scratch.parse_overrides(bulk, LeverSource::Env, opts);
        if (!step.ok()) {
            return step;
        }
        aggregate.warnings.insert(aggregate.warnings.end(),
                                  step.warnings.begin(),
                                  step.warnings.end());
    }

    for (const auto& [env_key, env_val] : singles) {
        const std::string_view suffix = std::string_view(env_key).substr(kPrefix.size());
        LeverResult step = scratch.set(suffix, env_val, LeverSource::Env, opts);
        if (!step.ok()) {
            step.error = "env " + env_key + ": " + step.error;
            return step;
        }
        aggregate.warnings.insert(aggregate.warnings.end(),
                                  step.warnings.begin(),
                                  step.warnings.end());
    }

    *this = std::move(scratch);
    return aggregate;
}

LeverResult SpeedLevers::apply_process_env(LeverApplyOptions opts) {
    std::vector<std::pair<std::string, std::string>> pairs;
#if defined(_WIN32)
    char** envp = _environ;
#elif defined(__APPLE__)
    char** envp = *_NSGetEnviron();
#else
    char** envp = environ;
#endif
    if (envp) {
        for (char** p = envp; *p != nullptr; ++p) {
            const std::string_view entry(*p);
            const size_t eq = entry.find('=');
            if (eq == std::string_view::npos) {
                continue;
            }
            const std::string_view key = entry.substr(0, eq);
            if (key == "BANZ_LEVERS" || key.rfind("BANZ_LEVER_", 0) == 0) {
                pairs.emplace_back(std::string(key), std::string(entry.substr(eq + 1)));
            }
        }
    }
    return apply_env_pairs(pairs, opts);
}

LeverResult SpeedLevers::merge_levers_json(std::string_view json_utf8,
                                           LeverSource source,
                                           LeverApplyOptions opts) {
    MiniJsonParser parser(json_utf8);
    std::vector<JsonScalarEntry> entries;
    if (!parser.parse_levers_object(entries)) {
        return make_error(LeverStatus::JsonParseError, "", parser.error());
    }
    if (!parser.at_end()) {
        return make_error(LeverStatus::JsonParseError, "",
                          "unexpected trailing content after JSON levers object");
    }
    return apply_json_entries(*this, entries, source, opts);
}

LeverResult SpeedLevers::merge_model_spec_json(std::string_view json_utf8,
                                               LeverApplyOptions opts) {
    MiniJsonParser parser(json_utf8);
    std::optional<std::string> spec_model_id;
    std::optional<std::string> spec_kv_dtype;
    std::vector<JsonScalarEntry> entries;
    if (!parser.parse_model_spec(spec_model_id, spec_kv_dtype, entries)) {
        return make_error(LeverStatus::JsonParseError, "", parser.error());
    }
    if (!parser.at_end()) {
        return make_error(LeverStatus::JsonParseError, "",
                          "unexpected trailing content after model spec JSON");
    }

    // Validate declared kv_cache.dtype against the pre-merge policy BEFORE applying
    // the model spec's own levers so a spec cannot switch off its own 4-bit check.
    if (opts.check_spec_kv_dtype && spec_kv_dtype.has_value()) {
        LeverResult kv_check = check_kv_dtype_policy(*spec_kv_dtype, enforce_4bit_kv_policy);
        if (!kv_check.ok()) {
            kv_check.error = "model spec kv_cache.dtype: " + kv_check.error;
            return kv_check;
        }
    }

    SpeedLevers scratch = *this;
    if (spec_model_id.has_value() && !spec_model_id->empty()) {
        scratch.model_id = *spec_model_id;
    }

    LeverResult res = apply_json_entries(scratch, entries, LeverSource::ModelSpec, opts);
    if (!res.ok()) {
        return res;
    }

    *this = std::move(scratch);
    return res;
}

LeverResult SpeedLevers::validate(LeverApplyOptions opts) const {
    if (dynamic_edma_wd_ctxt) {
        return make_error(LeverStatus::HwFaultGated, "dynamic_edma_wd_ctxt",
                          std::string(kEdmaFaultMessage));
    }
    if (qwen4_swz_f8) {
        return make_error(LeverStatus::HwFaultGated, "qwen4_swz_f8",
                          std::string(kQwen4SwzF8NoGoMessage));
    }
    if (b2b_no_fence) {
        return make_error(LeverStatus::HwFaultGated, "b2b_no_fence",
                          std::string(kB2bNoFenceNoGoMessage));
    }
    if (enforce_4bit_kv_policy && kv_bits_per_elem() > kMaxPolicyKvBitsPerElem) {
        return make_error(LeverStatus::KvPolicyViolation, "kv_mode",
                          "kv_mode exceeds permanent <= 4.0 bits/elem KV policy");
    }
    if (!opts.allow_experimental) {
        for (const auto& d : kCatalog) {
            if (is_experimental_active(*this, d)) {
                return make_error(LeverStatus::ExperimentalGated, d.name,
                                  "experimental lever '" + std::string(d.name) +
                                      "' is enabled under strict production policy: " +
                                      std::string(d.gate_reason));
            }
        }
    }
    LeverResult ok;
    ok.warnings = active_warnings();
    return ok;
}

std::vector<std::string> SpeedLevers::active_warnings() const {
    std::vector<std::string> out;
    for (const auto& d : kCatalog) {
        if (is_experimental_active(*this, d)) {
            out.push_back("experimental lever '" + std::string(d.name) +
                          "' is ON: " + std::string(d.gate_reason));
        }
    }
    if (skip_load_crc && parallel_load_crc) {
        out.push_back("skip_load_crc=on supersedes parallel_load_crc=on during .bnzw loading");
    }
    if (reasoning_effort == ReasoningEffort::XHigh && is_glm_model_id(model_id)) {
        out.push_back("reasoning_effort='xhigh' auto-maps to wire effort 'max' for GLM model '" +
                      model_id + "'");
    }
    return out;
}

ReasoningEffort SpeedLevers::resolved_reasoning_effort(
    std::string_view model_id_override) const noexcept {
    const std::string_view trimmed_override = trim_ascii(model_id_override);
    const std::string_view target_id =
        trimmed_override.empty() ? std::string_view(model_id) : trimmed_override;
    if (reasoning_effort == ReasoningEffort::XHigh && is_glm_model_id(target_id)) {
        return ReasoningEffort::Max;
    }
    return reasoning_effort;
}

std::string_view SpeedLevers::resolved_reasoning_effort_str(
    std::string_view model_id_override) const noexcept {
    return to_string(resolved_reasoning_effort(model_id_override));
}

std::string_view SpeedLevers::effective_load_crc_mode() const noexcept {
    if (skip_load_crc) {
        return "skip";
    }
    return parallel_load_crc ? "parallel" : "serial";
}

double SpeedLevers::kv_bits_per_elem() const noexcept {
    switch (kv_mode) {
        case KvMode::Int4:     return 4.0;
        case KvMode::FwhtInt4: return 4.0;
        case KvMode::Pure3Bit: return 3.125;
    }
    return 4.0;
}

std::string SpeedLevers::to_flat_json() const {
    std::string out;
    out.reserve(2048);
    out.push_back('{');
    for (size_t i = 0; i < kSpeedLeverCount; ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        const auto& d = kCatalog[i];
        append_json_escaped(out, d.name);
        out.push_back(':');
        if (d.type == LeverType::Bool) {
            const bool* ptr = bool_slot(*this, d.id);
            out += ((ptr && *ptr) ? "true" : "false");
        } else {
            append_json_escaped(out, get_string(d.id));
        }
    }
    out.push_back('}');
    return out;
}

std::string SpeedLevers::to_json(bool include_catalog_details) const {
    size_t safe_cnt = 0;
    size_t exp_cnt = 0;
    size_t exp_on_cnt = 0;
    size_t gated_cnt = 0;
    for (const auto& d : kCatalog) {
        if (d.safety == LeverSafety::Safe) {
            ++safe_cnt;
        } else if (d.safety == LeverSafety::Experimental) {
            ++exp_cnt;
            if (is_experimental_active(*this, d)) {
                ++exp_on_cnt;
            }
        } else {
            ++gated_cnt;
        }
    }

    const std::vector<std::string> warns = active_warnings();
    std::string out;
    out.reserve(include_catalog_details ? 20480 : 4096);
    out += "{\"schema_version\":";
    out += std::to_string(kSpeedLeversSchemaVersion);
    out += ",\"lever_count\":";
    out += std::to_string(kSpeedLeverCount);
    out += ",\"model_id\":";
    if (model_id.empty()) {
        out += "null";
    } else {
        append_json_escaped(out, model_id);
    }
    out += ",\"resolved_reasoning_effort\":";
    append_json_escaped(out, resolved_reasoning_effort_str());
    out += ",\"effective_load_crc_mode\":";
    append_json_escaped(out, effective_load_crc_mode());
    out += ",\"kv_bits_per_elem\":";
    out += format_bits(kv_bits_per_elem());
    out += ",\"summary\":{\"safe\":";
    out += std::to_string(safe_cnt);
    out += ",\"experimental\":";
    out += std::to_string(exp_cnt);
    out += ",\"experimental_enabled\":";
    out += std::to_string(exp_on_cnt);
    out += ",\"hw_fault_gated\":";
    out += std::to_string(gated_cnt);
    out += ",\"overridden\":";
    out += std::to_string(overridden_count());
    out += "},\"warnings\":[";
    for (size_t i = 0; i < warns.size(); ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        append_json_escaped(out, warns[i]);
    }
    out += "],\"levers\":[";
    for (size_t i = 0; i < kSpeedLeverCount; ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        const auto& d = kCatalog[i];
        out += "{\"name\":";
        append_json_escaped(out, d.name);
        out += ",\"category\":";
        append_json_escaped(out, to_string(d.category));
        out += ",\"type\":";
        append_json_escaped(out, to_string(d.type));
        out += ",\"value\":";
        if (d.type == LeverType::Bool) {
            const bool* ptr = bool_slot(*this, d.id);
            out += ((ptr && *ptr) ? "true" : "false");
        } else {
            append_json_escaped(out, get_string(d.id));
        }
        out += ",\"default\":";
        if (d.type == LeverType::Bool) {
            out += d.default_value;
        } else {
            append_json_escaped(out, d.default_value);
        }
        out += ",\"source\":";
        append_json_escaped(out, to_string(sources[i]));
        out += ",\"overridden\":";
        out += (is_overridden(d.id) ? "true" : "false");
        out += ",\"safety\":";
        append_json_escaped(out, to_string(d.safety));
        if (d.id == LeverId::ReasoningEffort) {
            out += ",\"wire_value\":";
            append_json_escaped(out, resolved_reasoning_effort_str());
        }
        if (include_catalog_details) {
            out += ",\"allowed_values\":";
            append_csv_json_array(out, d.allowed_values_csv);
            out += ",\"env_var\":";
            append_json_escaped(out, d.env_var);
            out += ",\"description\":";
            append_json_escaped(out, d.description);
            if (!d.gate_reason.empty()) {
                out += ",\"gate_reason\":";
                append_json_escaped(out, d.gate_reason);
            }
        }
        out.push_back('}');
    }
    out += "]}";
    return out;
}

BanzSpeedLeversC SpeedLevers::to_c_abi() const noexcept {
    BanzSpeedLeversC c{};
    c.abi_version = BANZ_LEVER_ABI_VERSION;
    c.struct_size = static_cast<uint32_t>(sizeof(BanzSpeedLeversC));

    c.async_cached_ccb = async_cached_ccb ? 1u : 0u;
    c.warm_tpc_icache = warm_tpc_icache ? 1u : 0u;
    c.barrier_collapse = barrier_collapse ? 1u : 0u;
    c.b2b_no_fence = b2b_no_fence ? 1u : 0u;
    c.ecb_cmd_sfg = ecb_cmd_sfg ? 1u : 0u;
    c.high_priority_stream = high_priority_stream ? 1u : 0u;
    c.raw_fence_spin = raw_fence_spin ? 1u : 0u;
    c.depth2_enqueue_ahead = depth2_enqueue_ahead ? 1u : 0u;
    c.two_lane_directwave = two_lane_directwave ? 1u : 0u;
    c.chained_step_ecb = chained_step_ecb ? 1u : 0u;
    c.tpc_two_boxes = tpc_two_boxes ? 1u : 0u;
    c.resident_hot_swap = resident_hot_swap ? 1u : 0u;
    c.tdp_600w_lock = tdp_600w_lock ? 1u : 0u;
    c.lean_numa1_pin = lean_numa1_pin ? 1u : 0u;

    c.prmoe_swz_f8 = prmoe_swz_f8 ? 1u : 0u;
    c.prmoe_expert_dedup = prmoe_expert_dedup ? 1u : 0u;
    c.prmoe_fp8_act = prmoe_fp8_act ? 1u : 0u;
    c.fused_hc_post_norm = fused_hc_post_norm ? 1u : 0u;
    c.fused_hc_pre_mix = fused_hc_pre_mix ? 1u : 0u;
    c.gdn_diag_inv16 = gdn_diag_inv16 ? 1u : 0u;
    c.kda_prefill_causal = kda_prefill_causal ? 1u : 0u;
    c.ple_host_pdma_overlap = ple_host_pdma_overlap ? 1u : 0u;

    c.ocp_fp8_div2 = ocp_fp8_div2 ? 1u : 0u;
    c.dense_fp8_143 = dense_fp8_143 ? 1u : 0u;
    c.lm_head_fp8_143 = lm_head_fp8_143 ? 1u : 0u;
    c.mme_rmw_bf16_add = mme_rmw_bf16_add ? 1u : 0u;
    c.mme_dual_out_03ff = mme_dual_out_03ff ? 1u : 0u;
    c.sram_lm_head_shortlist = static_cast<uint8_t>(sram_lm_head_shortlist);
    c.sub4_weight_unpack = static_cast<uint8_t>(sub4_weight_unpack);

    c.sram_arena_persist = sram_arena_persist ? 1u : 0u;
    c.sram_hot_expert_pin = sram_hot_expert_pin ? 1u : 0u;
    c.static_qman_5edma = static_qman_5edma ? 1u : 0u;
    c.dynamic_edma_wd_ctxt = dynamic_edma_wd_ctxt ? 1u : 0u;

    c.drafter_mode = static_cast<uint8_t>(drafter_mode);
    c.dflash2_early_tap_overlap = dflash2_early_tap_overlap ? 1u : 0u;
    c.adaptive_curve_k = adaptive_curve_k ? 1u : 0u;
    c.ple_conv_spec_rollback = ple_conv_spec_rollback ? 1u : 0u;

    c.kv_mode = static_cast<uint8_t>(kv_mode);
    c.enforce_4bit_kv_policy = enforce_4bit_kv_policy ? 1u : 0u;
    c.cascade_prefix_attn = cascade_prefix_attn ? 1u : 0u;
    c.prefix_prefill_skip = prefix_prefill_skip ? 1u : 0u;

    c.fast_ar_shm = fast_ar_shm ? 1u : 0u;
    c.pdma_tx_bf16_add = pdma_tx_bf16_add ? 1u : 0u;
    c.split_half_mme_ar = split_half_mme_ar ? 1u : 0u;
    c.direct_scaleup_nic = direct_scaleup_nic ? 1u : 0u;

    c.skip_load_crc = skip_load_crc ? 1u : 0u;
    c.parallel_load_crc = parallel_load_crc ? 1u : 0u;
    c.load_odirect = load_odirect ? 1u : 0u;
    c.pdma_4mib_double_buf = pdma_4mib_double_buf ? 1u : 0u;

    c.nanoflow_mixed_step = nanoflow_mixed_step ? 1u : 0u;
    c.thinking_always_on = thinking_always_on ? 1u : 0u;
    c.preserve_thinking = preserve_thinking ? 1u : 0u;
    c.reasoning_effort = static_cast<uint8_t>(reasoning_effort);

    c.mme_grouped_moe_prefill = mme_grouped_moe_prefill ? 1u : 0u;
    c.mme_grouped_moe_decode = mme_grouped_moe_decode ? 1u : 0u;
    c.mme_longctx_attn = mme_longctx_attn ? 1u : 0u;
    c.splitkv_int4_inline = splitkv_int4_inline ? 1u : 0u;
    c.qo_side_fwht = qo_side_fwht ? 1u : 0u;
    c.batched_dsa_indexer_mme = batched_dsa_indexer_mme ? 1u : 0u;
    c.decode_compact_elfs = decode_compact_elfs ? 1u : 0u;
    c.inner_layer_fusion = inner_layer_fusion ? 1u : 0u;
    c.expert_parallel_moe = static_cast<uint8_t>(expert_parallel_moe);
    c.batched_drafter_oncard = batched_drafter_oncard ? 1u : 0u;
    c.hugepages_dma = hugepages_dma ? 1u : 0u;

    c.mme_prefill_flash_attn = mme_prefill_flash_attn ? 1u : 0u;
    c.mme_prefill_flash_fp8 = mme_prefill_flash_fp8 ? 1u : 0u;
    c.fwht_k_fp8_mme = fwht_k_fp8_mme ? 1u : 0u;
    c.diag_k_scale_eq = diag_k_scale_eq ? 1u : 0u;
    c.fp6_weight_unpack = static_cast<uint8_t>(fp6_weight_unpack);
    c.edma5_sram_prefetch = edma5_sram_prefetch ? 1u : 0u;
    c.prmoe_grp8_decode = prmoe_grp8_decode ? 1u : 0u;
    c.adaptive_spec_depth = adaptive_spec_depth ? 1u : 0u;
    c.native_mtp_draft = native_mtp_draft ? 1u : 0u;
    c.prompt_lookup_spec = prompt_lookup_spec ? 1u : 0u;
    c.slim_decode_swiglu_elf = slim_decode_swiglu_elf ? 1u : 0u;
    c.slim_decode_splitkv_short = slim_decode_splitkv_short ? 1u : 0u;
    c.prmoe_f8mac = prmoe_f8mac ? 1u : 0u;
    c.qwen4_swz_f8 = qwen4_swz_f8 ? 1u : 0u;

    for (size_t i = 0; i < kSpeedLeverCount; ++i) {
        c.sources[i] = static_cast<uint8_t>(sources[i]);
    }
    const size_t copy_len = std::min(model_id.size(), static_cast<size_t>(BANZ_LEVER_MODEL_ID_MAX - 1u));
    if (copy_len > 0) {
        std::memcpy(c.model_id, model_id.data(), copy_len);
    }
    c.model_id[copy_len] = '\0';
    return c;
}

std::optional<SpeedLevers> SpeedLevers::from_c_abi(const BanzSpeedLeversC& raw,
                                                   std::string* err_out) {
    if (raw.abi_version != BANZ_LEVER_ABI_VERSION ||
        raw.struct_size != sizeof(BanzSpeedLeversC)) {
        if (err_out) {
            *err_out = "BanzSpeedLeversC ABI version or struct_size mismatch";
        }
        return std::nullopt;
    }
    if (raw.sram_lm_head_shortlist > static_cast<uint8_t>(ShortlistSize::K32)) {
        if (err_out) *err_out = "invalid C ABI sram_lm_head_shortlist enum value";
        return std::nullopt;
    }
    if (raw.sub4_weight_unpack > static_cast<uint8_t>(Sub4WeightUnpack::Nvfp4)) {
        if (err_out) *err_out = "invalid C ABI sub4_weight_unpack enum value";
        return std::nullopt;
    }
    if (raw.drafter_mode > static_cast<uint8_t>(DrafterMode::PromptLookup)) {
        if (err_out) *err_out = "invalid C ABI drafter_mode enum value";
        return std::nullopt;
    }
    if (raw.kv_mode > static_cast<uint8_t>(KvMode::Pure3Bit)) {
        if (err_out) *err_out = "invalid C ABI kv_mode enum value";
        return std::nullopt;
    }
    if (raw.reasoning_effort > static_cast<uint8_t>(ReasoningEffort::Low)) {
        if (err_out) *err_out = "invalid C ABI reasoning_effort enum value";
        return std::nullopt;
    }
    if (raw.expert_parallel_moe > static_cast<uint8_t>(ExpertParallelMode::Ep8)) {
        if (err_out) *err_out = "invalid C ABI expert_parallel_moe enum value";
        return std::nullopt;
    }
    if (raw.fp6_weight_unpack > static_cast<uint8_t>(Fp6WeightUnpack::Int6)) {
        if (err_out) *err_out = "invalid C ABI fp6_weight_unpack enum value";
        return std::nullopt;
    }

    SpeedLevers l;
    l.async_cached_ccb = raw.async_cached_ccb != 0u;
    l.warm_tpc_icache = raw.warm_tpc_icache != 0u;
    l.barrier_collapse = raw.barrier_collapse != 0u;
    l.b2b_no_fence = raw.b2b_no_fence != 0u;
    l.ecb_cmd_sfg = raw.ecb_cmd_sfg != 0u;
    l.high_priority_stream = raw.high_priority_stream != 0u;
    l.raw_fence_spin = raw.raw_fence_spin != 0u;
    l.depth2_enqueue_ahead = raw.depth2_enqueue_ahead != 0u;
    l.two_lane_directwave = raw.two_lane_directwave != 0u;
    l.chained_step_ecb = raw.chained_step_ecb != 0u;
    l.tpc_two_boxes = raw.tpc_two_boxes != 0u;
    l.resident_hot_swap = raw.resident_hot_swap != 0u;
    l.tdp_600w_lock = raw.tdp_600w_lock != 0u;
    l.lean_numa1_pin = raw.lean_numa1_pin != 0u;

    l.prmoe_swz_f8 = raw.prmoe_swz_f8 != 0u;
    l.prmoe_expert_dedup = raw.prmoe_expert_dedup != 0u;
    l.prmoe_fp8_act = raw.prmoe_fp8_act != 0u;
    l.fused_hc_post_norm = raw.fused_hc_post_norm != 0u;
    l.fused_hc_pre_mix = raw.fused_hc_pre_mix != 0u;
    l.gdn_diag_inv16 = raw.gdn_diag_inv16 != 0u;
    l.kda_prefill_causal = raw.kda_prefill_causal != 0u;
    l.ple_host_pdma_overlap = raw.ple_host_pdma_overlap != 0u;

    l.ocp_fp8_div2 = raw.ocp_fp8_div2 != 0u;
    l.dense_fp8_143 = raw.dense_fp8_143 != 0u;
    l.lm_head_fp8_143 = raw.lm_head_fp8_143 != 0u;
    l.mme_rmw_bf16_add = raw.mme_rmw_bf16_add != 0u;
    l.mme_dual_out_03ff = raw.mme_dual_out_03ff != 0u;
    l.sram_lm_head_shortlist = static_cast<ShortlistSize>(raw.sram_lm_head_shortlist);
    l.sub4_weight_unpack = static_cast<Sub4WeightUnpack>(raw.sub4_weight_unpack);

    l.sram_arena_persist = raw.sram_arena_persist != 0u;
    l.sram_hot_expert_pin = raw.sram_hot_expert_pin != 0u;
    l.static_qman_5edma = raw.static_qman_5edma != 0u;
    l.dynamic_edma_wd_ctxt = raw.dynamic_edma_wd_ctxt != 0u;

    l.drafter_mode = static_cast<DrafterMode>(raw.drafter_mode);
    l.dflash2_early_tap_overlap = raw.dflash2_early_tap_overlap != 0u;
    l.adaptive_curve_k = raw.adaptive_curve_k != 0u;
    l.ple_conv_spec_rollback = raw.ple_conv_spec_rollback != 0u;

    l.kv_mode = static_cast<KvMode>(raw.kv_mode);
    l.enforce_4bit_kv_policy = raw.enforce_4bit_kv_policy != 0u;
    l.cascade_prefix_attn = raw.cascade_prefix_attn != 0u;
    l.prefix_prefill_skip = raw.prefix_prefill_skip != 0u;

    l.fast_ar_shm = raw.fast_ar_shm != 0u;
    l.pdma_tx_bf16_add = raw.pdma_tx_bf16_add != 0u;
    l.split_half_mme_ar = raw.split_half_mme_ar != 0u;
    l.direct_scaleup_nic = raw.direct_scaleup_nic != 0u;

    l.skip_load_crc = raw.skip_load_crc != 0u;
    l.parallel_load_crc = raw.parallel_load_crc != 0u;
    l.load_odirect = raw.load_odirect != 0u;
    l.pdma_4mib_double_buf = raw.pdma_4mib_double_buf != 0u;

    l.nanoflow_mixed_step = raw.nanoflow_mixed_step != 0u;
    l.thinking_always_on = raw.thinking_always_on != 0u;
    l.preserve_thinking = raw.preserve_thinking != 0u;
    l.reasoning_effort = static_cast<ReasoningEffort>(raw.reasoning_effort);

    l.mme_grouped_moe_prefill = raw.mme_grouped_moe_prefill != 0u;
    l.mme_grouped_moe_decode = raw.mme_grouped_moe_decode != 0u;
    l.mme_longctx_attn = raw.mme_longctx_attn != 0u;
    l.splitkv_int4_inline = raw.splitkv_int4_inline != 0u;
    l.qo_side_fwht = raw.qo_side_fwht != 0u;
    l.batched_dsa_indexer_mme = raw.batched_dsa_indexer_mme != 0u;
    l.decode_compact_elfs = raw.decode_compact_elfs != 0u;
    l.inner_layer_fusion = raw.inner_layer_fusion != 0u;
    l.expert_parallel_moe = static_cast<ExpertParallelMode>(raw.expert_parallel_moe);
    l.batched_drafter_oncard = raw.batched_drafter_oncard != 0u;
    l.hugepages_dma = raw.hugepages_dma != 0u;

    l.mme_prefill_flash_attn = raw.mme_prefill_flash_attn != 0u;
    l.mme_prefill_flash_fp8 = raw.mme_prefill_flash_fp8 != 0u;
    l.fwht_k_fp8_mme = raw.fwht_k_fp8_mme != 0u;
    l.diag_k_scale_eq = raw.diag_k_scale_eq != 0u;
    l.fp6_weight_unpack = static_cast<Fp6WeightUnpack>(raw.fp6_weight_unpack);
    l.edma5_sram_prefetch = raw.edma5_sram_prefetch != 0u;
    l.prmoe_grp8_decode = raw.prmoe_grp8_decode != 0u;
    l.adaptive_spec_depth = raw.adaptive_spec_depth != 0u;
    l.native_mtp_draft = raw.native_mtp_draft != 0u;
    l.prompt_lookup_spec = raw.prompt_lookup_spec != 0u;
    l.slim_decode_swiglu_elf = raw.slim_decode_swiglu_elf != 0u;
    l.slim_decode_splitkv_short = raw.slim_decode_splitkv_short != 0u;
    l.prmoe_f8mac = raw.prmoe_f8mac != 0u;
    l.qwen4_swz_f8 = raw.qwen4_swz_f8 != 0u;

    for (size_t i = 0; i < kSpeedLeverCount; ++i) {
        if (raw.sources[i] > static_cast<uint8_t>(LeverSource::RuntimeApi)) {
            if (err_out) *err_out = "invalid C ABI lever source value";
            return std::nullopt;
        }
        l.sources[i] = static_cast<LeverSource>(raw.sources[i]);
    }

    const void* nul = std::memchr(raw.model_id, '\0', BANZ_LEVER_MODEL_ID_MAX);
    const size_t mid_len = nul
                               ? static_cast<size_t>(static_cast<const char*>(nul) - raw.model_id)
                               : static_cast<size_t>(BANZ_LEVER_MODEL_ID_MAX);
    l.model_id.assign(raw.model_id, mid_len);
    return l;
}

LeverResult parse_overrides(std::string_view overrides_csv,
                            SpeedLevers& levers,
                            LeverSource source,
                            LeverApplyOptions opts) {
    return levers.parse_overrides(overrides_csv, source, opts);
}

} // namespace banz

// ---------------------------------------------------------------------------
// Plain C ABI implementations
// ---------------------------------------------------------------------------

extern "C" {

uint32_t banz_levers_abi_version(void) {
    return BANZ_LEVER_ABI_VERSION;
}

size_t banz_levers_count(void) {
    return BANZ_LEVER_COUNT;
}

int banz_levers_get_info(size_t index, BanzLeverInfoC* out_info) {
    try {
        if (!out_info || index >= banz::kSpeedLeverCount) {
            return 0;
        }
        const auto& d = banz::SpeedLevers::catalog()[index];
        out_info->name = d.name.data();
        out_info->env_var = d.env_var.data();
        out_info->description = d.description.data();
        out_info->gate_reason = d.gate_reason.data();
        out_info->default_value = d.default_value.data();
        out_info->allowed_values_csv = d.allowed_values_csv.data();
        out_info->category = static_cast<uint8_t>(d.category);
        out_info->value_type = static_cast<uint8_t>(d.type);
        out_info->safety = static_cast<uint8_t>(d.safety);
        out_info->reserved = 0u;
        return 1;
    } catch (...) {
        return 0;
    }
}

void banz_levers_init_defaults(BanzSpeedLeversC* out_levers) {
    try {
        if (!out_levers) {
            return;
        }
        banz::SpeedLevers defaults;
        *out_levers = defaults.to_c_abi();
    } catch (...) {
        /* Never allow C++ exceptions to cross FFI boundary. */
    }
}

BanzLeverStatus banz_levers_set(BanzSpeedLeversC* levers,
                                const char* name,
                                const char* value,
                                int allow_experimental,
                                char* err_buf,
                                size_t err_buf_len) {
    try {
        banz::write_c_error(err_buf, err_buf_len, "");
        if (!levers || !name || !value) {
            banz::write_c_error(err_buf, err_buf_len, "null pointer passed to banz_levers_set");
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        std::string conv_err;
        auto cpp = banz::SpeedLevers::from_c_abi(*levers, &conv_err);
        if (!cpp.has_value()) {
            banz::write_c_error(err_buf, err_buf_len, conv_err);
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        banz::LeverApplyOptions opts{allow_experimental != 0, true};
        const auto r = cpp->set(name, value, banz::LeverSource::RuntimeApi, opts);
        if (!r.ok()) {
            banz::write_c_error(err_buf, err_buf_len, r.error);
            return banz::to_c_status(r.status);
        }
        const auto vr = cpp->validate(opts);
        if (!vr.ok()) {
            banz::write_c_error(err_buf, err_buf_len, vr.error);
            return banz::to_c_status(vr.status);
        }
        *levers = cpp->to_c_abi();
        return BANZ_LEVER_OK;
    } catch (const std::exception& ex) {
        banz::write_c_error(err_buf, err_buf_len, ex.what());
        return BANZ_LEVER_ERR_INVALID_ARG;
    } catch (...) {
        banz::write_c_error(err_buf, err_buf_len, "unexpected internal C++ exception");
        return BANZ_LEVER_ERR_INVALID_ARG;
    }
}

BanzLeverStatus banz_levers_parse_overrides(BanzSpeedLeversC* levers,
                                            const char* overrides_csv,
                                            int allow_experimental,
                                            char* err_buf,
                                            size_t err_buf_len) {
    try {
        banz::write_c_error(err_buf, err_buf_len, "");
        if (!levers || !overrides_csv) {
            banz::write_c_error(err_buf, err_buf_len,
                                "null pointer passed to banz_levers_parse_overrides");
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        std::string conv_err;
        auto cpp = banz::SpeedLevers::from_c_abi(*levers, &conv_err);
        if (!cpp.has_value()) {
            banz::write_c_error(err_buf, err_buf_len, conv_err);
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        banz::LeverApplyOptions opts{allow_experimental != 0, true};
        const auto r = cpp->parse_overrides(overrides_csv, banz::LeverSource::Cli, opts);
        if (!r.ok()) {
            banz::write_c_error(err_buf, err_buf_len, r.error);
            return banz::to_c_status(r.status);
        }
        const auto vr = cpp->validate(opts);
        if (!vr.ok()) {
            banz::write_c_error(err_buf, err_buf_len, vr.error);
            return banz::to_c_status(vr.status);
        }
        *levers = cpp->to_c_abi();
        return BANZ_LEVER_OK;
    } catch (const std::exception& ex) {
        banz::write_c_error(err_buf, err_buf_len, ex.what());
        return BANZ_LEVER_ERR_INVALID_ARG;
    } catch (...) {
        banz::write_c_error(err_buf, err_buf_len, "unexpected internal C++ exception");
        return BANZ_LEVER_ERR_INVALID_ARG;
    }
}

BanzLeverStatus banz_levers_apply_env(BanzSpeedLeversC* levers,
                                      int allow_experimental,
                                      char* err_buf,
                                      size_t err_buf_len) {
    try {
        banz::write_c_error(err_buf, err_buf_len, "");
        if (!levers) {
            banz::write_c_error(err_buf, err_buf_len,
                                "null pointer passed to banz_levers_apply_env");
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        std::string conv_err;
        auto cpp = banz::SpeedLevers::from_c_abi(*levers, &conv_err);
        if (!cpp.has_value()) {
            banz::write_c_error(err_buf, err_buf_len, conv_err);
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        banz::LeverApplyOptions opts{allow_experimental != 0, true};
        const auto r = cpp->apply_process_env(opts);
        if (!r.ok()) {
            banz::write_c_error(err_buf, err_buf_len, r.error);
            return banz::to_c_status(r.status);
        }
        const auto vr = cpp->validate(opts);
        if (!vr.ok()) {
            banz::write_c_error(err_buf, err_buf_len, vr.error);
            return banz::to_c_status(vr.status);
        }
        *levers = cpp->to_c_abi();
        return BANZ_LEVER_OK;
    } catch (const std::exception& ex) {
        banz::write_c_error(err_buf, err_buf_len, ex.what());
        return BANZ_LEVER_ERR_INVALID_ARG;
    } catch (...) {
        banz::write_c_error(err_buf, err_buf_len, "unexpected internal C++ exception");
        return BANZ_LEVER_ERR_INVALID_ARG;
    }
}

BanzLeverStatus banz_levers_merge_model_spec_json(BanzSpeedLeversC* levers,
                                                  const char* json_utf8,
                                                  size_t json_len,
                                                  int allow_experimental,
                                                  char* err_buf,
                                                  size_t err_buf_len) {
    try {
        banz::write_c_error(err_buf, err_buf_len, "");
        if (!levers || !json_utf8) {
            banz::write_c_error(err_buf, err_buf_len,
                                "null pointer passed to banz_levers_merge_model_spec_json");
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        std::string conv_err;
        auto cpp = banz::SpeedLevers::from_c_abi(*levers, &conv_err);
        if (!cpp.has_value()) {
            banz::write_c_error(err_buf, err_buf_len, conv_err);
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        banz::LeverApplyOptions opts{allow_experimental != 0, true};
        const auto r = cpp->merge_model_spec_json(std::string_view(json_utf8, json_len), opts);
        if (!r.ok()) {
            banz::write_c_error(err_buf, err_buf_len, r.error);
            return banz::to_c_status(r.status);
        }
        const auto vr = cpp->validate(opts);
        if (!vr.ok()) {
            banz::write_c_error(err_buf, err_buf_len, vr.error);
            return banz::to_c_status(vr.status);
        }
        *levers = cpp->to_c_abi();
        return BANZ_LEVER_OK;
    } catch (const std::exception& ex) {
        banz::write_c_error(err_buf, err_buf_len, ex.what());
        return BANZ_LEVER_ERR_INVALID_ARG;
    } catch (...) {
        banz::write_c_error(err_buf, err_buf_len, "unexpected internal C++ exception");
        return BANZ_LEVER_ERR_INVALID_ARG;
    }
}

BanzLeverStatus banz_levers_validate(const BanzSpeedLeversC* levers,
                                     int allow_experimental,
                                     char* err_buf,
                                     size_t err_buf_len) {
    try {
        banz::write_c_error(err_buf, err_buf_len, "");
        if (!levers) {
            banz::write_c_error(err_buf, err_buf_len,
                                "null pointer passed to banz_levers_validate");
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        std::string conv_err;
        const auto cpp = banz::SpeedLevers::from_c_abi(*levers, &conv_err);
        if (!cpp.has_value()) {
            banz::write_c_error(err_buf, err_buf_len, conv_err);
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        banz::LeverApplyOptions opts{allow_experimental != 0, true};
        const auto r = cpp->validate(opts);
        if (!r.ok()) {
            banz::write_c_error(err_buf, err_buf_len, r.error);
            return banz::to_c_status(r.status);
        }
        return BANZ_LEVER_OK;
    } catch (const std::exception& ex) {
        banz::write_c_error(err_buf, err_buf_len, ex.what());
        return BANZ_LEVER_ERR_INVALID_ARG;
    } catch (...) {
        banz::write_c_error(err_buf, err_buf_len, "unexpected internal C++ exception");
        return BANZ_LEVER_ERR_INVALID_ARG;
    }
}

const char* banz_levers_resolved_reasoning_effort(const BanzSpeedLeversC* levers,
                                                  const char* model_id_override) {
    try {
        if (!levers) {
            return "high";
        }
        const auto cpp = banz::SpeedLevers::from_c_abi(*levers);
        if (!cpp.has_value()) {
            return "high";
        }
        const std::string_view ov =
            model_id_override ? std::string_view(model_id_override) : std::string_view{};
        return cpp->resolved_reasoning_effort_str(ov).data();
    } catch (...) {
        return "high";
    }
}

BanzLeverStatus banz_levers_to_json(const BanzSpeedLeversC* levers,
                                    char* out_buf,
                                    size_t out_buf_len,
                                    size_t* out_written) {
    try {
        if (out_written) {
            *out_written = 0;
        }
        if (!levers) {
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        const auto cpp = banz::SpeedLevers::from_c_abi(*levers);
        if (!cpp.has_value()) {
            return BANZ_LEVER_ERR_INVALID_ARG;
        }
        const std::string json = cpp->to_json(true);
        const size_t needed = json.size() + 1u;
        if (!out_buf || out_buf_len < needed) {
            if (out_written) {
                *out_written = needed;
            }
            return BANZ_LEVER_ERR_BUFFER_TOO_SMALL;
        }
        std::memcpy(out_buf, json.data(), json.size());
        out_buf[json.size()] = '\0';
        if (out_written) {
            *out_written = json.size();
        }
        return BANZ_LEVER_OK;
    } catch (...) {
        if (out_written) {
            *out_written = 0;
        }
        return BANZ_LEVER_ERR_INVALID_ARG;
    }
}

} /* extern "C" */
