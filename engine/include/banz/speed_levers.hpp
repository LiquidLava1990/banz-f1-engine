// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Unified Toggleable Speed Lever Registry & Model-Spec Override System.
//
// Strictly clean-room Apache-2.0 header providing:
//   1. Plain C-compatible ABI (`BanzSpeedLeversC`, `banz_levers_*`) for FFI and C callers.
//   2. C++20 `namespace banz` typed registry (`SpeedLevers`) with 1:1 parity against
//      `server/src/speed_levers.rs`.
//
// Resolution precedence (lowest -> highest):
//   Default -> ModelSpec ("levers" JSON) -> Env (BANZ_LEVERS, BANZ_LEVER_*) -> Cli -> RuntimeApi.
//
// Hardware safety & policy invariants:
//   - `dynamic_edma_wd_ctxt` is `HwFaultGated`: ALWAYS rejected fail-closed on Gaudi 2
//     (`EDMA0..2_CORE HBW Read RRESP / Write BRESP`, see `SILICON_GATES_PASS3_RECEIPT.md`).
//   - `enforce_4bit_kv_policy` defaults to `true`: rejects `> 4.0 bits/elem` KV modes such as
//     `bf16` (16.0 b/e), `fp16` (16.0 b/e), `fp8_e4m3` (8.0 b/e), and `bit3_qjl1_425` (4.25 b/e).
//   - `reasoning_effort` defaults to `high` (never silent `max`) and auto-maps `xhigh -> max`
//     for GLM-family wire formatting (`glm-5.3-flash` / `glm53_flash`).

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BANZ_LEVER_ABI_VERSION 1u
#define BANZ_LEVER_COUNT 78u
#define BANZ_LEVER_CATEGORY_COUNT 9u
#define BANZ_LEVER_MODEL_ID_MAX 128u

typedef enum BanzLeverStatus {
    BANZ_LEVER_OK = 0,
    BANZ_LEVER_ERR_INVALID_ARG = 1,
    BANZ_LEVER_ERR_UNKNOWN_LEVER = 2,
    BANZ_LEVER_ERR_INVALID_VALUE = 3,
    BANZ_LEVER_ERR_HW_FAULT_GATED = 4,
    BANZ_LEVER_ERR_KV_POLICY = 5,
    BANZ_LEVER_ERR_EXPERIMENTAL_GATED = 6,
    BANZ_LEVER_ERR_JSON_PARSE = 7,
    BANZ_LEVER_ERR_BUFFER_TOO_SMALL = 8
} BanzLeverStatus;

typedef enum BanzLeverCategoryC {
    BANZ_LEVER_CAT_RUNTIME = 0,
    BANZ_LEVER_CAT_KERNELS = 1,
    BANZ_LEVER_CAT_MME = 2,
    BANZ_LEVER_CAT_MEMORY = 3,
    BANZ_LEVER_CAT_SPECULATION = 4,
    BANZ_LEVER_CAT_KV = 5,
    BANZ_LEVER_CAT_COLLECTIVES = 6,
    BANZ_LEVER_CAT_LOADER = 7,
    BANZ_LEVER_CAT_SCHEDULER = 8
} BanzLeverCategoryC;

typedef enum BanzLeverTypeC {
    BANZ_LEVER_TYPE_BOOL = 0,
    BANZ_LEVER_TYPE_ENUM = 1
} BanzLeverTypeC;

typedef enum BanzLeverSafetyC {
    BANZ_LEVER_SAFE = 0,
    BANZ_LEVER_EXPERIMENTAL = 1,
    BANZ_LEVER_HW_FAULT_GATED = 2
} BanzLeverSafetyC;

typedef enum BanzLeverSourceC {
    BANZ_LEVER_SRC_DEFAULT = 0,
    BANZ_LEVER_SRC_MODEL_SPEC = 1,
    BANZ_LEVER_SRC_ENV = 2,
    BANZ_LEVER_SRC_CLI = 3,
    BANZ_LEVER_SRC_RUNTIME_API = 4
} BanzLeverSourceC;

typedef enum BanzShortlistSizeC {
    BANZ_SHORTLIST_OFF = 0,
    BANZ_SHORTLIST_16K = 1,
    BANZ_SHORTLIST_32K = 2
} BanzShortlistSizeC;

typedef enum BanzSub4WeightUnpackC {
    BANZ_SUB4_OFF = 0,
    BANZ_SUB4_INT4 = 1,
    BANZ_SUB4_MXFP4 = 2,
    BANZ_SUB4_NVFP4 = 3
} BanzSub4WeightUnpackC;

typedef enum BanzDrafterModeC {
    BANZ_DRAFTER_OFF = 0,
    BANZ_DRAFTER_MTP = 1,
    BANZ_DRAFTER_DFLASH2 = 2,
    BANZ_DRAFTER_DSPINE2 = 3,
    BANZ_DRAFTER_DFLY2 = 4,
    BANZ_DRAFTER_PROMPT_LOOKUP = 5
} BanzDrafterModeC;

typedef enum BanzKvModeC {
    BANZ_KV_INT4 = 0,
    BANZ_KV_FWHT_INT4 = 1,
    BANZ_KV_PURE3BIT = 2
} BanzKvModeC;

typedef enum BanzReasoningEffortC {
    BANZ_EFFORT_HIGH = 0,
    BANZ_EFFORT_XHIGH = 1,
    BANZ_EFFORT_MAX = 2,
    BANZ_EFFORT_LOW = 3
} BanzReasoningEffortC;

typedef enum BanzExpertParallelModeC {
    BANZ_EP_OFF = 0,
    BANZ_EP_2 = 1,
    BANZ_EP_4 = 2,
    BANZ_EP_8 = 3
} BanzExpertParallelModeC;

typedef enum BanzFp6WeightUnpackC {
    BANZ_FP6_OFF = 0,
    BANZ_FP6_E3M2 = 1,
    BANZ_FP6_INT6 = 2
} BanzFp6WeightUnpackC;

typedef struct BanzLeverInfoC {
    const char* name;
    const char* env_var;
    const char* description;
    const char* gate_reason;
    const char* default_value;
    const char* allowed_values_csv;
    uint8_t     category;
    uint8_t     value_type;
    uint8_t     safety;
    uint8_t     reserved;
} BanzLeverInfoC;

/* Plain C-ABI flat mirror of all 78 speed levers + per-lever provenance + model_id. */
typedef struct BanzSpeedLeversC {
    uint32_t abi_version;
    uint32_t struct_size;

    /* runtime (14) */
    uint8_t async_cached_ccb;
    uint8_t warm_tpc_icache;
    uint8_t barrier_collapse;
    uint8_t b2b_no_fence;
    uint8_t ecb_cmd_sfg;
    uint8_t high_priority_stream;
    uint8_t raw_fence_spin;
    uint8_t depth2_enqueue_ahead;
    uint8_t two_lane_directwave;
    uint8_t chained_step_ecb;
    uint8_t tpc_two_boxes;
    uint8_t resident_hot_swap;
    uint8_t tdp_600w_lock;
    uint8_t lean_numa1_pin;

    /* kernels (8) */
    uint8_t prmoe_swz_f8;
    uint8_t prmoe_expert_dedup;
    uint8_t prmoe_fp8_act;
    uint8_t fused_hc_post_norm;
    uint8_t fused_hc_pre_mix;
    uint8_t gdn_diag_inv16;
    uint8_t kda_prefill_causal;
    uint8_t ple_host_pdma_overlap;

    /* mme (7) */
    uint8_t ocp_fp8_div2;
    uint8_t dense_fp8_143;
    uint8_t lm_head_fp8_143;
    uint8_t mme_rmw_bf16_add;
    uint8_t mme_dual_out_03ff;
    uint8_t sram_lm_head_shortlist; /* BanzShortlistSizeC */
    uint8_t sub4_weight_unpack;     /* BanzSub4WeightUnpackC */

    /* memory (4) */
    uint8_t sram_arena_persist;
    uint8_t sram_hot_expert_pin;
    uint8_t static_qman_5edma;
    uint8_t dynamic_edma_wd_ctxt;   /* HwFaultGated: ALWAYS 0 on Gaudi 2 */

    /* speculation (4) */
    uint8_t drafter_mode;           /* BanzDrafterModeC */
    uint8_t dflash2_early_tap_overlap;
    uint8_t adaptive_curve_k;
    uint8_t ple_conv_spec_rollback;

    /* kv (4) */
    uint8_t kv_mode;                /* BanzKvModeC */
    uint8_t enforce_4bit_kv_policy;
    uint8_t cascade_prefix_attn;
    uint8_t prefix_prefill_skip;

    /* collectives (4) */
    uint8_t fast_ar_shm;
    uint8_t pdma_tx_bf16_add;
    uint8_t split_half_mme_ar;
    uint8_t direct_scaleup_nic;

    /* loader (4) */
    uint8_t skip_load_crc;
    uint8_t parallel_load_crc;
    uint8_t load_odirect;
    uint8_t pdma_4mib_double_buf;

    /* scheduler (4) */
    uint8_t nanoflow_mixed_step;
    uint8_t thinking_always_on;
    uint8_t preserve_thinking;
    uint8_t reasoning_effort;       /* BanzReasoningEffortC */

    /* Pass-3 levers (11, indices 53..63) */
    uint8_t mme_grouped_moe_prefill;
    uint8_t mme_grouped_moe_decode;
    uint8_t mme_longctx_attn;
    uint8_t splitkv_int4_inline;
    uint8_t qo_side_fwht;
    uint8_t batched_dsa_indexer_mme;
    uint8_t decode_compact_elfs;
    uint8_t inner_layer_fusion;
    uint8_t expert_parallel_moe;    /* BanzExpertParallelModeC */
    uint8_t batched_drafter_oncard;
    uint8_t hugepages_dma;

    /* Pass-5 levers (12, indices 64..75) */
    uint8_t mme_prefill_flash_attn;
    uint8_t mme_prefill_flash_fp8;
    uint8_t fwht_k_fp8_mme;
    uint8_t diag_k_scale_eq;
    uint8_t fp6_weight_unpack;      /* BanzFp6WeightUnpackC */
    uint8_t edma5_sram_prefetch;
    uint8_t prmoe_grp8_decode;
    uint8_t adaptive_spec_depth;
    uint8_t native_mtp_draft;
    uint8_t prompt_lookup_spec;
    uint8_t slim_decode_swiglu_elf;
    uint8_t slim_decode_splitkv_short;

    /* Wave-9 registry split levers (2, indices 76..77) */
    uint8_t prmoe_f8mac;
    uint8_t qwen4_swz_f8;

    /* Provenance (`BanzLeverSourceC`) indexed 0..BANZ_LEVER_COUNT-1 */
    uint8_t sources[BANZ_LEVER_COUNT];

    /* Optional bound model_id (NUL-terminated UTF-8, empty if unbound). */
    char model_id[BANZ_LEVER_MODEL_ID_MAX];
} BanzSpeedLeversC;

uint32_t        banz_levers_abi_version(void);
size_t          banz_levers_count(void);
int             banz_levers_get_info(size_t index, BanzLeverInfoC* out_info);
void            banz_levers_init_defaults(BanzSpeedLeversC* out_levers);
BanzLeverStatus banz_levers_set(BanzSpeedLeversC* levers,
                                const char* name,
                                const char* value,
                                int allow_experimental,
                                char* err_buf,
                                size_t err_buf_len);
BanzLeverStatus banz_levers_parse_overrides(BanzSpeedLeversC* levers,
                                            const char* overrides_csv,
                                            int allow_experimental,
                                            char* err_buf,
                                            size_t err_buf_len);
BanzLeverStatus banz_levers_apply_env(BanzSpeedLeversC* levers,
                                      int allow_experimental,
                                      char* err_buf,
                                      size_t err_buf_len);
BanzLeverStatus banz_levers_merge_model_spec_json(BanzSpeedLeversC* levers,
                                                  const char* json_utf8,
                                                  size_t json_len,
                                                  int allow_experimental,
                                                  char* err_buf,
                                                  size_t err_buf_len);
BanzLeverStatus banz_levers_validate(const BanzSpeedLeversC* levers,
                                     int allow_experimental,
                                     char* err_buf,
                                     size_t err_buf_len);
const char*     banz_levers_resolved_reasoning_effort(const BanzSpeedLeversC* levers,
                                                      const char* model_id_override);
/* On BANZ_LEVER_ERR_BUFFER_TOO_SMALL, writes required buffer capacity (len + 1,
 * including trailing NUL) to *out_written. On BANZ_LEVER_OK, writes byte length
 * excluding trailing NUL (matching strlen(out_buf)) to *out_written. */
BanzLeverStatus banz_levers_to_json(const BanzSpeedLeversC* levers,
                                    char* out_buf,
                                    size_t out_buf_len,
                                    size_t* out_written);

#ifdef __cplusplus
} /* extern "C" */
#endif

#ifdef __cplusplus

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz {

inline constexpr uint32_t kSpeedLeversSchemaVersion = 1u;
inline constexpr size_t   kSpeedLeverCount = BANZ_LEVER_COUNT;
inline constexpr size_t   kSpeedLeverCategoryCount = BANZ_LEVER_CATEGORY_COUNT;
inline constexpr double   kMaxPolicyKvBitsPerElem = 4.0;

enum class LeverCategory : uint8_t {
    Runtime = 0,
    Kernels = 1,
    Mme = 2,
    Memory = 3,
    Speculation = 4,
    Kv = 5,
    Collectives = 6,
    Loader = 7,
    Scheduler = 8,
};

enum class LeverType : uint8_t {
    Bool = 0,
    Enum = 1,
};

enum class LeverSafety : uint8_t {
    Safe = 0,
    Experimental = 1,
    HwFaultGated = 2,
};

enum class LeverSource : uint8_t {
    Default = 0,
    ModelSpec = 1,
    Env = 2,
    Cli = 3,
    RuntimeApi = 4,
};

enum class LeverStatus : uint8_t {
    Ok = 0,
    InvalidArg = 1,
    UnknownLever = 2,
    InvalidValue = 3,
    HwFaultGated = 4,
    KvPolicyViolation = 5,
    ExperimentalGated = 6,
    JsonParseError = 7,
    BufferTooSmall = 8,
};

enum class ShortlistSize : uint8_t {
    Off = 0,
    K16 = 1,
    K32 = 2,
};

enum class Sub4WeightUnpack : uint8_t {
    Off = 0,
    Int4 = 1,
    Mxfp4 = 2,
    Nvfp4 = 3,
};

enum class DrafterMode : uint8_t {
    Off = 0,
    Mtp = 1,
    DFlash2 = 2,
    DSpine2 = 3,
    DFly2 = 4,
    PromptLookup = 5,
};

enum class KvMode : uint8_t {
    Int4 = 0,
    FwhtInt4 = 1,
    Pure3Bit = 2,
};

enum class ReasoningEffort : uint8_t {
    High = 0,
    XHigh = 1,
    Max = 2,
    Low = 3,
};

enum class ExpertParallelMode : uint8_t {
    Off = 0,
    Ep2 = 1,
    Ep4 = 2,
    Ep8 = 3,
};

enum class Fp6WeightUnpack : uint8_t {
    Off = 0,
    Fp6E3m2 = 1,
    Int6 = 2,
};

enum class LeverId : uint8_t {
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
};

struct LeverDescriptor {
    LeverId          id;
    std::string_view name;
    std::string_view env_var;
    LeverCategory    category;
    LeverType        type;
    LeverSafety      safety;
    std::string_view default_value;
    std::string_view allowed_values_csv;
    std::string_view description;
    std::string_view gate_reason;
};

struct LeverApplyOptions {
    bool allow_experimental = true;
    bool check_spec_kv_dtype = true;

    static constexpr LeverApplyOptions permissive() noexcept {
        return LeverApplyOptions{true, true};
    }

    static constexpr LeverApplyOptions strict_production() noexcept {
        return LeverApplyOptions{false, true};
    }
};

struct LeverResult {
    LeverStatus              status = LeverStatus::Ok;
    std::string              lever_name;
    std::string              error;
    std::vector<std::string> warnings;

    [[nodiscard]] bool ok() const noexcept { return status == LeverStatus::Ok; }
    explicit operator bool() const noexcept { return ok(); }
};

struct SpeedLevers {
    // runtime (14)
    bool async_cached_ccb = true;
    bool warm_tpc_icache = true;
    bool barrier_collapse = true;
    bool b2b_no_fence = false;
    bool ecb_cmd_sfg = true;
    bool high_priority_stream = true;
    bool raw_fence_spin = true;
    bool depth2_enqueue_ahead = true;
    bool two_lane_directwave = false;
    bool chained_step_ecb = false;
    bool tpc_two_boxes = false;
    bool resident_hot_swap = true;
    bool tdp_600w_lock = true;
    bool lean_numa1_pin = true;

    // kernels (8; +2 in Pass-3 section below = 10)
    bool prmoe_swz_f8 = true;
    bool prmoe_expert_dedup = false;
    bool prmoe_fp8_act = true;
    bool fused_hc_post_norm = true;
    bool fused_hc_pre_mix = false;
    bool gdn_diag_inv16 = true;
    bool kda_prefill_causal = true;
    bool ple_host_pdma_overlap = true;

    // mme (7)
    bool             ocp_fp8_div2 = true;
    bool             dense_fp8_143 = true;
    bool             lm_head_fp8_143 = true;
    bool             mme_rmw_bf16_add = true;
    bool             mme_dual_out_03ff = true;
    ShortlistSize    sram_lm_head_shortlist = ShortlistSize::Off;
    Sub4WeightUnpack sub4_weight_unpack = Sub4WeightUnpack::Off;

    // memory (4)
    bool sram_arena_persist = true;
    bool sram_hot_expert_pin = false;
    bool static_qman_5edma = false;
    bool dynamic_edma_wd_ctxt = false; // HwFaultGated: ALWAYS rejected when true

    // speculation (4)
    DrafterMode drafter_mode = DrafterMode::Off;
    bool        dflash2_early_tap_overlap = false;
    bool        adaptive_curve_k = true;
    bool        ple_conv_spec_rollback = true;

    // kv (4)
    KvMode kv_mode = KvMode::Int4;
    bool   enforce_4bit_kv_policy = true;
    bool   cascade_prefix_attn = false;
    bool   prefix_prefill_skip = false;

    // collectives (4)
    bool fast_ar_shm = true;
    bool pdma_tx_bf16_add = true;
    bool split_half_mme_ar = false;
    bool direct_scaleup_nic = false;

    // loader (4)
    bool skip_load_crc = false;
    bool parallel_load_crc = true;
    bool load_odirect = true;
    bool pdma_4mib_double_buf = true;

    // scheduler (4)
    bool            nanoflow_mixed_step = true;
    bool            thinking_always_on = false;
    bool            preserve_thinking = true;
    ReasoningEffort reasoning_effort = ReasoningEffort::High;

    // Pass-3 levers (11, indices 53..63)
    bool               mme_grouped_moe_prefill = true;
    bool               mme_grouped_moe_decode = true;
    bool               mme_longctx_attn = true;
    bool               splitkv_int4_inline = true;
    bool               qo_side_fwht = true;
    bool               batched_dsa_indexer_mme = true;
    bool               decode_compact_elfs = true;
    bool               inner_layer_fusion = true;
    ExpertParallelMode expert_parallel_moe = ExpertParallelMode::Off;
    bool               batched_drafter_oncard = true;
    bool               hugepages_dma = false;

    // Pass-5 levers (12, indices 64..75)
    bool            mme_prefill_flash_attn = false;
    bool            mme_prefill_flash_fp8 = false;
    bool            fwht_k_fp8_mme = false;
    bool            diag_k_scale_eq = false;
    Fp6WeightUnpack fp6_weight_unpack = Fp6WeightUnpack::Off;
    bool            edma5_sram_prefetch = false;
    bool            prmoe_grp8_decode = false;
    bool            adaptive_spec_depth = false;
    bool            native_mtp_draft = false;
    bool            prompt_lookup_spec = false;
    bool            slim_decode_swiglu_elf = true;
    bool            slim_decode_splitkv_short = true;

    // Wave-9 registry split levers (2, indices 76..77)
    bool            prmoe_f8mac = true;
    bool            qwen4_swz_f8 = false; // HwFaultGated (NO-GO): ALWAYS rejected when true

    // Per-lever resolution provenance & bound model ID.
    std::array<LeverSource, kSpeedLeverCount> sources{};
    std::string                               model_id;

    // Static catalog queries (1:1 order with LeverId and BanzSpeedLeversC::sources).
    [[nodiscard]] static const std::array<LeverDescriptor, kSpeedLeverCount>& catalog() noexcept;
    [[nodiscard]] static const LeverDescriptor& descriptor(LeverId id) noexcept;
    [[nodiscard]] static std::optional<LeverId> find_id(std::string_view name) noexcept;

    // Single-lever inspection & mutation (atomic: unchanged on error).
    [[nodiscard]] std::string_view get_string(LeverId id) const noexcept;
    [[nodiscard]] std::optional<std::string_view> get_string(std::string_view name) const noexcept;
    [[nodiscard]] bool is_overridden(LeverId id) const noexcept;
    [[nodiscard]] size_t overridden_count() const noexcept;

    [[nodiscard]] LeverResult set(std::string_view name,
                                  std::string_view value,
                                  LeverSource source = LeverSource::RuntimeApi,
                                  LeverApplyOptions opts = LeverApplyOptions::permissive());

    // Batch string override parser: "k=on,k2=off;kv_mode=fwht_int4". Atomic rollback on error.
    [[nodiscard]] LeverResult parse_overrides(std::string_view overrides_csv,
                                              LeverSource source = LeverSource::Cli,
                                              LeverApplyOptions opts = LeverApplyOptions::permissive());

    // Apply CLI flags (--lever k=v, --lever=k=v, --levers a=1,b=0, --levers=...).
    // Unrecognized arguments are optionally appended to `remaining_args`. Atomic on error.
    [[nodiscard]] LeverResult apply_cli_args(std::span<const std::string_view> args,
                                             std::vector<std::string>* remaining_args = nullptr,
                                             LeverApplyOptions opts = LeverApplyOptions::permissive());

    // Apply explicit (key, value) environment pairs (BANZ_LEVERS, BANZ_LEVER_*). Atomic on error.
    [[nodiscard]] LeverResult apply_env_pairs(
        std::span<const std::pair<std::string, std::string>> env_pairs,
        LeverApplyOptions opts = LeverApplyOptions::permissive());

    // Apply current process environment (BANZ_LEVERS, BANZ_LEVER_*). Atomic on error.
    [[nodiscard]] LeverResult apply_process_env(
        LeverApplyOptions opts = LeverApplyOptions::permissive());

    // Merge a flat JSON object of lever overrides: {"prmoe_swz_f8": true, "kv_mode": "fwht_int4"}.
    [[nodiscard]] LeverResult merge_levers_json(
        std::string_view json_utf8,
        LeverSource source = LeverSource::ModelSpec,
        LeverApplyOptions opts = LeverApplyOptions::permissive());

    // Merge a full schema_version=1 model spec JSON (reads optional "model_id", optional
    // "levers" object, and validates optional "kv_cache.dtype" against 4-bit KV policy).
    [[nodiscard]] LeverResult merge_model_spec_json(
        std::string_view json_utf8,
        LeverApplyOptions opts = LeverApplyOptions::permissive());

    // Validate full struct (including direct struct-field mutations).
    [[nodiscard]] LeverResult validate(
        LeverApplyOptions opts = LeverApplyOptions::permissive()) const;

    // Collect non-fatal advisory warnings for currently active settings.
    [[nodiscard]] std::vector<std::string> active_warnings() const;

    // Policy & model-aware resolvers.
    [[nodiscard]] ReasoningEffort resolved_reasoning_effort(
        std::string_view model_id_override = {}) const noexcept;
    [[nodiscard]] std::string_view resolved_reasoning_effort_str(
        std::string_view model_id_override = {}) const noexcept;
    [[nodiscard]] std::string_view effective_load_crc_mode() const noexcept;
    [[nodiscard]] double kv_bits_per_elem() const noexcept;

    // JSON serialization (matches Rust /v1/engine/levers schema 1:1).
    [[nodiscard]] std::string to_json(bool include_catalog_details = true) const;
    [[nodiscard]] std::string to_flat_json() const;

    // Plain C ABI conversion.
    [[nodiscard]] BanzSpeedLeversC to_c_abi() const noexcept;
    [[nodiscard]] static std::optional<SpeedLevers> from_c_abi(
        const BanzSpeedLeversC& raw,
        std::string* err_out = nullptr);
};

// Enum stringification & helpers.
[[nodiscard]] std::string_view to_string(LeverCategory cat) noexcept;
[[nodiscard]] std::string_view to_string(LeverType ty) noexcept;
[[nodiscard]] std::string_view to_string(LeverSafety safety) noexcept;
[[nodiscard]] std::string_view to_string(LeverSource src) noexcept;
[[nodiscard]] std::string_view to_string(ShortlistSize v) noexcept;
[[nodiscard]] std::string_view to_string(Sub4WeightUnpack v) noexcept;
[[nodiscard]] std::string_view to_string(DrafterMode v) noexcept;
[[nodiscard]] std::string_view to_string(KvMode v) noexcept;
[[nodiscard]] std::string_view to_string(ReasoningEffort v) noexcept;
[[nodiscard]] std::string_view to_string(ExpertParallelMode v) noexcept;
[[nodiscard]] std::string_view to_string(Fp6WeightUnpack v) noexcept;

[[nodiscard]] bool is_glm_model_id(std::string_view model_id) noexcept;
[[nodiscard]] std::optional<double> known_kv_dtype_bits_per_elem(std::string_view raw) noexcept;
[[nodiscard]] LeverResult check_kv_dtype_policy(std::string_view raw_dtype,
                                                bool enforce_4bit_policy);

// Standalone convenience parser mirroring the prompt helper signature.
[[nodiscard]] LeverResult parse_overrides(std::string_view overrides_csv,
                                          SpeedLevers& levers,
                                          LeverSource source = LeverSource::Cli,
                                          LeverApplyOptions opts = LeverApplyOptions::permissive());

} // namespace banz

#endif /* __cplusplus */
