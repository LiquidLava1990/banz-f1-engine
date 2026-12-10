#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Stable, zero-PyTorch, zero-Synapse C ABI bridging the Rust control plane
// (server/) to the clean-room C++20 Direct-SCAL execution core (engine/).

#define GE_ABI_VERSION 2u

typedef struct GeEngine GeEngine;

typedef enum GeStatus {
    GE_OK = 0,
    GE_ERR_INVALID_ARG = 1,
    GE_ERR_NO_DEVICE = 2,
    GE_ERR_OOM = 3,
    GE_ERR_SCAL = 4,
    GE_ERR_STATE = 5,
    GE_ERR_INTERNAL = 6,
} GeStatus;

typedef enum GeDrafterKind {
    GE_DRAFTER_NONE = 0,
    GE_DRAFTER_MTP = 1,
    GE_DRAFTER_DSPINE = 2,
    GE_DRAFTER_DFLASH2 = 3,
    GE_DRAFTER_DSPARK = 4,        // Confidence-scheduled Markov + dynamic tree verify (C8/C16 king)
    GE_DRAFTER_DFLY2 = 5,         // Shared target KV + sparse-indexer top-K drafter (130K-500K)
    GE_DRAFTER_PROMPT_LOOKUP = 6, // Zero-weight N-gram / suffix-tree prompt lookup
} GeDrafterKind;

typedef enum GeKvQuantMode {
    GE_KV_INT4_SYMMETRIC = 0,     // Proven symmetric group-32 INT4 (6.5x density)
    GE_KV_TURBOQUANT_FWHT = 1,    // ICLR 2026 TurboQuant: Hadamard FWHT + INT4 + 1-bit QJL residual
} GeKvQuantMode;

typedef struct GeEngineConfig {
    uint32_t world_size;          // 1, 2, 4, or 8 (TP4 / TP8)
    uint32_t rank;                // [0, world_size)
    uint32_t max_batch_seqs;      // e.g. 32 or 64
    uint32_t max_draft_k;         // max speculative draft tokens K (slots allocated = 1 + K)
    uint32_t kv_block_tokens;     // canonical 128 tokens per block
    uint32_t kv_hbm_blocks;       // resident HBM INT4 KV blocks
    uint32_t kv_host_blocks;      // host-RAM offload INT4 KV blocks (preempt-by-swap)
    uint32_t kv_dim_per_token;    // latent/head elements per token per rank
    uint32_t kv_group_size;       // INT4 quantization group size (e.g. 32 or 64)
    uint32_t kv_quant_mode;       // GeKvQuantMode (INT4 symmetric or TurboQuant Hadamard+QJL)
    uint32_t drafter_kind;        // GeDrafterKind
    uint8_t  enable_async_depth2; // 1 = double-buffered Host-ECB depth-2 async pipeline
    uint8_t  enable_direct_wave_spec_overlap; // 1 = HeadStart/PaPaSpec 2-lane DirectWave draft+verify overlap
    uint8_t  enable_cp_prefill;   // 1 = CP2/CP4/CP8 context-parallel prefill (zero Attn/SE AR)
    uint8_t  tp8_lane_or_kv;      // 1 = mandatory TP8 lane_or KV ownership
    uint8_t  dry_run_cpu_only;    // 1 = host-only validation mode (zero /dev/accel access)
} GeEngineConfig;

typedef struct GeStepBatch {
    uint64_t step_id;
    uint32_t flight_slot;         // 0 or 1 for Depth-2 async double buffering
    uint32_t num_decode_seqs;     // active decode lanes B
    uint32_t num_prefill_prompts; // 0, 1, or 2 (two-prompt mixed step filling)
    uint32_t total_prefill_tokens;
    uint32_t draft_k;             // batch-uniform K (or max K when per_seq_draft_k is non-null)
    const uint32_t* seq_ids;
    const uint32_t* active_state_slots;    // CoW state slot index per seq (size >= num_decode_seqs)
    const uint32_t* per_seq_draft_k;       // Optional DSpark confidence-scheduled K_i per sequence
    const uint64_t* tree_mask_bits;        // Optional DSpark tree verify bitmask per sequence
    uint64_t        shared_indexer_topk_va;// Optional DFly2 shared target sparse-indexer top-K device VA
} GeStepBatch;

typedef struct GeStepResult {
    uint64_t step_id;
    uint32_t total_rows_executed;
    uint32_t used_fast_ar_shm;    // 1 if PCIe-SHM Fast-AR used, 0 if HCCL
    uint32_t used_rmw_sram_moe;   // 1 if Rolling/RMW-SRAM MME MoE path, 0 if streaming TPC GEMV
    double   host_prep_us;
} GeStepResult;

typedef struct GeTokenIo {
    const int32_t*  input_ids;          /* [num_tokens] flattened prefill chunks + decode rows */
    const int32_t*  positions;          /* [num_tokens] */
    const uint32_t* query_start_loc;    /* [num_seqs + 1] */
    const uint32_t* kv_block_table;     /* [num_seqs * max_blocks_per_seq] */
    const uint32_t* context_lens;       /* [num_seqs] */
    const float*    temperature;        /* [num_seqs], 0.0 = greedy */
    const uint64_t* seeds;              /* [num_seqs] */
    int32_t*        out_token_ids;      /* [num_seqs * (1 + max_draft_k)] */
    uint32_t*       out_accepted;       /* [num_seqs] accepted token count (1..1+K) */
    uint32_t        num_tokens;
    uint32_t        num_seqs;
    uint32_t        max_blocks_per_seq;
    uint32_t        max_draft_k;
} GeTokenIo; /* 9*8 + 4*4 = 88 bytes on LP64/LLP64, zero internal padding! */

GeStatus ge_engine_create(const GeEngineConfig* cfg, GeEngine** out_engine);
void     ge_engine_destroy(GeEngine* engine);

// Returns adaptive draft width K(B) for current (world_size, drafter_kind, active_seqs).
uint32_t ge_select_draft_k(const GeEngine* engine, uint32_t active_decode_seqs);

// Enqueues a Depth-2 async step (Host-ECB patch + SCAL submit or dry-run validation).
GeStatus ge_engine_submit_step(GeEngine* engine, const GeStepBatch* batch, GeStepResult* out_res);

// Waits for flight_slot completion via <1us userspace spin_wait on host counter.
GeStatus ge_engine_wait_flight(GeEngine* engine, uint32_t flight_slot);

// Returns engine ABI & build feature string.
const char* ge_engine_version(void);

// C ABI v2 additive endpoints (layout handshake, thread-local diagnostics, model loading, token I/O).
uint32_t    ge_abi_version(void);
const char* ge_last_error(const GeEngine* engine);
GeStatus    ge_engine_load_model(GeEngine* engine,
                                 const char* bnzw_dir,
                                 const char* mme_cache_path,
                                 const char* spec_json_path);
GeStatus    ge_engine_submit_step_v2(GeEngine* engine,
                                     const GeStepBatch* batch,
                                     const GeTokenIo* io,
                                     GeStepResult* out_result);

#ifdef __cplusplus
}

static_assert(sizeof(GeEngineConfig) == 52, "GeEngineConfig must be exactly 52 bytes");
static_assert(sizeof(GeStepBatch) == 72, "GeStepBatch must be exactly 72 bytes");
static_assert(sizeof(GeStepResult) == 32, "GeStepResult must be exactly 32 bytes");
static_assert(sizeof(GeTokenIo) == 88, "GeTokenIo must be exactly 88 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(GeEngineConfig) == 52, "GeEngineConfig must be exactly 52 bytes");
_Static_assert(sizeof(GeStepBatch) == 72, "GeStepBatch must be exactly 72 bytes");
_Static_assert(sizeof(GeStepResult) == 32, "GeStepResult must be exactly 32 bytes");
_Static_assert(sizeof(GeTokenIo) == 88, "GeTokenIo must be exactly 88 bytes");
#endif
