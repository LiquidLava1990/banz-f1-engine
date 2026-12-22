// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Declarative Layer Graph Compiler & 3-Tier Zero-Reload Turbo Harness.
//
// Clean-room Apache-2.0 C++20 implementation in `namespace ge` enabling Banz F1 to
// compile, statically verify, profile, and run ANY model family declared in `models/*.json`
// (`glm53_flash`, `minimax_m3`, `deepseek_v4_engram`, `qwen_engram`, `diffusion_gemma`)
// across TP1/TP2/TP4/TP8 using the 24 compiled TPC-C ELFs, `MmeDescriptorCache`,
// `BnzwLoader`, `SramArena`, `PagedInt4KvPool`, `FastArShmReducer`, `AbortCoordinator`,
// and Gaudi 2 Silicon Turbo (#5-#8) primitives, with zero model-specific C++ forks.

#pragma once

#include "banz/bnzw_loader.hpp"
#include "banz/contracts.hpp"
#include "banz/fast_ar_shm.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz/silicon_turbo.hpp"
#include "banz/sram_arena.hpp"
#include "banz/tpc_elf.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace ge {

// ============================================================================
// Gaudi 2 Hardware Budgets & Canonical 52-Kernel TPC-C Registry
// ============================================================================

inline constexpr uint64_t kGaudi2TotalHbmBytes     = 96ULL * 1024ULL * 1024ULL * 1024ULL; // 96 GiB HBM2E
inline constexpr uint64_t kGaudi2UsableHbmBytes    = 94ULL * 1024ULL * 1024ULL * 1024ULL; // 94 GiB usable budget
inline constexpr uint64_t kSyntheticCpuSramBaseAddr = 0x1000FFFFFD000000ULL;              // Synthetic CPU-only dry-run SRAM base
inline constexpr uint32_t kShortlistVocabSize      = 32768u;                              // 32K SRAM LM-head shortlist
inline constexpr double   kHotReloadMaxSeconds     = 0.5;                                 // <0.5s zero-weight-reload target
inline constexpr double   kParityMinCosine         = 0.9999;                              // Tier 2 hidden-state parity gate
inline constexpr size_t   kCanonicalTpcKernelCount = 72u;

inline constexpr std::array<const char*, kCanonicalTpcKernelCount> kCanonicalTpcKernels = {{
    "apply_vocab_bitmask",
    "argmax_finish_i32",
    "attn_online_finalize_bf16",
    "banz_int4_kv_dequant_bf16",
    "banz_int4_kv_quant_bf16",
    "banz_int4_weight_unpack_sram",
    "banz_mxfp4_weight_unpack_sram",
    "banz_prmoe_f8mac_fast",          // zero-ldg v_f8_mac_acc32_b + exact f8m_fixed_zip (Qwen4 & GLM-5.3)
    "banz_splitkv_int4_attn_bf16",    // inline INT4 24-TPC Split-KV GQA/MLA + sparse DSA + Q/O FWHT (small_vlm=0)
    "banz_swiglu_f8quant_bf16",       // fused SwiGLU/RMSNorm -> dynamic FP8_143 (small_vlm=0, R<=128 decode)
    "batched_sampler_penalty_bf16",
    "cascade_prefix_attn_bf16",       // small_vlm=0 (32 KiB VLM); BF16 normalize_o!=0 live, kv_is_int4 gated OFF
    "causal_conv1d_bf16",
    "dflash2_conv_bf16",              // DFlash2/DSpine2 grouped conv (blk 8/16), RoPE-128, 2D ring KV scatter
    "dflash2_selector_bf16",          // DFlash2 block builder + 7-SRF rank-256 top-16 greedy walk
    "diffusion_unmask_step",
    "dsa_kpool_softmax_bf16",         // GLM-5.3 learned softmax kpool=4 + pool-to-token expand & tail
    "dsa_kpool_topk_bf16",
    "dspine2_ops_bf16",               // GLM-5.3 DSpine2 bridge + TG/TSV tail + NaN-safe 15-tok greedy walk
    "embedding_lookup_bf16",
    "engram_gate_fuse_bf16",
    "fp4_to_fp8_unpack_sram",         // compiled, gated OFF pending K=256-chunked MME consumer (P1-9)
    "fp8_dequant_bf16",
    "fp8_fake_quant_b32_bf16",        // model.py act_quant: E4M3 fake quant, block 32, ue8m0 scales (DeepSeek V4.1)
    "gdn_diag_inv16_bf16",
    "gdn_recurrent",
    "glm53_mhc_kda_fused_bf16",       // 5-mode KDA VLM chunk-16, route sort, MLA tr, KV scatter, o_norm (44 KiB VLM)
    "indexer_score_bf16",
    "kda_prefill_causal_bf16",
    "kda_recurrent",
    "layer_norm_bf16",                // GLM-5.3 DSA indexer k_norm (D=128 fast + 2-pass centered general)
    "mhc_collapse_bf16",
    "mhc_ms_bf16",                    // GLM-5.3 mHC pure-VPU mean-square (0 SFU LUTs)
    "mhc_ms_post_bf16",               // fixed einsum("tij,tih->tjh") transpose (0 spills)
    "mhc_sinkhorn_f32",
    "mla_dsa_attn_decode_bf16",
    "mla_dsa_attn_decode_sink_bf16",  // + FP32 attention sink per head as tensor 8 (DeepSeek V4.1)
    "moe_router_topk_bf16",
    "mtp_verify_advance_bf16",
    "per_route_moe_fp8_bf16",         // small_vlm=0 (16 KiB VLM); N-fastest transposed weights
    "qwen4_hc_ops_bf16",
    "qwen4_hc_post_norm_fused_bf16",  // fused HC post inject + grouped RMSNorm (bit-exact, -80 launches)
    "qwen4_hc_pre_fused_bf16",        // modes 0-2 exact; mode 4 pre-mix kept default OFF
    "qwen4_ple_conv1d_d3_bf16",       // 4-SRF mandatory (apply_silu, has_init, seq_len, commit_mode)
    "qwen4_ple_gate_bf16",
    "qwen4_prmoe_g2f8_fast",          // SWZ256 BF16-act MoE GEMV fallback
    "residual_add_rms_norm_bf16",
    "rms_norm_bf16",
    "rope_neox_head_bf16",            // 1D/2D multi-seq paged KV scatter + pow2 find_first
    "rope_tail_bf16",
    "sigmoid_mul_bf16",
    "swiglu_bf16",
    "turboquant_fwht_bf16",
    "vocab_seen_bitset_update",
    // DeepSeek V4.1 1214 (B11 and step 4), exact to model.py; last, so earlier kernels keep their image places.
    "banz_dsv4_argmax_part_f32",
    "banz_dsv4_engram_gate_bf16",
    "banz_dsv4_hc_mixes_f32",
    "banz_dsv4_hc_norm_q32_bf16",
    "banz_dsv4_moe_combine_f32",
    "banz_dsv4_moe_slots_f32",
    "banz_dsv4_router_f32",
    "banz_dsv4_swiglu_q32_bf16",
    // DeepSeek V4.1 1214 P1: on-chip FP8 expand, sparse top-k dispatch, decode FP4 routed GEMV, exact FP4 expand; appended last.
    "banz_dsv4_fp8b32_expand_bf16",
    "banz_dsv4_moe_dispatch_i32",
    "banz_dsv4_fp4_rgemv_bf16",
    "banz_dsv4_fp4b32_expand_bf16",
    // DeepSeek V4.1 1214 C3e: FP4 E2M1 block fake quant (indexer E8M0/32, compressed KV E4M3/16); appended last.
    "banz_dsv4_fp4_fake_quant_bf16",
    // DeepSeek V4.1 1214 C3e4: the compressor pool (FP32 softmax over a group, B12's tail rows); appended last.
    "banz_dsv41_csa_pool_f32",
    // DeepSeek V4.1 1214 C3e6a: the KV write (window ring rows, compressed rows; B12's view rules); appended last.
    "banz_dsv41_kv_write_bf16",
    // DeepSeek V4.1 1214 P9: the indexer (per rank scores, CUDA order threshold and bitmaps, list emit); appended last.
    "banz_dsv41_idx_score_bf16",
    "banz_dsv41_idx_select_bf16",
    "banz_dsv41_idx_emit_i32",
}};

// The attention decode kernel and its sink variant (one more input: FP32 sink logits per local head).
inline constexpr const char* kAttnDecodeKernel     = "mla_dsa_attn_decode_bf16";
inline constexpr const char* kAttnDecodeSinkKernel        = "mla_dsa_attn_decode_sink_bf16";
// Preserved BF16 sink attention ELF slot for DSpark MTP BF16 rings when backbone uses FP4 KV pages.
inline constexpr const char* kAttnDecodeSinkBf16MtpKernel = "mla_dsa_attn_decode_sink_bf16_mtp";
// FP8 E4M3 fake quant of BF16 activations with one ue8m0 scale per 32 values (model.py act_quant).
inline constexpr const char* kFp8FakeQuantB32Kernel = "fp8_fake_quant_b32_bf16";
inline constexpr uint32_t    kFp8FakeQuantBlock     = 32u;
// FP4 E2M1 fake quant of BF16 activations (model.py fp4_act_quant): the compressed KV latent in blocks of 16 with E4M3
// scales (model.py:761), the indexer's q and keys in blocks of 32 with E8M0 scales (model.py:546, :553).
inline constexpr const char* kDsv4Fp4FakeQuantKernel = "banz_dsv4_fp4_fake_quant_bf16";
inline constexpr uint32_t    kDsv4CompressedKvBlock  = 16u;
// The compressor pool of a kv source layer (model.py Compressor.forward :458-485, compress ratio above 1).
inline constexpr const char* kDsv41CsaPoolKernel = "banz_dsv41_csa_pool_f32";
// The KV write of a DeepSeek V4.1 layer (model.py Attention._window_kv :709-719, Attention._compress_kv :762): each
// row's BF16 values copied bit for bit into its window ring row or, when its group completes, its compressed row.
inline constexpr const char* kDsv41KvWriteKernel = "banz_dsv41_kv_write_bf16";
// Tokens per compressed KV block (B12 INTERFACE.md section 3): a block holds 128 / ratio compressed rows.
inline constexpr uint32_t    kDsv41KvBlockTokens = 128u;
// The indexer (P9 INTERFACE.md section 1): K1 per rank scores, K2 threshold and bitmaps, K3 the list or the
// candidate blocks, each launch reading only what an earlier launch wrote.
inline constexpr const char* kDsv41IdxScoreKernel  = "banz_dsv41_idx_score_bf16";
inline constexpr const char* kDsv41IdxSelectKernel = "banz_dsv41_idx_select_bf16";
inline constexpr const char* kDsv41IdxEmitKernel   = "banz_dsv41_idx_emit_i32";
// RoPE on the last rope_dim values of each head row (forward, or inverse for the attention output).
inline constexpr const char* kRopeTailKernel = "rope_tail_bf16";

// Pending TPC-C kernels: a compile may reference them (CompileVerificationReport::pending_optional_kernels, no
// error); a live step refuses each until its ELF is loaded (StepExecutor::validate_live_readiness). A kernel moves to
// kCanonicalTpcKernels once its source and argument layout land (test_kernel_binder_ops enforces it). None pending.
inline constexpr size_t kOptionalTpcKernelCount = 0u;
inline constexpr std::array<const char*, kOptionalTpcKernelCount> kOptionalTpcKernels = {};

// Returns true iff `name` is the attention decode kernel or its sink variant.
bool is_attention_decode_kernel(const std::string& name) noexcept;

// Returns true iff `name` is one of the shipped Gaudi 2 TPC-C kernels on disk (kCanonicalTpcKernels).
bool is_canonical_tpc_kernel(const std::string& name) noexcept;
// Returns true iff `name` is one of the pending TPC-C kernels (kOptionalTpcKernels).
bool is_optional_tpc_kernel(const std::string& name) noexcept;
// Returns true iff `name` is canonical or optional.
bool is_known_tpc_kernel(const std::string& name) noexcept;

struct TpcKernelSlot {
    std::string    name;
    bool           loaded         = false;
    uint32_t       raw_text_bytes = 0u;
    uint32_t       padded_bytes   = 0u;
    uint64_t       hbm_va         = 0ull;
    uint64_t       fnv1a_hash     = 0ull;
    uint64_t       code_hash      = 0ull; // Exact FNV-1a-64 hash of `.text` bytes uploaded to HBM
    uint64_t       reload_epoch   = 0ull;
    TpcKernelImage image{};
};

// Registry tracking all 24 compiled TPC-C kernels and supporting <0.5s hot-reload
// of `.o` ELF `.text` blobs without touching the resident HBM weight arena.
class TpcKernelRegistry {
public:
    TpcKernelRegistry();

    bool   contains(const std::string& name) const noexcept;
    const TpcKernelSlot* find(const std::string& name) const noexcept;
    size_t size() const noexcept { return slots_.size(); }
    size_t loaded_count() const noexcept;
    uint64_t reload_epoch() const noexcept { return reload_epoch_; }

    // Computes exact FNV-1a-64 `code_hash` over `img.text_bytes`.
    static uint64_t compute_code_hash(const TpcKernelImage& img) noexcept;

    // Loads or reloads `.o` ELF `.text` + `.tpc_metadata` binaries from `elf_dir` (`<name>.o`).
    // If `only_kernels` is non-empty, reloads only the listed kernels.
    // When `card != nullptr` and at least one ELF is loaded/reloaded, calls
    // `card->invalidate_tpc_icache()` to bump `kernel_epoch` & force I-cache invalidation.
    bool reload_from_dir(const std::string& elf_dir,
                         const std::vector<std::string>& only_kernels,
                         uint64_t kernel_hbm_base_va,
                         size_t* out_reloaded_count = nullptr,
                         std::string* err_msg = nullptr,
                         DirectScalCard* card = nullptr);

    // Programmatic hot-reload of a single kernel image (e.g., unit tests or in-memory compiler).
    // When `card != nullptr`, calls `card->invalidate_tpc_icache()`.
    bool register_image(const TpcKernelImage& img,
                        uint64_t hbm_va,
                        std::string* err_msg = nullptr,
                        DirectScalCard* card = nullptr);

private:
    std::map<std::string, TpcKernelSlot> slots_;
    uint64_t reload_epoch_ = 0ull;
};

// ============================================================================
// 3-Tier Turbo Modes & Tuning Controls
// ============================================================================

enum class TurboMode : uint8_t {
    // 2 representative layers (e.g. L0 + first MoE/Sparse/Engram layer), deterministic
    // PRNG weights on-card (~1.5-2.3 GiB HBM, zero disk I/O), exact extrapolation
    // `total_layers / 2.0`, drives `--auto-tune` sweeps.
    Tier1Synthetic2Layer = 1u,

    // Real layers 0..1 via `BnzwLoader::load_subset_to_hbm` selective slice (~2 GiB)
    // to verify hidden-state cosine parity (`cos >= 0.9999`) in ~5s.
    Tier2Real2LayerParity = 2u,

    // Full model loaded once into ONE contiguous HBM arena via `BnzwLoader`,
    // with <0.5s hot-reload of TPC ELFs and MME descriptor cache (zero weight reload).
    Tier3FullResident = 3u,
};

const char* turbo_mode_name(TurboMode mode) noexcept;

struct TurboTuneParams {
    uint32_t fast_ar_max_rows            = kFastArMaxRows;         // FastArShm R crossover (<= 128)
    uint64_t fast_ar_max_bytes_per_rank  = kFastArMaxBytesPerRank; // FastArShm byte cap (<= 512 KiB/rank)
    uint32_t moe_sram_mme_min_rows       = kMoeSramMmeRowThreshold;// Width-gated MoE threshold (default 12)
    bool     l0cd_streaming_weights      = true;                   // L0 cache bypass on streaming weights/KV
    bool     b2b_exec_with_no_fence      = false; // Gaudi 2 execution requires fenced allocation.
    bool     enable_mme_rmw_residual     = true;                   // MME RMW 0x03F0340Du BF16 ADD fusion
    bool     enable_edma_sram_ping_pong  = kEdmaPingPongSiliconValidated; // Off until 2-engine EDMA silicon gate passes (Opus A R2)
    bool     enable_split_half_ar        = true;                   // Split-Half MME + FastArShm overlap
    bool     enable_engram_lead_prefetch = true;                   // pdma_tx0 prefetch during L-1
    bool     split_kv_enabled            = false;                  // P0-6: true => emit_unnormalized=1 + attn_online_finalize_bf16
    bool     synthetic_tie_embed_lm_head = true;                   // Tier 1 compact synthetic vocab arena
};

// The DeepSeek V4.1 DSpark graphs a compile builds (BANZ_DSV41_NEXTN above 0, opt in). Backbone: the model's own
// layers, exactly as before. The DSpark stages run as layers num_hidden_layers + s (s = 0..2, the reference's
// Block(n_layers + stage)) of a spec with them appended (window attention, the stages' 128 routed experts top 3):
//   MtpCommit: the hidden tap rows of committed positions ({rows, 3 x hidden} BF16, step.tap) through the FP8 grid,
//              main_proj and main_norm (stage 0's), then each stage's window KV (kv_a, kv_norm, RoPE, FP8 grid) written
//              into its own window ring. No embedding, no head.
//   MtpDraft:  one draft block of rows (anchor, then noise ids) embedded into the hc copies, the three stages as window
//              blocks whose mode 3 list holds the window ring rows and every draft row (sparse_topk = window + block),
//              then the last stage's norm (mtp_final_norm) and the shared head.
enum class DsparkGraph : uint8_t { Backbone = 0u, MtpCommit, MtpDraft };

struct CompileOptions {
    TurboMode       mode                = TurboMode::Tier3FullResident;
    uint32_t        world_size          = 0u;   // 0 => spec.sharding.default_tp
    uint32_t        rank                = 0u;
    uint32_t        batch_rows          = 32u;  // Verify/decode rows R (0 => 32 or B_diff)
    uint32_t        max_draft_k         = 7u;   // CoW recurrent slots = (1 + K)
    uint32_t        context_len         = 4096u;// Active context tokens for KV/roofline sizing
    uint32_t        max_concurrent_seqs = 8u;   // Concurrent sequences for KV pool sizing
    uint64_t        sram_base_addr      = 0ULL; // Fail-closed unless set from card query (or for_cpu_dry_run())
    uint64_t        sram_size_bytes     = kSramTotalBytes; // Live `card.sram_size_bytes()` (50,329,600 B default for dry-run)
    uint64_t        hbm_budget_bytes    = kGaudi2UsableHbmBytes;
    bool            strict_spec         = false; // true: a spec key the parser never reads fails the compile
    TurboTuneParams tune{};
    // Explicit layers to compile (a parity probe's layer, a runner's own span): ascending, unique, below the model's
    // layer count. Empty: `mode` picks (select_active_layers).
    std::vector<uint32_t> layer_ids{};
    // DeepSeek V4.1 (P9W): the indexer runs on the card (index keys, scores, top-k into the mode 3 lists). Off: no
    // indexer ops; the host writes every list and a list past the top-k is refused (the V1 path).
    bool dsv41_indexer_on_card = false;
    // DeepSeek V4.1 DSpark: which graph to build (DsparkGraph). layer_ids then name stage layers only (empty: all
    // three); Backbone leaves every compile exactly as before.
    DsparkGraph dspark_graph = DsparkGraph::Backbone;

    // Explicit helper for synthetic CPU-only tests (never for live card submission!).
    static CompileOptions for_cpu_dry_run(uint32_t tp = 0u, uint32_t r = 0u) noexcept {
        CompileOptions o{};
        o.world_size      = tp;
        o.rank            = r;
        o.sram_base_addr  = kSyntheticCpuSramBaseAddr;
        o.sram_size_bytes = kSramTotalBytes;
        return o;
    }
};

// ============================================================================
// Declarative Model Spec (`models/*.json`, schema_version == 1)
// ============================================================================

struct NormSpec {
    std::string type         = "RMSNorm"; // RMSNorm | GemmaRMSNorm | LayerNorm
    double      eps          = 1e-6;
    std::string placement    = "pre";     // pre | pre_and_post
    bool        qk_norm      = false;
    std::string qk_norm_type = "none";    // none | per_head | per_dim
};

// YaRN rope extension (model.py precompute_freqs_cis): on when original_seq_len > 0.
struct YarnSpec {
    double   factor           = 1.0;
    uint32_t original_seq_len = 0u;
    double   beta_fast        = 32.0;
    double   beta_slow        = 1.0;
};

// Rope of one class of attention layers. theta 0 keeps rope.theta; valid is false when the key or its yarn was not
// an object (the compile refuses it by its key).
struct RopeLayerSpec {
    bool     valid = true;
    double   theta = 0.0;
    YarnSpec yarn{};
};

struct RopeSpec {
    bool          enabled               = true;
    double        theta                 = 10000.0;
    uint32_t      rotary_dim            = 0u;
    double        partial_rotary_factor = 1.0;
    bool          interleaved           = false;
    RopeLayerSpec sparse_layers{};  // sparse attention layers (model.py compressed layers); the others use theta
    bool          output_inverse        = false;  // rotate the output's rope dims back before its projection
};

// The rope table that one attention layer's rope_tail launches read.
struct RopeTableKey {
    double   theta      = 10000.0;
    uint32_t rotary_dim = 0u;
    YarnSpec yarn{};
};

struct SparseIndexerSpec {
    bool        enabled                  = false;
    std::string kind                     = "dsa_lightning"; // dsa_lightning | block_max_pool
    uint32_t    num_heads                = 32u;
    uint32_t    num_kv_heads             = 0u;
    uint32_t    head_dim                 = 128u;
    uint32_t    topk_tokens              = 0u;
    uint32_t    topk_blocks              = 0u;
    uint32_t    block_size               = 128u;
    uint32_t    kpool                    = 4u;
    bool        kpool_compress           = false;
    bool        kpool_always_select_tail = false;
    uint32_t    local_blocks             = 0u;
    uint32_t    init_blocks              = 0u;
    std::string score_type               = "relu_dot";
    // DeepSeek V4.1 (config.json candidate_*): layers past the candidate source score only the 8-row blocks it keeps.
    int32_t     candidate_source_layer   = -1;
    uint32_t    candidate_topk_blocks    = 0u;
    uint32_t    candidate_block_size     = 0u;
};

struct BlockDiffusionMaskSpec {
    bool     intra_block_bidirectional = true;
    bool     inter_block_causal        = true;
    uint32_t block_size                = 32u;
};

// Fake quant of an activation before a GEMM (quantize, then dequantize in place): one scale per `block_size`
// elements along the last dim. An empty dtype means off.
struct ActQuantSpec {
    std::string dtype;            // "fp8_e4m3"
    uint32_t    block_size = 0u;  // elements per scale
    std::string scale_fmt;        // "ue8m0" (power-of-two scales) or "fp32"
};

struct AttentionSpec {
    std::string            kind                  = "Causal";
    uint32_t               num_attention_heads   = 32u;
    uint32_t               num_key_value_heads   = 8u;
    uint32_t               head_dim              = 128u;
    uint32_t               q_lora_rank           = 0u;
    uint32_t               kv_lora_rank          = 0u;
    uint32_t               qk_nope_head_dim      = 0u;
    uint32_t               qk_rope_head_dim      = 0u;
    uint32_t               v_head_dim            = 0u;
    bool                   mla_use_nope          = false;
    bool                   attention_bias        = false;
    bool                   attention_output_gate = false;
    std::string            output_gate_type;     // e.g. "sigmoid"
    uint32_t               sliding_window_size   = 0u;
    uint32_t               o_groups              = 1u;  // grouped low-rank output: wo_a per head group, then wo_b
    uint32_t               o_lora_rank           = 0u;  // 0: one o_proj from heads x v_head_dim to hidden
    ActQuantSpec           o_act_quant{};               // fake quant of o before the grouped wo_a
    bool                   attn_sink             = false; // learned per-head logit in the softmax denominator
    // K = V = the normed wkv row: kv_lora_rank values with the rope dims inside its tail, no kv_b.
    bool                   latent_kv             = false;
    ActQuantSpec           kv_act_quant{};              // fake quant of the latent KV row after its RoPE
    RopeSpec               rope{};
    SparseIndexerSpec      sparse_indexer{};
    BlockDiffusionMaskSpec block_diffusion_mask{};
};

struct RecurrentSpec {
    bool        enabled                 = false;
    std::string kind                    = "KDA"; // KDA | GDN | Mamba
    uint32_t    num_heads               = 0u;    // Value heads (GDN) or total heads (KDA)
    uint32_t    num_key_heads           = 0u;    // Optional asymmetric key/query heads (GDN); 0 => num_heads
    uint32_t    head_dim                = 0u;    // Key/query head dim
    uint32_t    value_head_dim          = 0u;    // Optional value head dim (GDN); 0 => head_dim
    uint32_t    short_conv_kernel_size  = 4u;
    double      gate_lower_bound        = -5.0;
    std::string state_dtype             = "FP32";
    std::string cow_state_slots_formula = "1 + max_draft_k";
};

struct MoeSpec {
    bool        enabled                       = false;
    uint32_t    n_routed_experts              = 0u;
    uint32_t    n_shared_experts              = 0u;
    uint32_t    num_experts_per_tok           = 0u;
    uint32_t    moe_intermediate_size         = 0u;
    uint32_t    shared_intermediate_size      = 0u;
    std::string scoring_func                  = "sigmoid";
    bool        norm_topk_prob                = true;
    bool        use_routing_bias              = false;
    double      routed_scaling_factor         = 1.0;
    std::string topk_method;
    uint32_t    n_group                       = 1u;
    uint32_t    topk_group                    = 1u;
    std::string router_dtype                  = "FP32";
    std::string expert_weight_dtype           = "BF16"; // BF16 | F8_E4M3 | F8_E4M3FNUZ | FP4_E2M1
    uint32_t    low_row_streaming_max         = 8u;
    uint32_t    sram_mme_min_rows             = 12u;
    bool        forbid_extra_weight_copies_r2 = true;
};

struct FfnSpec {
    uint32_t    dense_intermediate_size = 0u;
    std::string activation              = "swiglu";
    double      swiglu_alpha            = 1.0;
    double      swiglu_limit            = 0.0;
    MoeSpec     moe{};
};

struct ResidualSpec {
    std::string kind              = "Std"; // Std | mHC
    uint32_t    hc_mult           = 1u;
    uint32_t    hc_lowrank        = 0u;    // >0 for low-rank HyperConnections (e.g. Qwen4 hc_lowrank=256)
    uint32_t    hc_sinkhorn_iters = 0u;
    double      hc_eps            = 1e-6;
};

struct EngramSpec {
    bool                     enabled                 = false;
    std::vector<uint32_t>    layers;
    uint32_t                 max_ngram               = 4u;
    uint32_t                 num_heads               = 8u;
    uint32_t                 head_dim                = 128u;
    uint32_t                 hash_cols               = 24u;
    uint64_t                 total_ngram_rows        = 0ull;
    std::string              storage_dtype           = "BF16";
    uint32_t                 packed_row_bytes        = 256u;
    std::string              host_table_file         = "engram_host_table.bin";
    std::vector<std::string> host_tensor_patterns;
    uint32_t                 prefetch_overlap_layers = 1u;
    std::string              pdma_stream             = "direct_scal_pdma_h2d";
    std::string              fuse_kernel             = "engram_gate_fuse_bf16";
};

struct LayerScheduleSpec {
    std::vector<uint32_t> attention_layers;
    std::vector<uint32_t> sliding_attention_layers;
    std::vector<uint32_t> sparse_attention_layers;
    // Sparse layers that own a compressor and its compressed KV cache (DeepSeek V4.1 kv_source_layer_ids); the other
    // sparse layers read the latest source's cache (model.py Attention._compress_kv).
    std::vector<uint32_t> kv_source_layers;
    // Tokens a compressed latent pools, one per layer (DeepSeek V4.1 compress_ratios; 0 on window only layers). A kv
    // source layer's compressor pools groups of its ratio (1: a plain projection, no pool).
    std::vector<uint32_t> compress_ratios;
    // Sparse layers that run the indexer (DeepSeek V4.1 index_source_layers, model.py Attention.is_index_source): each
    // makes the top-k list its own attention and the next layers up to the next source read.
    std::vector<uint32_t> index_source_layers;
    std::vector<uint32_t> recurrent_layers;
    std::vector<uint32_t> ffn_dense_layers;
    std::vector<uint32_t> ffn_moe_layers;
    std::vector<uint32_t> engram_layers;
};

struct ShardingSpec {
    std::vector<uint32_t>    supported_tp;
    uint32_t                 default_tp                     = 1u;
    std::string              ep_mode                        = "none";
    uint64_t                 fast_ar_shm_max_bytes_per_rank = kFastArMaxBytesPerRank;
    std::vector<std::string> column_parallel;
    std::vector<std::string> row_parallel;
    std::vector<std::string> replicated;
    std::vector<std::string> host_ram_only;
};

struct ContextRegimeTier {
    uint32_t              max_tokens        = 4096u;
    uint32_t              prefill_tile_rows = 0u;
    std::string           prefill_mode;
    std::string           kv_dtype;
    std::vector<uint32_t> cp_degrees;
};

struct ContextRegimesSpec {
    ContextRegimeTier short_ctx{};
    ContextRegimeTier medium_ctx{};
    ContextRegimeTier long_ctx{};
};

struct KvCacheSpec {
    std::string dtype                    = "int4_symmetric_group32";
    uint32_t    block_tokens             = kCanonicalKvBlockTokens;
    bool        tp8_lane_or_ownership    = true;
    bool        host_ram_preempt_by_swap = true;
    bool        block_causal_commit      = false;
};

struct PrefixCacheSpec {
    bool joint_kv_and_recurrent        = false;
    bool prompt_end_only               = true;
    bool end_of_gen_tail_fuse          = true;
    bool one_row_per_session_supersede = true;
};

struct SpeculationSpec {
    uint32_t                      native_mtp_layers = 0u;
    std::vector<std::string>      supported_drafters;
    uint32_t                      draft_vocab_size  = 0u;
    std::map<std::string, uint32_t> adaptive_k_targets;
};

struct BlockDiffusionDecodeSpec {
    bool        enabled                     = false;
    uint32_t    block_size                  = 32u;
    int32_t     mask_token_id               = 0;
    uint32_t    max_denoise_steps_per_block = 16u;
    float       confidence_threshold        = 0.90f;
    float       remask_threshold            = 0.0f;
    uint32_t    min_unmask_per_step         = 1u;
    std::string schedule                    = "confidence_threshold";
    std::string unmask_kernel               = "diffusion_unmask_step";
    bool        commit_kv_on_block_converge = true;
};

struct DecodeLoopSpec {
    std::string              kind        = "Autoregressive"; // Autoregressive | Speculative | BlockDiffusion
    uint32_t                 async_depth = kAsyncFlightDepth;
    SpeculationSpec          speculation{};
    BlockDiffusionDecodeSpec block_diffusion{};
};

struct ModelGraphSpec {
    uint32_t    schema_version          = 1u;
    std::string model_id;
    std::string family;
    std::string hf_model_type;
    std::string hf_quantization;
    bool        multimodal_vision       = false;

    uint32_t             hidden_size             = 0u;
    uint32_t             num_hidden_layers       = 0u;
    uint32_t             vocab_size              = 0u;
    uint32_t             max_position_embeddings = 0u;
    bool                 tie_word_embeddings     = false;
    std::vector<int32_t> eos_token_ids;
    int32_t              pad_token_id            = 0;

    // Explicit primitive declarations from `primitives` block
    std::string              prim_norm;
    std::vector<std::string> prim_token_mixer;
    std::vector<std::string> prim_ffn;
    std::string              prim_engram      = "None";
    std::string              prim_residual    = "Residual(Std)";
    std::string              prim_decode_loop = "DecodeLoop(Autoregressive)";

    NormSpec           norm{};
    AttentionSpec      attention{};
    RecurrentSpec      recurrent{};
    FfnSpec            ffn{};
    ResidualSpec       residual{};
    EngramSpec         engram{};
    LayerScheduleSpec  layer_schedule{};
    ShardingSpec       sharding{};
    ContextRegimesSpec context_regimes{};
    KvCacheSpec        kv_cache{};
    PrefixCacheSpec    prefix_cache{};
    DecodeLoopSpec     decode_loop{};

    // Dotted paths of spec keys the parser never read (an unread block is named once, not its children).
    std::vector<std::string> unhandled_keys;

    bool is_attention_layer(uint32_t layer_id) const noexcept;
    bool is_sliding_layer(uint32_t layer_id) const noexcept;
    bool is_sparse_layer(uint32_t layer_id) const noexcept;
    bool is_kv_source_layer(uint32_t layer_id) const noexcept;
    uint32_t compress_ratio(uint32_t layer_id) const noexcept; // layer_schedule.compress_ratios, 0 when absent
    // DeepSeek V4.1 indexer roles (model.py Indexer, P9 INTERFACE.md section 2), from index_source_layers,
    // kv_source_layers, compress_ratios and the candidate source; -1 for none.
    bool    is_index_source_layer(uint32_t layer_id) const noexcept;
    int32_t kv_source_of(uint32_t layer_id) const noexcept;   // the compressed rows (and index keys) a layer reads
    int32_t list_source_of(uint32_t layer_id) const noexcept; // the index source whose top-k list a layer attends
    bool    uses_candidates(uint32_t layer_id) const noexcept; // an index source past the candidate source
    bool is_recurrent_layer(uint32_t layer_id) const noexcept;
    bool is_moe_layer(uint32_t layer_id) const noexcept;
    bool is_engram_layer(uint32_t layer_id) const noexcept;
    bool supports_tp(uint32_t tp) const noexcept;

    static bool parse_json(const std::string& json_text,
                           ModelGraphSpec& out_spec,
                           std::string* err_msg = nullptr);
    static bool load_file(const std::string& json_path,
                          ModelGraphSpec& out_spec,
                          std::string* err_msg = nullptr);
};

// ============================================================================
// Typed Hardware Ops (`LayerOpNode`) & Compiled Per-Layer Plan (`LayerPlan`)
// ============================================================================

enum class LayerOpKind : uint8_t {
    OpEmbed = 0u,
    OpNorm,
    OpMmeGemm,
    OpRecurrent,
    OpAttention,
    OpMoeDispatch,
    OpEngramPrefetchAndFuse,
    OpMhcResidual,
    OpCollective,
    OpEdmaPrefetch,
    OpSampleOrUnmask,
    OpRope,      // RoPE of one attention tensor's head rows (OpRopePayload)
    OpActQuant,  // FP8 block fake quant of one activation (OpActQuantPayload)
    OpCompressor, // the compressor pool of a kv source layer (OpCompressorPayload)
    OpKvWrite,    // a KV cache write of the layer's rows (OpKvWritePayload)
    OpIndexer,    // one DeepSeek V4.1 indexer launch: scores, select or emit (OpIndexerPayload)
};

const char* layer_op_kind_name(LayerOpKind kind) noexcept;

enum class AttentionMaskMode : uint8_t {
    Causal         = 0u,
    Sliding        = 1u,
    BlockDiffusion = 2u,
    TreeBitmask    = 3u,
    DSASparse      = 4u,
};

enum class MoeExecutionPath : uint8_t {
    TpcStreamingGemv  = 0u, // rows < moe_sram_mme_min_rows (e.g. 1..8)
    RollingRmwSramMme = 1u, // rows >= moe_sram_mme_min_rows (>= 12)
};

enum class EngramPhase : uint8_t {
    PrefetchPdmaTx0 = 0u, // Async H2D via pdma_tx0 scheduled during L - lead
    GateFuse        = 1u, // Zero-stall engram_gate_fuse_bf16 at layer L
};

enum class CollectiveTransport : uint8_t {
    FastArShmSplitHalf = 0u, // Split-Half MME + AVX-512 FastArShm overlap
    FastArShmSerial    = 1u, // Direct AVX-512 FastArShm (<= 512 KiB/rank)
    HcclNic            = 2u, // Gaudi 2 RoCE NIC HCCL (> 512 KiB/rank or R > max)
};

struct OpEmbedPayload {
    std::string kernel_name = "embedding_lookup_bf16";
    uint32_t    vocab_size  = 0u;
    uint32_t    hidden_size = 0u;
    bool        gemma_scale = false;
};

struct OpNormPayload {
    std::string kernel_name        = "rms_norm_bf16";
    uint32_t    rows               = 0u;
    uint32_t    hidden_size        = 0u;
    float       eps                = 1e-6f;
    bool        fused_residual_add = false;
    bool        gemma_plus_one     = false;
    bool        is_qk_norm         = false;
    bool        is_post_norm       = false;
};

struct OpMmeGemmPayload {
    std::string role;
    MmeShapeKey shape{};
    std::string aux_dequant_kernel; // optional: "fp8_dequant_bf16" or "banz_int4_weight_unpack_sram"
    std::string post_act_kernel;    // optional: "swiglu_bf16" for dense FFN gate+up activation
    bool        use_rmw_residual   = false;
    uint32_t    rmw_user_data      = 0u; // kGaudi2MmeUserDataRmwBf16Add (0x03F0340Du) when enabled
    bool        use_sram_shortlist = false;
    uint32_t    shortlist_vocab    = 0u; // 32768 when LM head uses 32K SRAM shortlist
    bool        l0cd_weights       = true;
};

struct OpRecurrentPayload {
    std::string conv_kernel         = "causal_conv1d_bf16";
    std::string recur_kernel        = "kda_recurrent";
    std::string prefill_kernel;     // e.g. "kda_prefill_causal_bf16" for KDA chunked prefill
    std::string kind                = "KDA"; // KDA | GDN | Mamba
    uint32_t    num_heads_local     = 0u;    // Local value heads (GDN) or heads (KDA)
    uint32_t    num_key_heads_local = 0u;    // Local key/query heads (GDN asymmetric, else == num_heads_local)
    uint32_t    head_dim            = 0u;    // Key/query head dim
    uint32_t    value_head_dim      = 0u;    // Value head dim (else == head_dim)
    uint32_t    conv_kernel_size    = 4u;
    uint32_t    cow_slots           = 1u;    // cow_slots_per_seq(max_draft_k) == 1 + K
};

struct OpAttentionPayload {
    AttentionMaskMode        mask_mode            = AttentionMaskMode::Causal;
    bool                     is_mla               = false;
    bool                     has_rope             = false;
    bool                     has_sparse_indexer   = false;
    // DeepSeek V4.1: the sparse list is the window ring then the model's own indexer top-k (an op chain of its own),
    // so the chain runs no indexer or top-k kernel and sparse_topk counts the ring too; a window layer (no indexer)
    // lists its ring alone, in DSA mode 3 as well.
    bool                     list_from_model      = false;
    bool                     has_output_gate      = false;
    std::string              output_gate_type;    // e.g. "sigmoid"
    bool                     use_int4_kv          = true;
    bool                     emit_unnormalized    = false; // P0-6: 1 iff split-KV/CP requires attn_online_finalize_bf16
    bool                     tp8_lane_or_enforced = false;
    uint32_t                 num_q_heads_local    = 0u;
    uint32_t                 num_kv_heads_local   = 0u;
    uint32_t                 head_dim             = 0u;
    uint32_t                 sliding_window       = 0u;
    uint32_t                 block_diffusion_size = 0u;
    uint32_t                 sparse_topk          = 0u;
    bool                     has_attn_sink        = false; // decode with the sink variant (FP32 sink per local head)
    bool                     latent_kv            = false; // K = V = one latent row per token (no kv_b)
    uint32_t                 kv_row_elems         = 0u;    // KV cache values one token stores per layer on this rank
    RopeTableKey             rope_table{};                 // the rope table of this layer's class
    std::vector<std::string> kernels;
    // list_from_model: the list's window ring entries (model.py window_size), read from the ring itself under the
    // sink kernel's read split (P8). Not sliding_window, which caps the KV a launch reads at the window.
    uint32_t                 list_window          = 0u;
};

// RoPE of one tensor's head rows on their last rope_dim values (model.py apply_rotary_emb): the latent KV row before
// the cache write, or the attention output rotated back (inverse) before its projection. One node per tensor, so the
// binder's (node, kernel) identity names the tensor.
struct OpRopePayload {
    std::string  kernel_name = kRopeTailKernel;
    uint32_t     heads_local = 0u;  // head rows per token on this rank
    uint32_t     head_dim    = 0u;
    uint32_t     rope_dim    = 0u;  // rotated values at the end of each head row
    bool         inverse     = false;
    RopeTableKey table{};           // the layer's table (window or sparse class)
};

// FP8 E4M3 block fake quant in place (quantize, then dequantize with one power-of-two scale per block along each
// row): model.py act_quant(x, block, "ue8m0", inplace=True).
struct OpActQuantPayload {
    std::string kernel_name    = kFp8FakeQuantB32Kernel;
    uint32_t    width          = 0u;  // values per row; blocks run along it
    uint32_t    rows_per_token = 1u;  // rows per token on this rank (o: its local head groups)
    uint32_t    block          = 0u;
};

// The compressor pool of a DeepSeek V4.1 kv source layer (model.py Compressor.forward :458-485, ratio above 1): every
// row writes its kv and score rows into its chat slot's tail; a row whose group completes ((p + 1) % ratio == 0)
// also pools the group's `ratio` FP32 rows by the softmax of their scores into one BF16 latent row.
struct OpCompressorPayload {
    std::string kernel_name = kDsv41CsaPoolKernel;
    uint32_t    width       = 0u; // latent values per row
    uint32_t    ratio       = 0u; // tokens per group, 2 to 8
};

// The KV write of a DeepSeek V4.1 layer (banz_dsv41_kv_write_bf16, B12 INTERFACE.md section 3). Mode 0: each row's kv
// into its chat slot's window ring at row p % ring (the provider's ring holds at least `window` rows). Mode 1: a row
// whose group completes ((p + 1) % ratio == 0) into compressed row p / ratio through its block table, blocks of
// kDsv41KvBlockTokens tokens (128 / ratio rows each).
struct OpKvWritePayload {
    std::string kernel_name = kDsv41KvWriteKernel;
    uint32_t    width       = 0u; // values per row
    uint32_t    mode        = 0u; // 0 the window ring, 1 the compressed rows
    uint32_t    ratio       = 1u; // mode 1: tokens per compressed row (1, 2, 4 or 8); mode 0 ignores it
    uint32_t    window      = 0u; // mode 0: the attention window, the fewest ring rows a provider may give
};

// One DeepSeek V4.1 indexer launch (P9 INTERFACE.md section 1, model.py Indexer.forward :543-581): K1 scores a row's
// reachable compressed rows (index keys of its kv source; past the candidate source only the kept 8-row blocks) in
// `slots` slots, K2 finds the CUDA order top-k threshold and writes bitmaps, K3 emits the picks in position order:
// mode 0 the mode 3 list's entries from `entry0` (+ voff), mode 1 the candidate blocks.
struct OpIndexerPayload {
    std::string kernel_name;
    uint32_t    heads_local = 0u;   // K1: index heads on this rank
    uint32_t    head_dim    = 0u;   // K1: 128
    uint32_t    ratio       = 1u;   // the kv source's compress ratio
    uint32_t    slots       = 0u;   // S: score slots a row (a multiple of 128) at the compiled context
    uint32_t    mode        = 0u;   // K2, K3: 0 the top-k list, 1 the candidate blocks
    uint32_t    topk        = 0u;   // K2: 512 (mode 0) or the candidate blocks kept (mode 1)
    uint32_t    use_cand    = 0u;   // 1 past the candidate source
    uint32_t    cand        = 0u;   // MC: candidate blocks a row
    uint32_t    entry0      = 0u;   // K3 mode 0: the first list entry it writes (the window ring's entries)
    uint32_t    voff        = 0u;   // K3 mode 0: added to each compressed row (model.py kv.size(1), the ring)
    float       w_scale     = 0.0f; // K1: softmax_scale * n_heads^-0.5
};

struct OpMoeDispatchPayload {
    std::string      router_kernel                  = "moe_router_topk_bf16";
    std::string      unpack_or_dequant_kernel; // "banz_int4_weight_unpack_sram" or "fp8_dequant_bf16"
    std::string      act_kernel                     = "swiglu_bf16";
    MoeExecutionPath exec_path                      = MoeExecutionPath::RollingRmwSramMme;
    uint32_t         n_routed_experts               = 0u;
    uint32_t         n_local_experts                = 0u;
    uint32_t         top_k                          = 0u;
    uint32_t         moe_inter_local                = 0u;
    uint32_t         rows                           = 0u;
    uint32_t         width_gate_threshold           = kMoeSramMmeRowThreshold;
    bool             use_arc_conditional_activation = true;
    uint32_t         arc_ecb_chunks_256             = 0u;
    bool             use_mme_rmw_accum              = true;
    uint32_t         rmw_user_data                  = kGaudi2MmeUserDataRmwBf16Add;
    bool             l0cd_weights                   = true;
    MmeShapeKey      gate_up_shape{};
    MmeShapeKey      down_shape{};
    uint32_t         ep_rank                        = 0u; // this rank in the expert parallel group (DeepSeek V4.1)
    bool             dense_local_rows               = false; // DeepSeek V4.1: one row per (token, local expert)
};

struct OpEngramPayload {
    EngramPhase phase              = EngramPhase::GateFuse;
    uint32_t    target_layer       = 0u;
    int32_t     scheduled_at_layer = -1;
    uint32_t    lead_layers        = 1u;
    std::string pdma_stream        = "pdma_tx0";
    std::string fuse_kernel        = "engram_gate_fuse_bf16";
    uint64_t    transfer_bytes     = 0ull;
    bool        zero_stall_overlap = true;
};

struct OpMhcResidualPayload {
    uint32_t                 hc_mult        = 4u;
    uint32_t                 sinkhorn_iters = 20u;
    std::vector<std::string> kernels;
};

struct OpCollectivePayload {
    CollectiveTransport transport          = CollectiveTransport::FastArShmSplitHalf;
    uint32_t            world_size         = 1u;
    uint32_t            rows               = 0u;
    uint32_t            hidden_size        = 0u;
    uint64_t            bytes_per_rank     = 0ull;
    bool                split_half_overlap = true;
    double              estimated_ar_us    = 0.0;
    double              hidden_ar_fraction = 0.0;
};

struct OpEdmaPrefetchPayload {
    uint32_t target_layer     = 0u;
    uint8_t  bank_idx         = 0u;
    uint64_t prefetch_bytes   = 0ull;
    uint64_t bank_sram_va     = 0ull;
    uint32_t num_edma_engines = kEdmaComputeEngines;
    uint32_t ecb_chunks_256   = 0u;
};

struct OpSampleOrUnmaskPayload {
    bool                     is_block_diffusion    = false;
    uint32_t                 block_size            = 0u;
    int32_t                  mask_token_id         = 0;
    uint32_t                 max_denoise_steps     = 0u;
    float                    confidence_threshold  = 0.90f;
    float                    remask_threshold      = 0.0f;
    bool                     commit_kv_on_converge = false;
    std::vector<std::string> kernels;
};

using LayerOpPayload = std::variant<
    OpEmbedPayload,
    OpNormPayload,
    OpMmeGemmPayload,
    OpRecurrentPayload,
    OpAttentionPayload,
    OpMoeDispatchPayload,
    OpEngramPayload,
    OpMhcResidualPayload,
    OpCollectivePayload,
    OpEdmaPrefetchPayload,
    OpSampleOrUnmaskPayload,
    OpRopePayload,      // appended: earlier payload indexes stay stable
    OpActQuantPayload,
    OpCompressorPayload,
    OpKvWritePayload,
    OpIndexerPayload
>;

struct LayerOpNode {
    uint32_t       node_id      = 0u;
    int32_t        layer_id     = -1; // -1 = prologue, -2 = epilogue, >=0 = logical layer ID
    LayerOpKind    kind         = LayerOpKind::OpNorm;
    std::string    name;
    std::string    engine;            // "TPC", "MME", "EDMA", "PDMA_TX0", "FAST_AR_SHM", "HCCL"
    uint64_t       sram_offset  = 0ull;
    uint64_t       sram_bytes   = 0ull;
    double         flops        = 0.0;
    uint64_t       hbm_bytes    = 0ull;
    double         est_us       = 0.0;
    bool           b2b_no_fence = false;
    LayerOpPayload payload{};

    std::vector<std::string> referenced_kernels() const;
};

struct LayerPlan {
    uint32_t                 logical_layer_id             = 0u;
    uint32_t                 active_slot_idx              = 0u;
    bool                     is_attention                 = false;
    bool                     is_sliding                   = false;
    bool                     is_sparse                    = false;
    bool                     is_recurrent                 = false;
    bool                     is_moe                       = false;
    bool                     is_engram_fuse               = false;
    bool                     is_engram_prefetch_lead      = false;
    uint32_t                 engram_prefetch_target_layer = 0u;
    uint64_t                 sram_peak_bytes              = 0ull;
    double                   est_layer_us                 = 0.0;
    std::vector<LayerOpNode> ops;
};

// ============================================================================
// Verification, Dry-Run Trace, and Roofline Reports
// ============================================================================

struct HbmBudgetBreakdown {
    uint64_t weights_bytes         = 0ull;
    uint64_t kv_cache_bytes        = 0ull;
    uint64_t recurrent_cow_bytes   = 0ull;
    uint64_t activations_bytes     = 0ull;
    uint64_t workspaces_bytes      = 0ull;
    uint64_t engram_host_ram_bytes = 0ull; // Host-RAM only: 0 bytes HBM!
    uint64_t total_hbm_bytes       = 0ull;
    uint64_t budget_limit_bytes    = kGaudi2UsableHbmBytes;
    bool     fits_in_hbm           = false;
};

struct SramBudgetBreakdown {
    uint64_t total_sram_bytes            = kSramTotalBytes;
    uint64_t reserved_bottom_bytes       = kSramReservedBottom;
    uint64_t usable_sram_bytes           = kSramTotalBytes - kSramReservedBottom;
    uint64_t ping_pong_bytes             = 0ull;
    uint64_t peak_used_bytes             = 0ull;
    uint64_t peak_total_with_guard_bytes = 0ull;
    bool     all_128b_aligned            = true;
    bool     fits_in_sram                = false;
};

struct CompileVerificationReport {
    bool                     ok                     = false;
    std::vector<std::string> referenced_kernels;
    std::vector<std::string> missing_kernels;
    std::vector<std::string> pending_optional_kernels;
    SramBudgetBreakdown      sram{};
    HbmBudgetBreakdown       hbm{};
    bool                     tp_valid               = false;
    bool                     tp8_lane_or_ok         = true;
    bool                     kv_block_128_ok        = true;
    bool                     engram_lead_schedule_ok = true;
    bool                     diffusion_unmask_ok    = true;
    std::vector<std::string> unhandled_spec_keys; // copied from ModelGraphSpec::unhandled_keys
    std::vector<std::string> errors;
};

struct DryRunTraceEntry {
    uint32_t    step_idx    = 0u;
    int32_t     layer_id    = -1;
    LayerOpKind kind        = LayerOpKind::OpNorm;
    std::string name;
    std::string engine;
    uint64_t    sram_offset = 0ull;
    uint64_t    hbm_bytes   = 0ull;
    double      flops       = 0.0;
    double      est_us      = 0.0;
    double      cum_us      = 0.0;
};

struct OpCategoryTimingUs {
    double embed_us            = 0.0;
    double norm_us             = 0.0;
    double mme_gemm_us         = 0.0;
    double recurrent_us        = 0.0;
    double attention_us        = 0.0;
    double moe_us              = 0.0;
    double engram_us           = 0.0;
    double mhc_us              = 0.0;
    double collective_us       = 0.0;
    double edma_us             = 0.0;
    double sample_or_unmask_us = 0.0;

    double total_us() const noexcept {
        return embed_us + norm_us + mme_gemm_us + recurrent_us + attention_us +
               moe_us + engram_us + mhc_us + collective_us + edma_us + sample_or_unmask_us;
    }
};

struct RooflineEstimate {
    uint32_t           active_layers             = 0u;
    uint32_t           total_layers              = 0u;
    double             extrapolation_factor      = 1.0;
    double             active_layers_us          = 0.0;
    double             prologue_epilogue_us      = 0.0;
    double             active_step_us            = 0.0;
    double             extrapolated_full_step_us = 0.0;
    double             projected_tokens_per_sec  = 0.0;
    OpCategoryTimingUs breakdown_us{};
};

// ============================================================================
// Per-Family Op -> `.bnzw` Tensor Weight Binding Table (P0-3)
// ============================================================================

struct WeightSlotBinding {
    uint32_t       node_id   = 0u;
    int32_t        layer_id  = -1;
    std::string    op_name;
    std::string    slot_role;    // e.g. "weight", "w_q", "w_k", "w_v", "conv1d", "A_log", "e0.gate_proj"
    std::string    tensor_name;  // resolved `.bnzw` tensor name
    BnzwTensorView view{};
};

struct WeightBindingTable {
    std::string                             family;
    std::string                             prefix; // e.g. "model.language_model." or "model."
    bool                                    complete = false;
    std::vector<WeightSlotBinding>          bindings;
    std::vector<std::string>                missing;
    std::map<uint32_t, std::vector<size_t>> by_node;

    const WeightSlotBinding* find(uint32_t node_id, const std::string& slot_role) const noexcept;
    std::vector<const WeightSlotBinding*> for_node(uint32_t node_id) const;
    size_t bound_count() const noexcept { return bindings.size(); }
};

// ============================================================================
// Compiled Declarative Layer Graph (`ge::LayerGraph`)
// ============================================================================

class LayerGraph {
public:
    LayerGraph() = default;

    // Selects the active layer indices for the requested 3-Tier Turbo mode.
    static std::vector<uint32_t> select_active_layers(const ModelGraphSpec& spec,
                                                      TurboMode mode);

    // Compiles `spec` into a statically verified `LayerGraph` with SRAM layout,
    // HBM budget check, 24-kernel registry verification, Engram L-1 lead prefetch
    // scheduling, dry-run trace, and roofline latency estimate.
    static bool compile(const ModelGraphSpec& spec,
                        const CompileOptions& opts,
                        LayerGraph& out_graph,
                        CompileVerificationReport* out_report = nullptr);

    bool                          compiled() const noexcept { return compiled_; }
    const ModelGraphSpec&         spec() const noexcept { return spec_; }
    const CompileOptions&         options() const noexcept { return opts_; }
    TurboMode                     turbo_mode() const noexcept { return opts_.mode; }
    uint32_t                      world_size() const noexcept { return world_size_; }
    uint32_t                      effective_rows() const noexcept { return effective_rows_; }
    double                        extrapolation_factor() const noexcept { return roofline_.extrapolation_factor; }
    const std::vector<uint32_t>&  selected_layer_ids() const noexcept { return selected_layer_ids_; }
    const std::vector<LayerOpNode>& prologue_ops() const noexcept { return prologue_ops_; }
    const std::vector<LayerPlan>& layers() const noexcept { return layers_; }
    const std::vector<LayerOpNode>& epilogue_ops() const noexcept { return epilogue_ops_; }
    const CompileVerificationReport& verification() const noexcept { return verification_; }
    const std::vector<DryRunTraceEntry>& dry_run_trace() const noexcept { return dry_run_trace_; }
    const RooflineEstimate&       roofline() const noexcept { return roofline_; }
    const std::vector<MmeShapeKey>& required_mme_shapes() const noexcept { return required_mme_shapes_; }
    uint32_t                      total_op_count() const noexcept;
    uint32_t                      collective_op_count() const noexcept;

    // Returns tensor name prefixes for `BnzwLoader::load_subset_to_hbm(...)` in Tier 2
    // (loads ONLY layers 0..1 + embed/norm/lm_head).
    std::vector<std::string> bnzw_selective_prefixes() const;

    // Binds compiled op nodes to `.bnzw` tensor views for `glm5_next`, `qwen4`, and standard
    // HF families (P0-3). Returns true iff every required weight tensor resolved (missing empty).
    bool bind_weights(const BnzwWeightMap& weights,
                      std::vector<std::string>* missing_out = nullptr,
                      WeightBindingTable* table_out = nullptr);
    const WeightBindingTable& weight_bindings() const noexcept { return weight_bindings_; }

    // Human-readable diagnostic summary of the compiled graph.
    std::string format_summary() const;

private:
    class Compiler; // compile state and per-stage functions of `compile`, defined in layer_graph.cpp

    // `compile` of a spec as given (the DSpark graphs pass their stage spec).
    static bool compile_spec(const ModelGraphSpec& spec, const CompileOptions& opts, LayerGraph& out_graph,
                             CompileVerificationReport* out_report);

    bool                          compiled_       = false;
    ModelGraphSpec                spec_{};
    CompileOptions                opts_{};
    uint32_t                      world_size_     = 1u;
    uint32_t                      effective_rows_ = 32u;
    std::vector<uint32_t>         selected_layer_ids_;
    std::vector<LayerOpNode>      prologue_ops_;
    std::vector<LayerPlan>        layers_;
    std::vector<LayerOpNode>      epilogue_ops_;
    CompileVerificationReport     verification_{};
    std::vector<DryRunTraceEntry> dry_run_trace_;
    RooflineEstimate              roofline_{};
    std::vector<MmeShapeKey>      required_mme_shapes_;
    WeightBindingTable            weight_bindings_{};
};

// ============================================================================
// 3-Tier Zero-Reload Turbo Execution Runner (`ge::LayerGraphRunner`)
// ============================================================================

struct WeightArenaState {
    TurboMode mode                  = TurboMode::Tier3FullResident;
    bool      resident              = false;
    bool      zero_disk_io          = false;
    uint64_t  base_va               = 0ull;
    uint64_t  bytes                 = 0ull;
    uint64_t  engram_host_ram_bytes = 0ull;
    uint64_t  generation            = 0ull; // NEVER increments across hot-reloads!
    uint64_t  synthetic_seed        = 0ull;
    std::vector<std::string> bnzw_prefixes;
};

struct HotReloadStats {
    bool        ok                     = false;
    double      elapsed_seconds        = 0.0;
    size_t      items_reloaded         = 0u;
    uint64_t    arena_generation_before = 0ull;
    uint64_t    arena_generation_after  = 0ull;
    bool        weight_arena_preserved = false;
    bool        within_500ms_sla       = false;
    std::string detail;
};

struct ParityReport {
    bool   passed            = false;
    double cosine_similarity = 0.0;
    double max_abs_err       = 0.0;
    double rms_err           = 0.0;
    size_t elements_checked  = 0u;
};

struct StepExecutionReport {
    bool               ok                        = false;
    bool               aborted                   = false;
    uint64_t           step_id                   = 0ull;
    TurboMode          mode                      = TurboMode::Tier3FullResident;
    uint32_t           ops_executed              = 0u;
    uint32_t           active_layers             = 0u;
    uint32_t           total_layers              = 0u;
    double             extrapolation_factor      = 1.0;
    double             active_step_us            = 0.0;
    double             extrapolated_full_step_us = 0.0;
    double             projected_tokens_per_sec  = 0.0;
    OpCategoryTimingUs breakdown_us{};
};

struct AutoTuneSweepSpec {
    std::vector<uint32_t> fast_ar_max_rows_candidates      = {32u, 64u, 128u};
    std::vector<uint32_t> moe_sram_mme_min_rows_candidates = {8u, 12u, 16u};
    std::vector<bool>     l0cd_candidates                  = {false, true};
    std::vector<bool>     b2b_no_fence_candidates          = {false};
};

struct AutoTuneCandidateResult {
    TurboTuneParams params{};
    bool            verified_ok               = false;
    double          active_step_us            = 0.0;
    double          extrapolated_full_step_us = 0.0;
    double          projected_tokens_per_sec  = 0.0;
};

struct AutoTuneReport {
    bool                                 ok           = false;
    size_t                               evaluated    = 0u;
    double                               elapsed_ms   = 0.0;
    AutoTuneCandidateResult              best{};
    std::vector<AutoTuneCandidateResult> candidates;
};

class LayerGraphRunner {
public:
    using AbortCheckFn = std::function<bool(uint64_t expected_epoch)>;

    LayerGraphRunner() = default;

    // Binds a compiled `LayerGraph` and initializes its 3-Tier weight arena metadata,
    // SRAM ping-pong planner, and canonical 24-kernel registry.
    bool initialize(const LayerGraph& graph,
                    uint64_t weight_arena_base_va = 0x0000002000000000ULL,
                    uint64_t synthetic_seed = 0xB4A2F10000000001ULL,
                    std::string* err_msg = nullptr);

    // Optional wait-free abort check callback (e.g. bound to `AbortCoordinator::is_aborted`).
    void set_abort_check(AbortCheckFn fn) { abort_check_ = std::move(fn); }

    bool                     is_initialized() const noexcept { return initialized_; }
    const LayerGraph&        graph() const noexcept { return graph_; }
    const WeightArenaState&  weight_arena() const noexcept { return arena_; }
    const TpcKernelRegistry& kernel_registry() const noexcept { return kernel_registry_; }
    const MmeDescriptorCache& mme_cache() const noexcept { return mme_cache_; }
    const EdmaSramPingPong&  edma_ping_pong() const noexcept { return edma_ping_pong_; }

    // Deterministic PRNG BF16 weight filler for Tier 1 synthetic on-card/staging buffers (zero disk I/O).
    static void fill_synthetic_weights_bf16(uint16_t* dst,
                                            size_t count,
                                            uint64_t seed,
                                            uint32_t layer_id,
                                            uint32_t tensor_id) noexcept;

    // Hidden-state cosine parity checker for Tier 2 (`cos >= 0.9999`).
    static ParityReport verify_hidden_state_parity(const float* ref,
                                                   const float* actual,
                                                   size_t n,
                                                   double min_cosine = kParityMinCosine) noexcept;

    // <0.5s hot-reload of compiled TPC-C ELF `.text` blobs without touching HBM weights.
    HotReloadStats reload_tpc_elfs(const std::string& elf_dir,
                                   const std::vector<std::string>& only_kernels = {},
                                   uint64_t kernel_hbm_base_va = 0x0000001800000000ULL,
                                   std::string* err_msg = nullptr,
                                   DirectScalCard* card = nullptr);

    // <0.5s hot-reload of offline MME descriptor cache binary without touching HBM weights.
    HotReloadStats reload_mme_cache(const std::string& cache_path,
                                    std::string* err_msg = nullptr);

    // <0.5s hot-reload of MME descriptor cache from an already-populated cache object.
    HotReloadStats reload_mme_cache_from_memory(const MmeDescriptorCache& new_cache);

    // Executes one deterministic dry-run step over the compiled graph, returning
    // per-op µs breakdown, active + extrapolated step latency, and projected tok/s.
    StepExecutionReport execute_step_dry_run(uint64_t step_id,
                                             uint64_t expected_abort_epoch = 0ull) const;

    // Tier 1 `--auto-tune` sweep over FastArShm R crossover, MoE width gate, l0cd,
    // and b2b_exec_with_no_fence.
    static AutoTuneReport run_auto_tune(const ModelGraphSpec& spec,
                                        const CompileOptions& base_opts,
                                        const AutoTuneSweepSpec& sweep = {});

private:
    bool               initialized_ = false;
    LayerGraph         graph_{};
    WeightArenaState   arena_{};
    TpcKernelRegistry  kernel_registry_{};
    MmeDescriptorCache mme_cache_{};
    EdmaSramPingPong   edma_ping_pong_{};
    AbortCheckFn       abort_check_;
};

} // namespace ge
