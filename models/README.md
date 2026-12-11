# Banz F1 Declarative Composable Model Registry

Adding a new LLM architecture to Banz F1 **never requires writing a new C++ engine class**. Instead, every model family is declared as a JSON document conforming to [`schema.json`](schema.json) by composing **12 orthogonal runtime primitives** over the Direct-SCAL C++20 core, TPC-C kernel library, and `.bnzw` streaming weight loader.

## 1. The 12 Orthogonal Primitives

| Category | Primitive | Gaudi 2 Execution & Kernel Contract |
|---|---|---|
| **Norm** | `RMSNorm` / `GemmaRMSNorm` / `LayerNorm` | Vectorized BF16/FP32 TPC-C (`rms_norm_bf16.c`); optional per-head QK-norm and pre+post placement. |
| **Attention** | `Attention(Causal)` | Full causal GQA/MHA with INT4/FP8/BF16 128-token paged KV cache (`banz_int4_kv_dequant_bf16.c`, `attn_online_finalize_bf16.c`). |
| **Attention** | `Attention(Sliding)` | Sliding-window causal attention with circular 128-token KV page eviction. |
| **Attention** | `Attention(MLA)` | Multi-head Latent Attention (`q_lora_rank`, `kv_lora_rank`) absorbing `W_UK` / `W_UV` into compressed KV pages. |
| **Attention** | `Attention(DSA)` | DeepSeek/MiniMax Sparse Attention top-k token/block indexer (`indexer_score_bf16.c`) gating long-context KV gathers. |
| **Attention** | `Attention(BlockDiffusion)` | **Intra-block bidirectional** attention over `[B_diff]` active tokens + **inter-block causal** KV cache over committed prefix blocks. |
| **Recurrent** | `Recurrent(KDA)` | Kernelized Delta Attention linear recurrence (`kda_recurrent.c`) + short Conv1d with spec-safe `(1 + K)` CoW state slots. |
| **Recurrent** | `Recurrent(GDN)` | Gated DeltaNet recurrence (`gdn_recurrent_body.h`) + short Conv1d with `(1 + K)` CoW state slots. |
| **Recurrent** | `Recurrent(Mamba)` | Selective SSM recurrence with `(1 + K)` CoW state slots and 128-token radix checkpoints. |
| **FFN** | `FFN(Dense)` / `FFN(MoE)` | Width-gated MoE: TPC streaming GEMV for `R = 1..8`, Rolling/RMW-SRAM MME for `R >= 12` (zero duplicate expert copies per R2). |
| **Memory** | `EngramHostPrefetch` | Host-RAM N-gram lookup table (`engram_host_table.bin`, zero HBM cost) prefetched 1 layer ahead via Direct-SCAL async PDMA H2D and fused into residual hidden state by `engram_gate_fuse_bf16.c`. |
| **Residual** | `Residual(Std)` / `Residual(mHC)` | Standard residual add or 4-stream Manifold Hyper-Connections (`mhc_sinkhorn_f32.c`, `mhc_collapse_bf16.c`). |
| **Decode Loop** | `DecodeLoop(Autoregressive \| Speculative \| BlockDiffusion)` | Depth-2 async Host-ECB loop: standard AR, adaptive-`K(B)` batched MTP/DSpine/DFlash2 speculation, or parallel Block-Diffusion iterative unmasking (`diffusion_unmask_step.c`). |

## 2. Shipped Reference Model Specs

| Spec File | Family | Token Mixers | FFN | Special Primitives | Supported TP |
|---|---|---|---|---|---|
| [`glm53_flash.json`](glm53_flash.json) | GLM-5.3-Flash (45L, H=4096) | 34x `Recurrent(KDA)` + 11x `Attention(MLA+DSA)` | 3x Dense + 42x MoE (288E, top-8, FP8) | `Residual(mHC)` (4-stream), NoPE MLA, MTP + DSpine/DFlash2 | TP4, TP8 |
| [`minimax_m3.json`](minimax_m3.json) | MiniMax-M3 (60L, H=6144) | 3x `Attention(Causal)` + 57x `Attention(DSA)` GQA (64Q/4KV) | 3x Dense + 57x MoE (128E, top-4, FP8 AutoRound) | `GemmaRMSNorm`, `swigluoai`, 7x MTP, TP8 KV replication | TP8 |
| [`deepseek_v4_engram.json`](deepseek_v4_engram.json) | DeepSeek-V4-Engram (40L, H=5120) | 40x `Attention(MLA+DSA)` | 40x MoE (384E, top-8, FP4, EP local) | `Residual(mHC)`, **`EngramHostPrefetch`** (L1, L14), 3x MTP | TP4, TP8 |
| [`qwen_engram.json`](qwen_engram.json) | Qwen-Engram (48L, H=4096) | 36x `Recurrent(GDN)` + 12x `Attention(Causal)` (32Q/4KV) | 48x MoE (128E, top-8, FP8) | **`EngramHostPrefetch`** (L2, L18, L34), MTP/DFlash2 | TP2, TP4, TP8 |
| [`diffusion_gemma.json`](diffusion_gemma.json) | Diffusion-Gemma (42L, H=3840) | 35x `Attention(Sliding)` + 7x `Attention(BlockDiffusion)` | 42x Dense GeGLU | **`DecodeLoop(BlockDiffusion)`** (block=32, `diffusion_unmask_step.c`), `GemmaRMSNorm` | TP1, TP2, TP4 |
| [`ernie55_flash.json`](ernie55_flash.json) | ERNIE-5.5-Flash (43L, H=4096) | 37x `Attention(Sliding)` (HCA128) + 6x `Attention(MLA+DSA)` | 1x Dense + 42x MoE (512E, top-10, MXFP4 W4A8) | `Residual(mHC)` (4-stream), 2x MTP + Echo/DSpine | TP2, TP4, TP8 |
| [`mimo_v26_flash.json`](mimo_v26_flash.json) | MiMo-V2.6-Flash (48L, H=4096) | 39x `Attention(Sliding)` + 9x `Attention(Causal)` GQA (64Q/8KV) | 1x Dense + 47x MoE (256E, top-8, MXFP4) | 5x Native MTP + DSpine/DFlash2, 1M context | TP2, TP4, TP8 |
| [`qwen4_35b_a3b.json`](qwen4_35b_a3b.json) | Qwen4-35B-A3B (40L, H=2048) | 30x `Recurrent(GDN)` + 10x `Attention(DSA)` GQA (16Q/4KV) | 40x MoE (256E, top-8, FP8) | **`EngramHostPrefetch`** (all 40L, host DDR, 0 HBM), 8x TP1 ready | TP1, TP2, TP4 |

## 3. Sharding Rules (TP1 / TP2 / TP4 / TP8)

- **TP1 (`world_size = 1`):** Bypasses all collectives completely; up to 8 independent DP replicas per 8-card Gaudi 2 node.
- **TP2 / TP4 / TP8 (`world_size in {2, 4, 8}`):**
  - `column_parallel`: sharded evenly along `axis 0` (output features: `q_proj`, `k_proj`, `v_proj`, `q_b_proj`, `gate_proj`, `up_proj`, `w13`, `lm_head`).
  - `row_parallel`: sharded evenly along `axis -1` (input features: `o_proj`, `down_proj`, `w2`), followed by Direct RoCEv2 AllReduce (`900 Gbps/card` across 21 internal 100 Gbps NICs, deterministic fixed-order FP32 reduce, `compute1` ARC LBW doorbell, zero HCCL; with `FastArShmArena` hugepage SHM fallback for non-RDMA debug).
  - `replicated`: small parameters (norms, biases, routers, mHC tables, embeddings when small) replicated verbatim on every rank.
  - `host_ram_only`: Engram N-gram lookup tables packed into `engram_host_table.bin` instead of `rank{r}.bnzw` - **0 bytes of HBM** consumed!

## 4. Context Regimes & Day-1 KV Contracts

Every model defines three explicit serving regimes (`short`, `medium`, `long`) while upholding Banz F1's Day-1 invariants:
1. **128-token canonical KV block alignment** + `tp8_lane_or_ownership: true` (prevents silent TP8 zeroing).
2. **INT4 symmetric paged KV** (`~6.5x` denser than FP8) + two-tier Host-RAM preempt-by-swap over Direct-SCAL PDMA.
3. **Jointly-evicted KV + Recurrent-State Radix Prefix Cache** (Prompt-End-Only, End-of-Gen Tail-Fuse, One-Row-Per-Session Supersede).
4. **Block-Diffusion KV Commit:** For `DecodeLoop(BlockDiffusion)`, active block tokens attend bidirectionally in scratch SRAM/HBM during denoising iterations and commit into the causal 128-token paged KV cache once all tokens in the block converge (or `max_denoise_steps_per_block` is reached).

## 5. How to Add a New Model Family in 3 Steps

1. **Create `models/<my_model>.json`** matching `schema.json` (pick your primitives from the table above and set exact `config.json` dimensions).
2. **Inspect & pack offline** with `tools/banz_pack.py` (capped at `<= 8` CPU threads):
   ```bash
   python3 tools/banz_pack.py --model /data/models/MyModel --spec models/<my_model>.json --tp 4 --inspect
   python3 tools/banz_pack.py --model /data/models/MyModel --spec models/<my_model>.json --tp 4 --pack --out /data/packs/my_model_tp4 --jobs 8
   ```
3. **Load with `ge::BnzwLoader`** (`engine/include/banz/bnzw_loader.hpp`): streams `rank{r}.bnzw` via 64 MiB double-buffered 4-thread `pread` + Direct-SCAL async PDMA straight into one contiguous HBM arena, and optionally mmaps `engram_host_table.bin` in host RAM.
