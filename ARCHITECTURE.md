# banz-f1-engine Full-Stack Architecture

`banz-f1-engine` is a vertically integrated, clean-room inference stack built specifically for Intel Gaudi 2 hardware, eliminating PyTorch, vLLM, and SynapseAI runtime overhead from HTTP ingress down to hardware QMAN/MME/ARC/TPC/RoCE command queues.

---

## 1. End-to-End System Topology

```
Clients (OpenAI SDK / Anthropic SDK / Coding & Agent Harnesses)
  |
  +--> [Optional] Sticky DP4 Router (tools/banz_dp4_router.py)
  |      - Prefix-hash session affinity across multi-card TP1 replicas
  |      - Constant-time Bearer / x-api-key auth & health probing
  |
  +--> Rust HTTP/SSE Control Plane (server/ - banz-f1-server)
  |      - Axum + Tokio async server (/v1/chat/completions, /v1/messages, /metrics)
  |      - Chat templates & tool parsers (Qwen, GLM, DeepSeek, Gemma, GPT-OSS)
  |      - Radix Prefix Cache (server/src/radix_prefix.rs) + Paged KV Manager
  |      - Tiered Host RAM KV Offload (--host-kv-gib, server/src/host_kv_offload.rs)
  |      - Continuous Batching / NanoFlow Scheduler (server/src/nanoflow_scheduler.rs)
  |      - Grammar / JSON Vocab Bitmasking & Stop Holdback
  |      - Supervisor & Watchdog (server/src/supervisor.rs)
  |      - Verified: 475/475 Cargo workspace tests, 0 clippy warnings (-D warnings)
  |
  +--> NDJSON / stdio IPC Bridge (server/src/runner_bridge.rs)
  |      - Framed request/token/prefix-cache control protocol
  |      - Process isolation between HTTP control plane and accelerator memory
  |
  +--> C++20 Gaudi 2 Model Runners (tools/)
  |      - tools/banz_unified_runner.cpp (JSON ModelSpec-driven execution, 85-ELF + fw_v1.2a opt-in)
  |      - tools/banz_qwen4_runner.cpp & tools/banz_qwen4_tp_runner.cpp (GDN + DFlash2 K=8/12 + CoW penalties)
  |      - tools/banz_glm53_runner.cpp (TP4 KDA/MLA/DSA/mHC + dsa_ecb_ptr_swap + opt-in wave_mme_arc_op9)
  |      - .bnzw mmap weight loader (engine/src/bnzw_loader.cpp)
  |
  +--> Direct-SCAL Graph Compiler & Runtime (engine/ + kernels/ + tpc_kernels/)
         - Single-CCB PreparedChain compiler (256 B CCB, outer_bar=1, fences=0, ChainOpKind::kWaveMmeOp9)
         - Native 182-dword MME Descriptor Compiler (16/16 embedded golden shapes, zero libSynapse.so)
         - Zero-Firmware Wave MME (2,248.7 GB/s = 91.8% HBM roof) + volatile ~11 KB custom MME ARC fw_v1.2a ABI v4
         - 85 LUT-Free Gaudi 2 TPC-C Kernels (meta4=0x00, rodata=0, 0 spills, .text < 64 KiB)
         - On-Card CoW Penalty Masking (banz_apply_penalties_bf16.c) + 24-TPC Top-64 Sampling (banz_topk64_bf16.c)
         - Direct RoCEv2 Scale-Up Collectives (900 Gbps/card, deterministic FP32 reduce, compute1 ARC doorbell)
         - 48 MiB SRAM Arena + 5-EDMA Double-Buffered Prefetch + 2 MiB HugePage DMA Pool
```

---

## 2. Control Plane: Rust Server (`server/`)

The control plane is implemented in Rust (edition 2024) for predictable tail latency, memory safety, and zero GIL contention (`475/475` workspace tests, `0` warnings under `cargo clippy --workspace --all-targets -- -D warnings`):

- **Protocol Compatibility:** Serves native OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic (`/v1/messages`) SSE streaming APIs, including tool calling, thinking/reasoning blocks, usage accounting, and Prometheus `/metrics`.
- **Radix Prefix Cache & Host KV Offload (`server/src/radix_prefix.rs`, `server/src/host_kv_offload.rs`):** Maintains a prefix tree of tokenized prompt blocks mapped to HBM KV pages and an optional `--host-kv-gib` host RAM tier backed by 2 MiB HugePage pinned DMA buffers.
- **Speculative & Continuous Batching Coordination:** Supports DFlash2 draft/verify loops (`K=8`, `K=12`, and opt-in `auto 8<->12`), per-slot adaptive speculation depth (`tools/banz_perslot_spec_ctrl.hpp`), prompt-lookup drafting (`server/src/prompt_lookup.rs`), and block-diffusion decoding.

---

## 3. Runner Layer, `.bnzw` Weight Format & Fidelity Verification

- **`.bnzw` v2 Packed Weights (`tools/banz_pack.py` + `engine/src/bnzw_loader.cpp`):** Converts HuggingFace safetensors into pre-sharded, 256-byte-aligned FP8/INT4/MXFP4/BF16 device-ready binary shards with embedded checksums and direct HBM loading.
- **ModelSpec JSON Contract (`models/schema.json` + `models/*.json`):** Declaratively composes 12 architectural primitives (Attention, GQA, MLA, DSA, GDN, KDA, Lightning Attention, Dense FFN, Sparse MoE, mHC, Causal Conv1D, Engram) plus validated speed-lever profiles.
- **`tools/banz_forge.py` Onboarding (85-ELF Catalog):** Inspects HuggingFace `config.json` + safetensors, runs numerical oracle diagnostics (`+1` GemmaRMSNorm, FP8 `exp==15` clamping, fusable weights), emits a validated `ModelSpec`, plans MME shapes, and wires all 85 LUT-free ELFs plus opt-in `wave_mme_arc_op9` (`fw_v1.2a` ABI v4).
- **`tools/banz_fidelity_eval.py` Honest FP8 Verification:** Runs AST-sandboxed Python code synthesis checks, exact math checks, JSON schema validation, tool-call verification, and 4K/16K/32K/64K NIAH retrieval against live endpoints (`20/20` Qwen4, `8/8` Suite A + `6/6` verbatim 32K/64K NIAH GLM-5.3).

---

## 4. Direct-SCAL Accelerator Execution Layer

Built directly on top of `banz-gaudi-compiler`:
- **Single-CCB `PreparedChain`:** Compiles entire decode and prefill steps into a single `256 B` CCB (`outer_bar=1`, `fences=0`, `< 0.05 ms/step` host dispatch) supporting `ChainOpKind::kWaveMmeOp9`.
- **On-Card Sparse MoE (Zero-Firmware Wave MME & Opt-In Custom MME ARC `fw_v1.2a`):**
  - Zero-firmware Wave MME reaches **`2,248.7 GB/s` (`91.8%` HBM roof)** on 42-layer GLM shapes via `tpc_kernels/banz_patch_mme_ecb.c`.
  - Opt-in `wave_mme_arc_op9=on` pairs volatile `~11 KB` custom MME Engine ARC ABI v4 (`fw_v1.2a`) with 2 fused LUT-free TPC MoE ELFs (`tpc_kernels/banz_moe_gu_scale_swiglu_f8_bf16.c`, `tpc_kernels/banz_moe_dn_scale_scatter_bf16.c`, `-84` ops/step) and Gaudi 2's 48 MiB SRAM, accelerating GLM-5.3 TP4 by **`+46.6%` at `C=12`** and **`+45.4%` at `C=8`** with `0` extra weight HBM.
- **On-Card CoW Penalty Masking (`tpc_kernels/banz_apply_penalties_bf16.c` + `tools/banz_device_penalty.hpp`):** Applies repetition, frequency, and presence penalties across the full vocabulary directly on Gaudi 2's 24 TPC cores before `banz_topk64_bf16`, yielding **`2.85x` wall speedup (`98.6-99.1%` recovery)** on Qwen4 `B=16` and **`+14.3% to +17.7%`** on GLM-5.3 TP4 with bit-exact host fallback for histories `> 8,192` tokens.
- **Cold Prefill ECB Pointer Swap (`tools/banz_dsa_cow_ecb_swap.hpp`):** Default `dsa_ecb_ptr_swap=on` boosts GLM-5.3 cold unseen prefill by **`+13.4%`** at 16.4-16.7K (`1,193-1,213 tok/s`), **`+13.0%`** at 32.2K (`919 tok/s`), and **`+10.1%`** at 63.4K (`4/4` bit-exact).
- **Deterministic Multi-Card RoCEv2:** `engine/src/direct_roce_nic.cpp` drives Gaudi 2's 21 internal 100 Gbps NICs over shared `core_fd` PMMU addresses with `compute1` ARC LBW doorbells and fixed-order FP32 reductions.

---

## 5. Hardware Safety & Observability

- **Environment-Driven Module Isolation (`engine/src/hw_direct_scal.cpp`):** `DirectScalCard::is_module_allowed` enforces `BANZ_ALLOWED_MODULES` and optional `BANZ_DENIED_MODULES` (plus RoCE peer masks) so multi-tenant 8-card Gaudi 2 hosts stay isolated without hardcoded card IDs.
- **Read-Only VUART Health Monitor (`tools/banz_vuart_watch.py`):** Passively monitors card health/thermal telemetry without interfering with active compute streams.
