# banz-f1-engine Full-Stack Architecture

`banz-f1-engine` is a vertically integrated, clean-room inference stack built specifically for Intel Gaudi 2 hardware, eliminating PyTorch, vLLM, and SynapseAI runtime overhead from HTTP ingress all the way down to hardware QMAN/MME/TPC/RoCE command queues.

---

## 1. End-to-End System Topology

```
Clients (OpenAI SDK / Anthropic SDK / Agent Harnesses)
  |
  +--> [Optional] Sticky DP4 Router (tools/banz_dp4_router.py)
  |      - Prefix-hash session affinity across 4x TP1 workers
  |      - Constant-time Bearer / x-api-key auth & health probing
  |
  +--> Rust HTTP/SSE Control Plane (server/ - banz-f1-server)
  |      - Axum + Tokio async server (/v1/chat/completions, /v1/messages, /metrics)
  |      - Chat templates & tool parsers (resin-recipe: Qwen, GLM, DeepSeek, Gemma, GPT-OSS)
  |      - Radix Prefix Cache (radix_prefix.rs) + Paged KV Manager (resin-core)
  |      - Tiered Host RAM KV Offload (--host-kv-gib, host_kv_offload.rs)
  |      - Continuous Batching / NanoFlow Scheduler (nanoflow_scheduler.rs, concurrency_turbo.rs)
  |      - Grammar / JSON Vocab Bitmasking (vocab_bitmask.rs) & Stop Holdback
  |      - Supervisor & Watchdog (supervisor.rs)
  |
  +--> NDJSON / stdio IPC Bridge (runner_bridge.rs)
  |      - Zero-dependency framed request/token/prefix-cache control protocol
  |      - Process isolation between HTTP control plane and accelerator memory
  |
  +--> C++20 Gaudi 2 Model Runners (tools/)
  |      - banz_unified_runner.cpp (JSON ModelSpec-driven execution)
  |      - banz_glm53_runner.cpp (TP4 KDA/MLA/DSA/mHC + DFlash2 / MTP)
  |      - banz_qwen4_runner.cpp & banz_qwen4_tp_runner.cpp (TP1/DP4/TP2 GDN + DFlash2)
  |      - Speculative Decode (DFlash2 / Async MTP), Per-Slot Spec Controller, .bnzw mmap loader
  |
  +--> Direct-SCAL Graph Compiler & Runtime (engine/ + kernels/ + tpc_kernels/)
         - PreparedChain QMAN/SOB/MON/FENCE compiler (736 -> 1 barrier, <0.05 ms/step)
         - Native 182-dword MME Descriptor Compiler (16/16 bit-exact, zero libSynapse.so)
         - On-Card Wave MME FP8 Pointer-Swap (BASE_ADDR_B + NULL_DESC 0x83FF + RMW BF16 ADD)
         - 82 LUT-Free Gaudi 2 TPC-C Kernels (meta4=0x00, rodata=0, 0 spills)
         - Direct RoCEv2 Scale-Up Collectives (900 Gbps/card, compute1 ARC LBW doorbell)
         - 48 MiB SRAM Arena + 5-EDMA Double-Buffered Prefetch + 2 MiB HugePage DMA Pool
```

---

## 2. Control Plane: Rust Server (`server/`)

The control plane is implemented in Rust (edition 2024) for predictable tail latency, memory safety, and zero GIL contention:

- **Protocol Compatibility:** Serves native OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic (`/v1/messages`) SSE streaming APIs, including tool calling, thinking/reasoning blocks, usage accounting, and Prometheus `/metrics`.
- **Radix Prefix Cache & Host KV Offload (`radix_prefix.rs`, `host_kv_offload.rs`):** Maintains a prefix tree of tokenized prompt blocks mapped to HBM KV pages and an optional `--host-kv-gib` host RAM tier backed by 2 MiB HugePage pinned DMA buffers. Warm 16K prefix restores complete in **47.6 ms**.
- **Speculative & Continuous Batching Coordination:** Supports DFlash2 draft/verify loops, per-slot adaptive speculation depth (`banz_perslot_spec_ctrl.hpp`), prompt-lookup drafting (`prompt_lookup.rs`), and block-diffusion decoding (`diffusion_loop.rs`).

---

## 3. Runner Layer & `.bnzw` Weight Format

- **`.bnzw` v2 Packed Weights (`tools/banz_pack.py` + `engine/src/bnzw_loader.cpp`):** Converts HuggingFace safetensors into pre-sharded, 256-byte-aligned, FP8/INT4/MXFP4/BF16 device-ready binary shards with embedded CRC/alignment headers. Supports direct mmap loading straight into Gaudi 2 HBM.
- **ModelSpec JSON Contract (`models/schema.json` + `models/*.json`):** Declaratively composes 12 architectural primitives (Attention, GQA, MLA, DSA, GDN, KDA, Lightning Attention, Dense FFN, Sparse MoE, mHC, Causal Conv1D, Engram) plus validated speed-lever profiles.
- **`banz_forge.py` One-Command Onboarding:** Reads any HuggingFace `config.json` + safetensors index, runs numerical oracle checks (`+1` GemmaRMSNorm detection, FP8 `exp==15` clamping scan, weight-fusion opportunities), emits a `ModelSpec`, plans MME buckets, and generates the optimal architecture-driven lever configuration.

---

## 4. Direct-SCAL Accelerator Execution Layer

Built directly on top of `banz-gaudi-compiler`:
- **Zero `synLaunch`:** All MME, TPC, EDMA, and RoCE operations are compiled into device-resident ARC ECB `PreparedChain` streams with **1 outer completion barrier** per step (`< 0.05 ms/step` host dispatch).
- **On-Card Sparse MoE & Top-64 Sampling:** MoE router TPC kernels select experts on-card and `banz_patch_mme_ecb` rewrites MME `BASE_ADDR_B` and `NULL_DESC 0x83FF` entries directly in device memory for hardware `RMW BF16 ADD` (reaching **2.20 TB/s** in pure MME microbenchmarks; opt-in `off` in live runners where 1-barrier `PCHAIN` `prmoe_f8mac` + `moe_mme_min_tokens=48` leads). Separately, `banz_topk64_bf16` performs 24-TPC Top-64 vocabulary sampling (`150K+` logits -> top-64) on-device to accelerate batched `T>0` decode by **3.13x** at `B=16`.
- **Deterministic Multi-Card RoCEv2:** `direct_roce_nic.cpp` drives Gaudi 2's 21 internal 100 Gbps NICs directly over shared `core_fd` PMMU virtual addresses, ringing doorbells from the `compute1` ARC LBW bus (`12-17.8 us` 1-link / `32.3 us` 4-card 3-link mesh; `+3.15%` at live TP4 `C=12`) and reducing rank shards in fixed FP32 order for deterministic multi-card outputs.

---

## 5. Hardware Safety & Observability

- **Read-Only VUART Health Monitor (`tools/banz_vuart_watch.py`):** Passively monitors card health/thermal telemetry without interfering with active compute streams.
- **Module Allowlist Isolation:** `DirectScalCard::is_module_allowed` and RoCE NIC peer masks strictly restrict execution to the explicitly configured `HABANA_VISIBLE_MODULES` set, preventing accidental interference with other workloads on shared 8-card nodes.
