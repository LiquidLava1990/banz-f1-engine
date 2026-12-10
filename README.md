# Banz F1 Engine

[![CI](https://github.com/LiquidLava1990/banz-f1-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/LiquidLava1990/banz-f1-engine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LiquidLava1990/banz-f1-engine?display_name=tag)](https://github.com/LiquidLava1990/banz-f1-engine/releases/tag/v1.0.0)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](./COMMERCIAL_LICENSE.md)
[![Hardware: Intel Gaudi 2](https://img.shields.io/badge/Hardware-Intel%20Gaudi%202-0071C5.svg)](#verified-intel-gaudi-2-silicon-benchmarks)

**Bare-metal LLM inference engine for Intel Gaudi 2. Zero PyTorch. Zero vLLM. Zero SynapseAI.**

Banz F1 replaces the entire Python/PyTorch/SynapseAI serving stack with a vertically integrated C++20 compiler, 82 LUT-free Gaudi 2 TPC-C kernels, direct 900 Gbps/card RoCEv2 collectives, speculative decoding (DFlash2 / MTP), and a Rust OpenAI & Anthropic HTTP/SSE server. It turns Intel Gaudi 2 cards into low-latency, high-concurrency inference machines at **324+ tok/s solo** and **367-372 tok/s batched** on real silicon.

> Looking only for the standalone graph compiler, native MME descriptor codegen, TPC-C kernels, and RoCEv2 collective runtime? See **[banz-gaudi-compiler](https://github.com/LiquidLava1990/banz-gaudi-compiler)**.

### Why Banz F1 vs Traditional Gaudi 2 Stacks

| Dimension | PyTorch + vLLM + SynapseAI | **Banz F1 Engine (Bare-Metal)** |
| :--- | :--- | :--- |
| **Runtime Dependencies** | PyTorch, Python GIL, `libSynapse.so` | **Zero PyTorch, zero vLLM, zero `synLaunch`** |
| **Host Dispatch Overhead** | `5-15 ms/step` + graph-cache stalls | **`< 0.05 ms/step`** (`736 -> 1` outer barrier) |
| **Multi-Card Collectives** | HCCL / host-synchronized hops | **Direct RoCEv2** (`900 Gbps/card`, `compute1` ARC doorbell, fixed-order FP32) |
| **HTTP Control Plane** | Python asyncio / uvicorn | **Rust (Axum/Tokio)** OpenAI & Anthropic SSE + 48 GiB radix/hugepage prefix cache |
| **Onboarding New Models** | Custom Python/C++ model forks | **Declarative JSON ModelSpecs** + `banz_forge.py` one-command packer |

---

## Verified Intel Gaudi 2 Silicon Benchmarks

Measured directly on Intel Gaudi 2 hardware (`96 GiB HBM2E/card`, `2.45 TB/s` peak HBM bandwidth):

| Workload / Model | Topology | Benchmark Metric | Verified Silicon Result |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B (FP8)** | 1-Card (TP1/DP4) | Solo Decode (DFlash2 spec) | **324.4 tok/s** |
| **Qwen4-35B-A3B (FP8)** | 1-Card (TP1/DP4) | `B=16, T=1.0` Batched Decode | **366.8 agg_wall / 558.8 agg_dec tok/s** (`3.13x` wall / `+213%` vs host sampling via 24-TPC Top-64) |
| **Qwen4-35B-A3B (FP8)** | 1-Card (TP1/DP4) | 16K Warm Prefix Restore | **47.6 ms** (2 MiB hugepages) |
| **Qwen4-35B-A3B (FP8)** | 1-Card (TP1/DP4) | 64K Long-Context Prefill & Decode | **24.6s** (Card 6, `156.6 tok/s`) / **25.9s** (Card 4, **161.4 tok/s** dec), `0` OOMs |
| **Qwen4-35B-A3B (FP8)** | 1-Card (TP1/DP4) | Hot HBM KV & Host Cache | **2.10M hot HBM KV/card + 48 GiB Host RAM prefix cache** (`32+16 GiB`) |
| **GLM-5.3-Flash (FP8)** | 4-Card (TP4) | Solo Decode (DFlash2 spec) | **128.8 tok/s** `T=0` / **93.4 tok/s** controlled `T=1.0` (`+19.5%`; `139.6 tok/s` single-prompt HTTP burst) |
| **GLM-5.3-Flash (FP8)** | 4-Card (TP4) | Concurrent `C=8` | **329.7 tok/s** (`2.14x`) |
| **GLM-5.3-Flash (FP8)** | 4-Card (TP4) | Concurrent `C=12, T=0` | **372.2 tok/s** (`1.93x`) |
| **GLM-5.3-Flash (FP8)** | 4-Card (TP4) | Concurrent `C=12, T=1.0` | **210.3 tok/s** (`1.51x`, Top-64 `top_p=0.85`) |
| **GLM-5.3-Flash (FP8)** | 4-Card (TP4) | `compute1` ARC LBW RoCEv2 Doorbell | **+3.15% at `C=12`** (`100%` bit-exact, `4,864/4,864` tok; `12-17.8 us` 1-link / `32.3 us` 4-card 3-link mesh) |
| **GLM-5.3-Flash (FP8)** | 4-Card (TP4) | KV & Context Capacity | **2.10M hot HBM KV + 256K/req ctx + 48 GiB RAM prefix cache** (`4.35 GiB` cold / `3.92 GiB` warm free HBM) |
| **Native MME Compiler** | Gaudi 2 MME | 182-dword HW Descriptors | **16/16 shapes `100%` bit-exact** vs `.bzf1` on real silicon (`0%` overhead, zero `libSynapse.so`) |
| **On-Card Wave MME MoE** | Gaudi 2 MME | FP8 Pointer-Swap + `NULL_DESC 0x83FF` + `RMW BF16 ADD` | **2.20 TB/s** pure MME microbench (**89.6%** peak HBM; `1.89 TB/s` w/ patcher; opt-in `off` in live runners) |
| **TPC-C Kernel Hygiene** | 24 TPC Cores | LUT-Free ELFs & 0-ULP MXFP4->SRAM | **82/82 ELFs** (`0` spills, `0` LUT ops, `rodata=0`), **100% 0-ULP MXFP4->SRAM** (`0/8.4M` weights, `0/32K` scales) |
| **PreparedChain Dispatch** | Direct-SCAL | Host Step Overhead | **< 0.05 ms/step** (`736 -> 1` outer barrier vs `5-15 ms/step`) |
| **Model Coverage** | Spec-Driven Unified Runner | Frontier Architecture Specs | **8 shipped JSON specs + 10 synthetic presets** (`12/12` unified runner models validated) |

See [BENCHMARKS.md](./BENCHMARKS.md) for the complete roofline breakdown and hardware methodology.

---

## Everything Included to Run Models End-to-End

1. **Custom Gaudi 2 Graph Compiler (`engine/`):**
   - Direct-SCAL QMAN/SOB/MON/FENCE `PreparedChain` compiler (`736 -> 1` barrier collapse, `< 0.05 ms/step` host dispatch).
   - Clean-Room Native 182-dword MME Descriptor Compiler (`16/16` shapes `100%` bit-exact vs `.bzf1` on real silicon, `0%` overhead, zero `libSynapse.so`).
   - Direct RoCEv2 Scale-Up Collective Engine (`900 Gbps/card`, deterministic fixed-order FP32 reduce, `compute1` ARC LBW doorbell `+3.15%` at `C=12` with `100%` bit-exact `4,864/4,864` tok; `12-17.8 us` 1-link / `32.3 us` 4-card 3-link mesh).
   - On-Card Wave MME FP8 Pointer-Swap (`BASE_ADDR_B` + `NULL_DESC 0x83FF` + `RMW BF16 ADD`, `2.20 TB/s = 89.6%` peak HBM pure MME microbench, `1.89 TB/s` w/ 24-TPC patcher, `0` custom ARC firmware; opt-in `off` in live runners).
   - 48 MiB SRAM Arena, 5-EDMA Double-Buffered Prefetch Ring, and 2 MiB HugePage Pinned DMA Pool.

2. **82 LUT-Free Gaudi 2 TPC-C Kernels (`kernels/` + `tpc_kernels/`):**
   - Strictly `meta4=0x00`, `.rodata=0`, `0` VRF spills, `0` SFU LUT instructions, `.text < 64 KiB` across all `82/82` ELFs.
   - Includes `banz_topk64_bf16` (24-TPC Top-64), `banz_patch_mme_ecb`, `100%` 0-ULP `fp4_to_fp8_unpack_sram` (`0/8.4M` weights, `0/32K` scales), `#80` Lightning Attention, FlashAttention MME prefill, KDA, GDN, MLA, DSA, mHC, Causal Conv1D, Engram, and INT4/FP8 KV kernels.

3. **Model Runners (`tools/`):**
   - **Spec-Driven Unified Runner (`banz_unified_runner.cpp`):** Runs models directly from JSON specs (`models/*.json`).
   - **GLM-5.3-Flash TP4 Runner (`banz_glm53_runner.cpp`):** Full TP4 RoCEv2 + DFlash2 / MTP speculative decode + 256K context + INT4/FP8 KV.
   - **Qwen4 TP1 / DP4 / TP2 Runners (`banz_qwen4_runner.cpp`, `banz_qwen4_tp_runner.cpp`):** GDN + Attention hybrid with DFlash2 speculative decode and warm prefix restore.

4. **Production Rust OpenAI & Anthropic HTTP/SSE Server (`server/`):**
   - Drop-in `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (Anthropic), `/v1/models`, `/health`, and Prometheus `/metrics`.
   - Radix Prefix Cache (`radix_prefix.rs`) + Tiered Host RAM KV Offload (`--host-kv-gib`, `host_kv_offload.rs`).
   - Structured output / vocabulary bitmasking, tool-call parsing across Qwen/GLM/DeepSeek/Gemma/GPT-OSS/Inkling2, Bearer / `x-api-key` auth, and supervisor recovery.

5. **Model Onboarding, Routing & Hardware Observability (`tools/`):**
   - **`banz_forge.py`:** Zero-dependency CLI that inspects any HuggingFace checkpoint, generates a validated `ModelSpec` JSON, plans MME shapes, selects architecture-driven speed levers, and packs `.bnzw` shards.
   - **`banz_synth_model_lab.py`:** Zero-download synthetic frontier lab validating 10 synthetic frontier presets (6 families + 4 sibling variants) alongside 8 shipped `models/*.json` specs.
   - **`banz_dp4_router.py`:** Prefix-sticky DP4 HTTP/SSE router for scaling single-card runners across 4+ Gaudi 2 cards with session/prefix affinity.
   - **`banz_vuart_watch.py`:** Read-only VUART hardware health monitor for non-intrusive card observability.

---

## Quickstart

See [QUICKSTART.md](./QUICKSTART.md) for the complete fresh-machine setup, weight packing, server launch, and `curl` verification guide.

```bash
# 1. Build compiler + tests (CPU or Gaudi host, capped at 8 threads)
cmake -S . -B build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux-x86_64 -j 8
ctest --test-dir build/linux-x86_64 --output-on-failure

# 2. Build the Rust OpenAI/Anthropic HTTP/SSE server
cd server && cargo build --release --jobs 8 && cd ..

# 3. Inspect & pack a HuggingFace checkpoint
python3 tools/banz_forge.py inspect /data/models/My-Model --out models/my_model.json
python3 tools/banz_pack.py --model /data/models/My-Model --spec models/my_model.json \
  --tp 1 --pack --out /data/packs/my_model_tp1 --jobs 8

# 4. Launch the OpenAI/Anthropic server with 32 GiB radix prefix cache (+ optional --host-kv-gib swap offload)
./server/target/release/banz-f1-server \
  --listen 0.0.0.0:8000 \
  --model-spec models/my_model.json \
  --radix-prefix-max-mib 32768
```

---

## Documentation Index

- [QUICKSTART.md](./QUICKSTART.md) - Fresh Gaudi 2 machine setup, build, `banz_forge.py` packing, server launch, and `curl` tests
- [BENCHMARKS.md](./BENCHMARKS.md) - Full verified silicon benchmark report vs Gaudi 2 hardware ceilings
- [ARCHITECTURE.md](./ARCHITECTURE.md) - Full-stack system design from Rust HTTP/SSE server down to Gaudi 2 QMAN/MME/TPC/RoCE hardware
- [CHANGELOG.md](./CHANGELOG.md) - Versioned release history (`v1.0.0`)
- [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) - Commercial dual-licensing terms

---

## License

`banz-f1-engine` is **Dual-Licensed under GNU AGPL-3.0-or-later AND Commercial License**:
- **Open Source:** GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`). See [LICENSE](./LICENSE).
- **Commercial:** Organizations deploying modified versions as a closed-source hosted API/SaaS or integrating into proprietary products without AGPL-3.0 source-disclosure obligations may obtain a commercial license. See [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md).
- Third-party Apache-2.0 / MIT attributions (Resin crates, GaudiRT TPC-C kernel derivatives, and model chat templates) are preserved in [NOTICE](./NOTICE).
