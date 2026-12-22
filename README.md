# Banz F1 Engine

[![CI](https://github.com/LiquidLava1990/banz-f1-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/LiquidLava1990/banz-f1-engine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LiquidLava1990/banz-f1-engine?display_name=tag)](https://github.com/LiquidLava1990/banz-f1-engine/releases/tag/v1.1.0)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](./COMMERCIAL_LICENSE.md)
[![Hardware: Intel Gaudi 2](https://img.shields.io/badge/Hardware-Intel%20Gaudi%202-0071C5.svg)](#verified-intel-gaudi-2-silicon-benchmarks)

**Bare-metal LLM inference engine for Intel Gaudi 2. Zero PyTorch. Zero vLLM. Zero SynapseAI.**

Banz F1 replaces the entire Python/PyTorch/SynapseAI serving stack with a vertically integrated C++20 single-CCB `PreparedChain v2` compiler (`24-SOB SM1` barrier collapse), LUT-free Gaudi 2 TPC-C kernels, volatile user-space custom MME Engine ARC ABI v5 (`fw_v1.7` "ARC Turbo"), automatic eFuse slow-TPC binning, direct `900 Gbps/card` 1-Chain In-Chain RoCEv2 collectives, DFlash2 / MTP fused speculative decoding, Dynamic Paged KV Pool + optional FP4 MLA KV & 64 GiB host-RAM KV offload, on-card CoW penalty masking, self-healing DP4 routing, and a Rust HTTP/SSE server. On **4x Intel Gaudi 2 EP4** (**DeepSeek-V4.1-Flash**) it delivers **`156.7 tok/s`** 1-user exact code, **`143.8 tok/s`** 1-user exact math, **`357.5 tok/s`** 8-user coherent decode, **`3,736.6 tok/s`** 8K cold prefill, **`109K+`** recall PASS, **`12.79 GiB/card`** free HBM, and multi-turn Vision Turn-1/Turn-2 PASS; on **1x Intel Gaudi 2 DP4** (**Qwen4-35B-A3B**, **`524K`** served context, Vision PASS) it delivers **`357.3 tok/s`** greedy math, **`305.9 tok/s`** sampled math, and **`256.5 tok/s`** sampled code with fused speculative decode (`142.9 tok/s` bare `B=1`, `925.5 tok/s` bare `B=16`, `1,342.8 tok/s` bare `B=32`); on **4x Intel Gaudi 2 TP4** (**GLM-5.3-Flash**, `256K` context) it delivers **`81.8 tok/s`** bare / **`204-238 tok/s`** live DFlash2 solo, **`796.1 tok/s`** at `B=32`, and **`212.4 tok/s`** at 4K / **`195.8 tok/s`** at 8K sparse decode, all with **`0/8` uncorrected volatile ECC** and **`100.0%`** bit-exact parity on live silicon.

> Looking only for the standalone graph compiler, native MME descriptor codegen, 113 TPC-C kernels, `fw_v1.7` ARC ABI v5 firmware, and RoCEv2 collective runtime? See **[banz-gaudi-compiler](https://github.com/LiquidLava1990/banz-gaudi-compiler)**.

### Why Banz F1 vs Traditional Gaudi 2 Stacks

| Dimension | PyTorch + vLLM + SynapseAI | **Banz F1 Engine (Bare-Metal)** |
| :--- | :--- | :--- |
| **Runtime Dependencies** | PyTorch, Python GIL, `libSynapse.so` | **Zero PyTorch, zero vLLM, zero `synLaunch`** |
| **Step Dispatch Overhead** | `5-15 ms/step` + graph-cache stalls | **Single-CCB `PreparedChain v2` + `24-SOB SM1`** (`256 B` CCB, outer bars `683 -> 21`, `< 0.06 ms/step` host) |
| **Dynamic Sparse MoE** | Host sync or TPC fallback | **Wave MME (`2,248.7 GB/s` = `91.8%` HBM roof)** + volatile ARC ABI v5 `fw_v1.7` ("ARC Turbo" WaveLoop + Even/Odd 2-MME + 27.8 MiB SRAM promote) |
| **Penalized Sampling** | Host full-vocab logit readback | **On-card 24-TPC CoW penalty masking** (`device_penalty_mask=on`, `2.30x` at `B=8`, `2.85x` at `B=16`) |
| **Multi-Card Collectives** | HCCL / host-synchronized hops | **Direct RoCEv2 (`900 Gbps/card`, `>= 64 KiB`)**, deterministic fixed-order FP32 reduce, `compute1` ARC doorbell |
| **HTTP Control Plane** | Python asyncio / uvicorn | **Rust (Axum/Tokio)** OpenAI & Anthropic SSE (`0` clippy warnings) + radix prefix cache + DP4 router |
| **Fidelity & Onboarding** | Ad-hoc prompt checks & manual forks | **`banz_fidelity_eval.py` (coding AST, math, JSON, tools, 4K-64K NIAH)** + rename-invariant `banz_forge.py` (**112 ELFs**, auto `fw_v1.7` + eFuse binning) |

---

## Verified Intel Gaudi 2 Silicon Benchmarks

Measured directly on real Intel Gaudi 2 silicon (`96 GiB HBM2E/card`, `2.45 TB/s` peak HBM2E bandwidth, `0/8` uncorrected volatile ECC).

### 1. Served Context & Live Champion Silicon Summary

| Capability / Model | Topology / Target | Verified Live Silicon Result |
| :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash (EP4 Champion)** | 4x Intel Gaudi 2 (EP4) | **`156.7 tok/s`** 1U exact code, **`143.8 tok/s`** 1U exact math, **`357.5 tok/s`** 8U coherent, **`3,736.6 tok/s`** 8K cold prefill, **`109K+`** recall PASS, **`12.79 GiB/card`** free HBM, **Vision Turn-1/Turn-2 PASS** |
| **Qwen4-35B-A3B (DP4 Champion)** | 1x Intel Gaudi 2/worker (DP4) | **`357.3 tok/s`** greedy math, **`305.9 tok/s`** sampled math, **`256.5 tok/s`** sampled code, **`524K`** served context, **Vision PASS**, self-healing DP4 router (`5s` failover) |
| **GLM-5.3-Flash (FP8) Served Context** | 4x Intel Gaudi 2 (TP4) | **`256K` served context** (`6/6` verbatim 32K/64K NIAH, `12/12` localization 4K-64K + `8/8` Suite A) |
| **Zero-Firmware Wave MME (42L GLM Shapes)** | Gaudi 2 MME + HBM2E | **`2,248.7 GB/s` (`91.8%` Gaudi 2 HBM2E roof)** |
| **Volatile Custom MME ARC ABI v5 (`fw_v1.7` "ARC Turbo")** | `4,092 B` user-space ARC | **Cached CQ4 CI + O(1) pow2 stride + WaveLoop + Even/Odd 2-MME**, `51/51` SIM, `209/209` verifier, `100%` bit-exact, **`0/8` ECC** |
| **Native 182-Dword MME Compiler & TPC ELFs** | CPU + Gaudi 2 Silicon | **`16/16` embedded golden shapes** (7 geometries, `0` `[SKIP]`), LUT-free ELFs (`meta4=0x00`, `rodata=0`, `0` spills incl. 5 FP4 MLA KV kernels) |

### 2. Live Champion Benchmarks (DeepSeek-V4.1-Flash EP4, Qwen4-35B-A3B DP4, GLM-5.3-Flash TP4)

#### DeepSeek-V4.1-Flash (4x Intel Gaudi 2 EP4, `CORE_PLUS_SINKHORN` + `1-Chain In-Chain RoCE AR v3` + Dynamic Paged KV Pool)

| Workload | Mode / Configuration | Verified Live Silicon Result | Notes |
| :--- | :--- | :--- | :--- |
| **1-User Exact Code** | Live EP4 (`MME_IDX=0`, `EPLB=0`) | **`156.7 tok/s`** | `1-Chain In-Chain RoCE AR v3` + `CORE_PLUS_SINKHORN` |
| **1-User Exact Math** | Live EP4 (`MME_IDX=0`, `EPLB=0`) | **`143.8 tok/s`** | Bit-exact decode, 50 MHz hardware profiler |
| **8-User Concurrent Decode** | Live EP4 multi-user serving | **`357.5 tok/s`** | Coherent 8-user aggregate throughput |
| **8K Cold Prefill** | Live EP4 cold unseen prompt | **`3,736.6 tok/s`** | Dynamic Paged KV Pool (`2.34 GiB/card` sizing fix) |
| **Long-Context Recall & Memory** | Live EP4 serving | **`109K+` recall PASS** | **`12.79 GiB/card` free HBM**; optional FP4 MLA KV + 64 GiB host-RAM KV offload (`0`-spill kernels, default off) |
| **Multimodal Vision** | Live EP4 multi-turn Vision | **Turn-1 / Turn-2 PASS** | Fixed multi-turn Vision state + image handling |

#### Qwen4-35B-A3B (1x Intel Gaudi 2 TP1 / DP4, FP8, `524K` Context, W4C+W4D Fused Spec + Self-Healing DP4 Router)

| Concurrency | Mode | Verified Silicon Throughput | Latency / Notes |
| :--- | :--- | :--- | :--- |
| **`B=1` Live Fused Spec (W4C+W4D)** | Greedy math / Sampled math / Sampled code | **`357.3 tok/s`** greedy math / **`305.9 tok/s`** sampled math / **`256.5 tok/s`** sampled code | Any-slot + long-ctx fused spec, Top-64 + `0`-spill Top-16 drafter, **`524K`** ctx, **Vision PASS** |
| **`B=1` (Bare `K=0`)** | Fused TPC PR-MoE + Split-K=2 | **`142.9 tok/s`** (`6.998 ms/tok`) | Single-stream non-spec decode; fail-closed `v5-slim` guard |
| **`B=8`** | Concurrent decode (bare / live HTTP) | **`655.3 tok/s`** bare (`12.21 ms`) / **`492.1-515.0 tok/s`** live HTTP/card | On-card 24-TPC CoW penalty masking (`2.30x` vs host penalty) |
| **`B=16`** | Concurrent decode (bare / live HTTP) | **`925.5 tok/s`** bare (`17.29 ms`) / **`635.5-637.7 tok/s`** live HTTP/card | `fw_v1.7` ARC Turbo + WaveLoop + PreQuant (`DP4` self-healing router) |
| **`B=32`** | Peak single-card decode (bare) | **`1,342.8 tok/s`** (`23.83 ms/step`, **`+59.0%`** vs `fw_v1.3`) | `fw_v1.7` Even/Odd 2-MME + WaveLoop on 1x Gaudi 2 |

#### GLM-5.3-Flash (4x Intel Gaudi 2 TP4, FP8, `256K` Context, Wave-29 `v1.8` + `fw_v1.7` + Direct RoCEv2)

| Concurrency | Mode / Context | Verified Silicon Throughput | Latency / Notes |
| :--- | :--- | :--- | :--- |
| **`B=1` (Bare `K=0`)** | TP4 + Direct RoCEv2 + `fw_v1.7` | **`81.8 tok/s`** (`12.22 ms/step`, `comp=10.48 ms`, `ar=1.66 ms`) | `100%` TP4 deterministic, `0/8` ECC |
| **`C=1` (Live HTTP + DFlash2)** | `high` thinking + DFlash2 | **`237.8 tok/s`** JSON / **`204.0 tok/s`** Code answer | `118-127 ms` TTFT on live `:18275` serving |
| **`C=8 / C=12` (Live HTTP)** | Concurrent live HTTP (`high`) | **`443.4 tok/s`** (`C=8`, `+52.6%`) / **`525.8 tok/s`** (`C=12`, `+85.1%`) | Direct RoCEv2 (`>= 64 KiB`) + `fw_v1.7` |
| **`B=16` (`P=64` Bare)** | `fw_v1.7` WaveLoop + 27.8 MiB SRAM | **`562.7 tok/s`** (`28.44 ms/step`, `comp=24.88 ms`) | Zero HBM compact_v5 spill (`BANZ_OP9_DEQ_SRAM_PROMOTE=1`) |
| **`B=32` (`P=64` Bare)** | `fw_v1.7` + Wave-29 `v1.8` | **`796.1 tok/s`** (`40.20 ms/step`, `comp=36.28 ms`, `host=0.06 ms`) | All-time TP4 throughput record (`0/8` ECC, bit-exact) |
| **`B=16` (`P=4096` / `P=8192` Sparse)** | Zero-Sync Chain + 4-Tok SplitKV (`v1.9`) | **`212.4 tok/s`** at 4K (**`75.3 ms/step`**, **`10.1x`** vs `v1.7`) / **`195.8 tok/s`** at 8K (**`81.7 ms/step`**, **`9.60x`** vs `v1.7`) | `host=3.86 ms`, `bars=214` (`-539..-801` bars), `BANZ_GLM_SKV_SPLITS_B16=3`, `100%` bit-exact |

### 3. Context Length & Cold Unseen Prefill (`4K`, `11.6K`, `16.4-16.7K`, `27.1K`, `32.2K`, `63.4K`/`64K`)

#### GLM-5.3-Flash TP4 Cold Unseen Prefill (`dsa_ecb_ptr_swap=on`, Default)

| Prompt Length | TTFT / Elapsed | Prefill Throughput | Gain vs Baseline | Parity / Fidelity |
| :--- | :--- | :--- | :--- | :--- |
| **`11.6K`** | **`8.71s`** | **`1,338 tok/s`** | **`+6.0%`** | `4/4` bit-exact |
| **`16.4-16.7K`** | **`13.52-13.99s`** | **`1,193-1,213 tok/s`** | **`+13.4%`** | `4/4` bit-exact |
| **`27.1K`** | **`27.17s`** | **`998 tok/s`** | - | `4/4` bit-exact |
| **`32.2K`** | **`35.00s`** | **`919 tok/s`** | **`+13.0%`** | `4/4` bit-exact; verbatim 32K NIAH PASS |
| **`63.4K`** | - | **`605-608 tok/s`** | **`+10.1%`** | `4/4` bit-exact; **`6/6`** verbatim 32K & 64K NIAH (`12/12` localization 4K-64K) |

#### Honest End-to-End FP8 Fidelity (`tools/banz_fidelity_eval.py`: Coding AST, Math, JSON, Tools, 4K/16K/32K/64K NIAH)

| Model & Configuration | Suite A (Code/Math/JSON/Tools) | Suite B (4K / 16K / 32K / 64K NIAH) | Total / Runtime |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B TP1 (Default)** | **`8/8 (100.0%)`** | **`12/12 (100.0%)`** exact (`3.6K` to `56.2K` prompt tokens) | **`20/20 (100.0%)`** in `200.6s`, `0` errors, `0/8` ECC |
| **Qwen4-35B-A3B TP1 (`per_nblk128` + `fw_v1.2a`)** | **`8/8 (100.0%)`** | **`12/12 (100.0%)`** exact (`3.6K` to `56.2K` prompt tokens) | **`20/20 (100.0%)`** in **`152.9s`** (`154.1s` single-pass = **`1.31x`** faster) |
| **GLM-5.3-Flash TP4** | **`8/8 (100.0%)`** (`7.40s` on `fw_v1.2a`) | **`6/6 (100.0%)`** verbatim 32K & 64K NIAH (**`12/12`** localization 4K-64K) | **`100.0%` PASS**, `0` errors, `0/8` ECC |

See [BENCHMARKS.md](./BENCHMARKS.md) for the complete methodology and reproduction commands.

---

## Everything Included to Run Models End-to-End

1. **Custom Gaudi 2 Graph Compiler (`engine/`):**
   - Single-CCB `PreparedChain` (`256 B` CCB, `outer_bar=1`, `fences=0`) with `ChainOpKind::kWaveMmeOp9`, `13/13` CPU CTest suites, `447/447` Wave MME checks, and `372,389/372,389` device penalty checks.
   - Clean-Room Native 182-dword MME Descriptor Compiler (`16/16` embedded golden shapes across all 7 geometries, zero `libSynapse.so`).
   - Direct RoCEv2 Scale-Up Collective Engine (`900 Gbps/card`, deterministic fixed-order FP32 reduce, `compute1` ARC LBW doorbell).
   - Environment-driven module isolation (`BANZ_ALLOWED_MODULES` / `BANZ_DENIED_MODULES`) in `engine/src/hw_direct_scal.cpp`.

2. **113 LUT-Free Gaudi 2 TPC-C Kernels (`kernels/` + `tpc_kernels/`):**
   - Strictly `meta4=0x00`, `.rodata=0`, `0` VRF spills, `0` SFU LUT instructions, `.text < 64 KiB` across all `113/113` ELFs (`106` in `kernels/src/` + `7` in `tpc_kernels/`).
   - Includes `banz_apply_penalties_bf16` (on-card CoW penalty masking), `banz_moe_gu_scale_swiglu_f8_bf16` & `banz_moe_dn_scale_scatter_bf16` (fused MoE scale+SwiGLU / scale+scatter-add with half-wave support), `banz_splitkv_int4_attn_bf16` (direct-register 2-token interleaved SplitKV-INT4), `banz_glm53_dsa_union_gather_f8` (24-TPC sharded DSA union compaction), `banz_topk64_bf16`, `banz_patch_mme_ecb`, `100%` 0-ULP MXFP4->SRAM unpack, Lightning Attention, FlashAttention MME prefill, KDA, GDN, MLA, DSA, mHC, Causal Conv1D, Engram, and INT4/FP8 KV kernels.

3. **C++20 Model Runners (`tools/`):**
   - **Spec-Driven Unified Runner (`tools/banz_unified_runner.cpp`):** Runs models directly from JSON specs (`models/*.json`) with `wave_mme_arc_op9` (`fw_v1.7` ABI v5, fail-closed opt-in) and 112-ELF attachment.
   - **Qwen4 TP1 / DP4 / TP2 Runners (`tools/banz_qwen4_runner.cpp`, `tools/banz_qwen4_tp_runner.cpp`):** GDN + Attention hybrid (`131K` served context) with DFlash2 speculative decode (`K=8` / `K=12` / `auto`), on-card penalty masking, hybrid `BANZ_OP9_MIN_BATCH=16` + fail-closed `v5-slim` guard, automatic eFuse slow-TPC binning, and single-CCB ARC `fw_v1.7`.
   - **GLM-5.3-Flash TP4 Runner (`tools/banz_glm53_runner.cpp`):** Full TP4 Direct RoCEv2 (`>= 64 KiB`, `256K` served context) + `BANZ_GLM_BATCH_DSA_DECODE=1` batched cached 4K/8K sparse DSA decode (`3.70x-4.95x`) + `dsa_ecb_ptr_swap=on` + `device_penalty_mask=on` + `fw_v1.7` ARC Turbo WaveLoop + 27.8 MiB SRAM promote.

4. **Production Rust OpenAI & Anthropic HTTP/SSE Server (`server/`):**
   - Drop-in `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (Anthropic), `/v1/models`, `/health`, and Prometheus `/metrics` (`475/475` workspace tests, `0` clippy warnings under `-D warnings`).
   - Radix Prefix Cache (`server/src/radix_prefix.rs`) + Tiered Host RAM KV Offload (`--host-kv-gib`, `server/src/host_kv_offload.rs`), structured outputs, multi-family tool parsing, auth, and supervisor recovery.

5. **Fidelity Evaluation, Onboarding, Routing & Observability (`tools/`):**
   - **`tools/banz_fidelity_eval.py`:** Honest end-to-end FP8 fidelity suite testing AST-sandboxed coding tasks, exact math, JSON schema adherence, multi-turn tool calls, and 4K/16K/32K/64K Needle-in-a-Haystack (NIAH) retrieval.
   - **`tools/banz_forge.py` & `tools/banz_pack.py`:** Zero-dependency rename-invariant checkpoint inspector, 112-ELF catalog planner, auto-lever selector (auto-mounts `fw_v1.7` + WaveLoop + Even/Odd 2-MME + RoCEv2 + batched sparse DSA + eFuse binning + proven no-go locks), and `.bnzw` shard packer.
   - **`tools/banz_synth_model_lab.py`, `tools/banz_dp4_router.py`, `tools/banz_vuart_watch.py`:** Synthetic frontier architecture validation, prefix-sticky DP4 HTTP/SSE routing, and read-only VUART hardware monitoring.

---

## Quickstart

See [QUICKSTART.md](./QUICKSTART.md) for the complete fresh-machine setup, 85-ELF compilation, weight packing, server launch, and fidelity verification guide.

```bash
# 1. Build compiler + all 13 CPU CTest suites (capped at 8 threads)
cmake -S . -B build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux-x86_64 -j 8
ctest --test-dir build/linux-x86_64 --output-on-failure

# 2. Build and test the Rust OpenAI/Anthropic HTTP/SSE server (475 tests, 0 clippy warnings)
cd server && cargo build --release --jobs 8 && cargo test --workspace --jobs 8 && cd ..

# 3. Inspect & pack a HuggingFace checkpoint
python3 tools/banz_forge.py inspect /data/models/My-Model --out models/my_model.json
python3 tools/banz_pack.py --model /data/models/My-Model --spec models/my_model.json \
  --tp 1 --pack --out /data/packs/my_model_tp1 --jobs 8

# 4. Launch the OpenAI/Anthropic server (select target cards via BANZ_ALLOWED_MODULES)
export BANZ_ALLOWED_MODULES="0"
./server/target/release/banz-f1-server \
  --listen 0.0.0.0:8000 \
  --model-spec models/my_model.json \
  --radix-prefix-max-mib 32768
```

---

## Documentation Index

- [QUICKSTART.md](./QUICKSTART.md) - Fresh Gaudi 2 machine setup, 85-ELF build, `banz_forge.py` packing, server launch, and `banz_fidelity_eval.py` verification
- [BENCHMARKS.md](./BENCHMARKS.md) - Full silicon-verified context-length, concurrency-scaling, roofline, and honest FP8 fidelity report
- [ARCHITECTURE.md](./ARCHITECTURE.md) - Full-stack system design from Rust HTTP/SSE server down to Gaudi 2 QMAN/MME/ARC/TPC/RoCE hardware
- [CHANGELOG.md](./CHANGELOG.md) - Versioned release history (`v1.1.0`, `v1.0.0`)
- [SECURITY.md](./SECURITY.md) - Vulnerability reporting policy
- [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) - Commercial dual-licensing terms

---

## Licensing

`banz-f1-engine` is dual-licensed under the **GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)** (see [LICENSE](./LICENSE)) and a **Commercial License** (see [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md)). Third-party permissive components retain their original Apache-2.0 / MIT terms (see [NOTICE](./NOTICE)).
