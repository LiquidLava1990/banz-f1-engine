# Banz F1 Engine

[![CI](https://github.com/LiquidLava1990/banz-f1-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/LiquidLava1990/banz-f1-engine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LiquidLava1990/banz-f1-engine?display_name=tag)](https://github.com/LiquidLava1990/banz-f1-engine/releases/tag/v1.1.0)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](./COMMERCIAL_LICENSE.md)
[![Hardware: Intel Gaudi 2](https://img.shields.io/badge/Hardware-Intel%20Gaudi%202-0071C5.svg)](#verified-intel-gaudi-2-silicon-benchmarks)

**Bare-metal LLM inference engine for Intel Gaudi 2. Zero PyTorch. Zero vLLM. Zero SynapseAI.**

Banz F1 replaces the entire Python/PyTorch/SynapseAI serving stack with a vertically integrated C++20 single-CCB compiler, 85 LUT-free Gaudi 2 TPC-C kernels, volatile user-space custom MME Engine ARC ABI v4 (`fw_v1.2a`), direct 900 Gbps/card RoCEv2 collectives, DFlash2 speculative decoding, on-card CoW penalty masking, and a Rust OpenAI & Anthropic HTTP/SSE server. It delivers up to **`345.9 tok/s` (`K=8`) / `490.3 tok/s` (`K=12` lossless peak) solo** and **`633.1 tok/s` decode (`394.1 tok/s` wall) at `B=16`** on 1x Intel Gaudi 2 (`131K` served context), plus **`+46.6%` (`256.9` vs `175.2` agg tok/s) at `C=12`** on 4x Intel Gaudi 2 TP4 (`256K` served context), with **`20/20 (100.0%)`** honest FP8 fidelity verified end-to-end.

> Looking only for the standalone graph compiler, native MME descriptor codegen, 85 TPC-C kernels, and RoCEv2 collective runtime? See **[banz-gaudi-compiler](https://github.com/LiquidLava1990/banz-gaudi-compiler)**.

### Why Banz F1 vs Traditional Gaudi 2 Stacks

| Dimension | PyTorch + vLLM + SynapseAI | **Banz F1 Engine (Bare-Metal)** |
| :--- | :--- | :--- |
| **Runtime Dependencies** | PyTorch, Python GIL, `libSynapse.so` | **Zero PyTorch, zero vLLM, zero `synLaunch`** |
| **Step Dispatch Overhead** | `5-15 ms/step` + graph-cache stalls | **Single-CCB `PreparedChain`** (`256 B` CCB, `outer_bar=1`, `fences=0`, `< 0.05 ms/step`) |
| **Dynamic Sparse MoE** | Host sync or TPC fallback | **Wave MME (`2,248.7 GB/s` = `91.8%` HBM roof)** + opt-in volatile ARC `fw_v1.2a` (`+46.6%` at TP4 `C=12`) |
| **Penalized Sampling** | Host full-vocab logit readback | **On-card 24-TPC CoW penalty masking** (`device_penalty_mask=on`, `2.30x` at `B=8`, `2.85x` at `B=16`) |
| **Multi-Card Collectives** | HCCL / host-synchronized hops | **Direct RoCEv2 (`900 Gbps/card`)**, deterministic fixed-order FP32 reduce, `compute1` ARC doorbell |
| **HTTP Control Plane** | Python asyncio / uvicorn | **Rust (Axum/Tokio)** OpenAI & Anthropic SSE (`475/475` tests, `0` clippy warnings) + radix prefix cache |
| **Fidelity & Onboarding** | Ad-hoc prompt checks & manual forks | **`banz_fidelity_eval.py` (coding AST, math, JSON, tools, 4K-64K NIAH)** + `banz_forge.py` (85 ELFs) |

---

## Verified Intel Gaudi 2 Silicon Benchmarks

Measured directly on real Intel Gaudi 2 silicon (`96 GiB HBM2E/card`, `2.45 TB/s` peak HBM2E bandwidth, `0/8` uncorrected volatile ECC).

### 1. Served Context & Bare-Metal Silicon Roofline Summary

| Capability / Model | Topology / Target | Verified Silicon Result |
| :--- | :--- | :--- |
| **Qwen4-35B-A3B (FP8) Served Context** | 1x Intel Gaudi 2 (TP1) | **`131K` served context** (`12/12` exact NIAH 4K-64K + `8/8` Suite A = **`20/20` PASS**) |
| **GLM-5.3-Flash (FP8) Served Context** | 4x Intel Gaudi 2 (TP4) | **`256K` served context** (`6/6` verbatim 32K/64K NIAH, `12/12` localization 4K-64K + `8/8` Suite A) |
| **Zero-Firmware Wave MME (42L GLM Shapes)** | Gaudi 2 MME + HBM2E | **`2,248.7 GB/s` (`91.8%` Gaudi 2 HBM2E roof)** |
| **Volatile Custom MME ARC ABI v4 (`fw_v1.2a`)** | `~11 KB` user-space ARC | **`10,485,760/10,485,760` (`10.49M/10.49M`) bit-exact** (`TELEM=0`), **`1,576 GB/s`** DFlash2 `T=8 U=64`, **`0/8` ECC** |
| **Native 182-Dword MME Compiler & TPC ELFs** | CPU + Gaudi 2 Silicon | **`16/16` embedded golden shapes** (7 geometries, `0` `[SKIP]`), **`85/85` LUT-free ELFs** (`meta4=0x00`, `rodata=0`) |

### 2. Concurrency Scaling (`B=1/C=1`, `C=4`, `B=8/C=8`, `C=12`, `B=16`)

#### Qwen4-35B-A3B (1x Intel Gaudi 2 TP1, FP8, `131K` Context)

| Concurrency | Mode | Unpenalized Throughput | Penalized (`device_penalty_mask=on`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`B=1` (Bare `K=0`)** | Fused TPC PR-MoE / `fw_v1.2a` | **`118.0 tok/s`** (`8.48 ms/tok`) / **`111.0 tok/s`** (`fw_v1.2a`) | - | Single-stream non-spec decode |
| **`B=1` (DFlash2 `K=8`)** | Speculative default | **`345.9 tok/s`** (`2.89 ms/tok`, `AL=6.29`) | - | Default speculative decode |
| **`B=1` (DFlash2 `K=12`)** | Speculative peak (structured) | **`490.3 tok/s`** (`+22.7%`, `AL=11.04`, `60/60` lossless) | - | Opt-in `auto 8<->12` delivers `+3.3%` mean |
| **`B=8`** | Concurrent decode | **`474.9 dec / 310.7 wall tok/s`** | **`439.4 dec / 296.9 wall tok/s`** (**`2.30x`** vs host penalty) | On-card 24-TPC CoW penalty masking |
| **`B=16`** | Concurrent decode | **`633.1 dec / 394.1 wall tok/s`** | **`555.1 dec / 362.5-364.4 wall tok/s`** (**`2.85x`** vs host penalty) | **`98.6-99.1%`** wall recovery vs unpenalized |

#### GLM-5.3-Flash (4x Intel Gaudi 2 TP4, FP8, `256K` Context)

| Concurrency | Production Default | Opt-In `wave_mme_arc_op9=on` (`fw_v1.2a` + 2 Fused TPC ELFs + SRAM) | Penalized Non-Spec (`device_penalty_mask=on`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`B=1 / C=1`** | **`104.9 wall / 117.1 gen tok/s`** mean (DFlash2; **`184.6 tok/s`** math) | **`-36.9%` `B=1` TTFT** | **`53.1 tok/s`** (`+14.3% to +17.7%` band) | `100%` TP4 deterministic |
| **`C=4`** | `114.9 agg tok/s` | **`146.5 agg tok/s` (`+27.5%`)** | - | `0` extra weight HBM |
| **`C=8`** | `163.7 agg tok/s` | **`237.9 agg tok/s` (`+45.4%`)** | **`190.3 tok/s`** (`+14.3% to +17.7%` band) | `-84` ops/step via 2 fused MoE ELFs |
| **`C=12`** | `175.2 agg tok/s` | **`256.9 agg tok/s` (`+46.6%`)** | **`206.0 tok/s`** (`+14.3% to +17.7%` band, `90%` recovery) | `8/8 (100.0%)` Suite A fidelity in `7.40s`; bit-exact `>8192` fallback |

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

2. **85 LUT-Free Gaudi 2 TPC-C Kernels (`kernels/` + `tpc_kernels/`):**
   - Strictly `meta4=0x00`, `.rodata=0`, `0` VRF spills, `0` SFU LUT instructions, `.text < 64 KiB` across all `85/85` ELFs.
   - Includes `banz_apply_penalties_bf16` (on-card CoW penalty masking), `banz_moe_gu_scale_swiglu_f8_bf16` & `banz_moe_dn_scale_scatter_bf16` (fused MoE scale+SwiGLU / scale+scatter-add), `banz_topk64_bf16`, `banz_patch_mme_ecb`, `100%` 0-ULP MXFP4->SRAM unpack, Lightning Attention, FlashAttention MME prefill, KDA, GDN, MLA, DSA, mHC, Causal Conv1D, Engram, and INT4/FP8 KV kernels.

3. **C++20 Model Runners (`tools/`):**
   - **Spec-Driven Unified Runner (`tools/banz_unified_runner.cpp`):** Runs models directly from JSON specs (`models/*.json`) with `wave_mme_arc_op9` (`fw_v1.2a` ABI v4, fail-closed opt-in) and 85-ELF attachment.
   - **Qwen4 TP1 / DP4 / TP2 Runners (`tools/banz_qwen4_runner.cpp`, `tools/banz_qwen4_tp_runner.cpp`):** GDN + Attention hybrid (`131K` served context) with DFlash2 speculative decode (`K=8` / `K=12` / `auto 8<->12`), on-card penalty masking, and single-CCB ARC `fw_v1.2a`.
   - **GLM-5.3-Flash TP4 Runner (`tools/banz_glm53_runner.cpp`):** Full TP4 RoCEv2 (`256K` served context) + `dsa_ecb_ptr_swap=on` cold prefill + `device_penalty_mask=on` + opt-in `wave_mme_arc_op9=on`.

4. **Production Rust OpenAI & Anthropic HTTP/SSE Server (`server/`):**
   - Drop-in `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (Anthropic), `/v1/models`, `/health`, and Prometheus `/metrics` (`475/475` workspace tests, `0` clippy warnings under `-D warnings`).
   - Radix Prefix Cache (`server/src/radix_prefix.rs`) + Tiered Host RAM KV Offload (`--host-kv-gib`, `server/src/host_kv_offload.rs`), structured outputs, multi-family tool parsing, auth, and supervisor recovery.

5. **Fidelity Evaluation, Onboarding, Routing & Observability (`tools/`):**
   - **`tools/banz_fidelity_eval.py`:** Honest end-to-end FP8 fidelity suite testing AST-sandboxed coding tasks, exact math, JSON schema adherence, multi-turn tool calls, and 4K/16K/32K/64K Needle-in-a-Haystack (NIAH) retrieval.
   - **`tools/banz_forge.py` & `tools/banz_pack.py`:** Zero-dependency checkpoint inspector, 85-ELF catalog planner, lever selector, and `.bnzw` shard packer.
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
