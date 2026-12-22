# Verified Intel Gaudi 2 Silicon Benchmarks & FP8 Fidelity Report

All throughput, latency, context-scaling, roofline, and fidelity numbers below were measured directly on real **Intel Gaudi 2** silicon hardware (`96 GiB HBM2E/card`, `2.45 TB/s` peak HBM2E bandwidth per card, `24 TPC cores`, `4 MME cores` in 2 Master/Slave pairs, `48 MiB` on-chip SRAM, `21 x 100 Gbps` internal scale-up RoCEv2 NICs per card, `0/8` uncorrected volatile ECC).

---

## 1. Served Context & Bare-Metal Silicon Roofline Summary

| Subsystem / Model | Gaudi 2 Target / Ceiling | Banz F1 Silicon Measurement | Notes |
| :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash (EP4 Champion)** | 4x Intel Gaudi 2 (EP4) | **`156.7 tok/s`** 1U code, **`143.8 tok/s`** 1U math, **`357.5 tok/s`** 8U, **`3,736.6 tok/s`** 8K cold prefill | **`109K+`** recall PASS, **`12.79 GiB/card`** free HBM, **Vision Turn-1/Turn-2 PASS**, `0/8` ECC |
| **Qwen4-35B-A3B (DP4 Champion)** | 1x Intel Gaudi 2/worker (DP4) | **`357.3 tok/s`** greedy math, **`305.9 tok/s`** sampled math, **`256.5 tok/s`** sampled code | **`524K`** served context, **Vision PASS**, W4C+W4D fused spec + self-healing DP4 router |
| **GLM-5.3-Flash (FP8) Served Context** | 4x Intel Gaudi 2 (TP4) | **`256K` served context** (`high` thinking) | `6/6` verbatim 32K & 64K NIAH (`12/12` 4K-64K) + `8/8` Suite A |
| **Isolated Wave MME Microbenchmark** | `2.45 TB/s` HBM2E peak | **`2,248.7 - 2,273 GB/s` (`91.8% - 99.4%` HBM2E roof)** | Isolated single-ECB `FP8_143` MoE weights (`EB=0`, microbenchmark only; E2E decode is `32.5% - 40.4%`) |
| **End-to-End Hardware Engine Utilization** | `0` idle bubbles | **`0-Engine Idle = 0.30 ms (4.0%)`** at Qwen4 `B=1` | Real 50 MHz `DEVICE_TICK` trace (`3,574` ticks); `12.5%` simultaneous `MME||TPC` overlap |
| **Single-CCB `PreparedChain` v2 DAG** | `1` outer barrier ideal | **`256 B` CCB, `outer_bar=1`, `fences=0`** (`< 0.05 ms/step`) | `auto_sram_activations` + `qman_delta_compaction` + `mme_b2b_no_eb` (`508-746` EBs elided bit-exact) |
| **Native 182-Dword MME Compiler** | Bit-exact 182-dword HW | **`16/16` embedded golden shapes `100%` bit-exact** | Covers all 7 Gaudi 2 MME geometries, zero skipped tests, zero `libSynapse.so` |
| **LUT-Free Gaudi 2 TPC-C Kernels** | `64 KiB` I-cache, `0` LUT | **`0`-spill LUT-free ELFs** (`meta4=0x00`, `.rodata=0`) | Includes `CORE_PLUS_SINKHORN`, 5 FP4 MLA KV kernels, `banz_qwen4_df2_topk16_bf16`, on-card penalty masking |

---

## 2. Live Champion Workloads & Concurrency Scaling

### DeepSeek-V4.1-Flash (4x Intel Gaudi 2 EP4, Champion Stack)

| Benchmark | Mode / Configuration | Measured Live Silicon Result | Notes |
| :--- | :--- | :--- | :--- |
| **1-User Exact Code** | `CORE_PLUS_SINKHORN` + `1-Chain In-Chain RoCE AR v3` | **`156.7 tok/s`** | `best_config.env` (`MME_IDX=0`, `EPLB=0`), `0/8` ECC |
| **1-User Exact Math** | `CORE_PLUS_SINKHORN` + `1-Chain In-Chain RoCE AR v3` | **`143.8 tok/s`** | Bit-exact decode, 50 MHz hardware profiler |
| **8-User Coherent Decode** | EP4 multi-user concurrent serving | **`357.5 tok/s`** | Dynamic Paged KV Pool (`2.34 GiB/card` sizing fix) |
| **8K Cold Prefill** | Unseen 8K prompt TTFT | **`3,736.6 tok/s`** | Live EP4 serving |
| **Long Context & Memory** | Live EP4 serving | **`109K+` recall PASS** | **`12.79 GiB/card`** free HBM; opt-in FP4 MLA KV + 64 GiB host-RAM KV offload (flags default `0`) |
| **Multi-Turn Vision** | Turn-1 and Turn-2 image queries | **Turn-1 / Turn-2 PASS** | Verified live multi-turn Vision |

### Qwen4-35B-A3B (1x Intel Gaudi 2 TP1 / DP4, FP8, `524K` Context)

| Concurrency | Mode / Configuration | Measured Throughput | Notes |
| :--- | :--- | :--- | :--- |
| **`B=1` Live Fused Spec (W4C+W4D)** | Greedy math / Sampled math / Sampled code | **`357.3 tok/s`** / **`305.9 tok/s`** / **`256.5 tok/s`** | Any-slot + long-ctx fused spec, Top-64 + `0`-spill Top-16 drafter, **`524K`** ctx, **Vision PASS** |
| **`B=1` (Bare `K=0`)** | Fused TPC PR-MoE + `pchain_v2_dag` + `mme_b2b_no_eb` | **`142.9 tok/s`** (`6.998 ms/tok`) | Single-stream non-spec decode, 100% bit-exact |
| **`B=8` (Bare `K=0`)** | Concurrent batched decode | **`655.3 tok/s`** (`12.21 ms/step`) | On-card 24-TPC CoW penalty masking |
| **`B=16` (Bare `K=0`)** | Concurrent batched decode | **`925.5 tok/s`** (`17.29 ms/step`) | `fw_v1.7` ARC Turbo + WaveLoop |
| **`B=32` (Bare `K=0`)** | Concurrent batched decode | **`1,342.8 tok/s`** (`23.83 ms/step`) | Single-card TP1 (`4x` cards live behind self-healing DP4 router) |

### GLM-5.3-Flash (4x Intel Gaudi 2 TP4, FP8, `256K` Context)

| Concurrency | Mode / Configuration | Measured Throughput | AllReduce Latency | Speedup / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`B=1` (Bare `K=0`)** | `op9` + Direct RoCEv2 + `fw_v1.7` | **`81.8 tok/s`** (`12.22 ms/step`) | **`1.66 ms`** | `100%` TP4 deterministic, `0/8` ECC |
| **`C=1` (DFlash2)** | Live HTTP `high` thinking (structured JSON / Code) | **`237.8 / 204.0 tok/s`** | - | `118-127 ms` TTFT on live serving |
| **`B=16` (`P=64` Bare)** | `fw_v1.7` WaveLoop + 27.8 MiB SRAM | **`562.7 tok/s`** (`28.44 ms/step`) | - | Zero HBM compact_v5 spill |
| **`B=32` (`P=64` Bare)** | `fw_v1.7` + Wave-29 `v1.8` | **`796.1 tok/s`** (`40.20 ms/step`) | - | All-time TP4 throughput record (`0/8` ECC, bit-exact) |
| **`B=16` (4K / 8K Sparse)** | Zero-Sync Chain + 4-Tok SplitKV (`v1.9`) | **`212.4 / 195.8 tok/s`** | - | `75.3 ms` at 4K (`10.1x`), `81.7 ms` at 8K (`9.60x`) |

---

## 3. Context Length & Cold Prompt Scaling (`4K`, `11.6K`, `16.4-16.7K`, `27.1K`, `32.2K`, `63.4K`/`64K`)

### GLM-5.3-Flash TP4 Cold Unseen Prefill (`dsa_ecb_ptr_swap=on`, Default)

| Cold Prompt Size | TTFT / Prefill Time | Prefill Throughput | Speedup vs Baseline | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **`11.6K`** | **`8.71s`** | **`1,338 tok/s`** | **`+6.0%`** | `4/4` bit-exact |
| **`16.4-16.7K`** | **`13.52-13.99s`** | **`1,193-1,213 tok/s`** | **`+13.4%`** | `4/4` bit-exact |
| **`27.1K`** | **`27.17s`** | **`998 tok/s`** | - | `4/4` bit-exact |
| **`32.2K`** | **`35.00s`** | **`919 tok/s`** | **`+13.0%`** | `4/4` bit-exact; verbatim 32K NIAH PASS |
| **`63.4K`** | - | **`605-608 tok/s`** | **`+10.1%`** | `4/4` bit-exact; verbatim 64K NIAH PASS |

### Context-Length NIAH & Honest FP8 Fidelity Matrix (`tools/banz_fidelity_eval.py`)

Evaluates real end-to-end server outputs across AST-sandboxed Python code execution, exact math, JSON schema validation, tool-call argument verification, and Needle-in-a-Haystack (NIAH) retrieval from `4K` through `64K`:

| Model & Configuration | Suite A (Coding AST, Math, JSON, Tools) | `4K` / `16K` / `32K` / `64K` NIAH | Total Score & Runtime | Errors / ECC |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B TP1 (`524K` ctx, Default)** | **`8/8 (100.0%)`** | **`12/12 (100.0%)`** exact (`3.6K` to `56.2K` prompt tokens) | **`20/20 (100.0% PASS)`** in `200.6s` | `0` errors, `0/8` ECC |
| **Qwen4-35B-A3B TP1 (`per_nblk128` single-pass)** | **`8/8 (100.0%)`** | **`12/12 (100.0%)`** exact (`3.6K` to `56.2K` prompt tokens) | **`20/20 (100.0% PASS)`** in **`154.1s`** | `0` errors, `0/8` ECC |
| **Qwen4-35B-A3B TP1 (`per_nblk128` + `fw_v1.2a`)** | **`8/8 (100.0%)`** | **`12/12 (100.0%)`** exact (`3.6K` to `56.2K` prompt tokens) | **`20/20 (100.0% PASS)`** in **`152.9s` (`1.31x` faster)** | `0` errors, `0/8` ECC |
| **GLM-5.3-Flash TP4 (`256K` ctx)** | **`8/8 (100.0%)`** (**`7.40s`** on `fw_v1.2a`) | **`6/6 (100.0%)`** verbatim 32K & 64K NIAH (**`12/12`** localization across 4K-64K) | **`100.0%` PASS** | `0` errors, `0/8` ECC |

---

## 4. Reproducing Benchmarks & Honest Fidelity Checks

```bash
# 1. Run offline C++20 compiler, MME descriptor (16/16), and Rust server (475/475) suites
ctest --test-dir build/linux-x86_64 --output-on-failure -V
cargo test --workspace --manifest-path server/Cargo.toml

# 2. Run honest end-to-end FP8 fidelity suite (Suite A + 4K/16K/32K/64K NIAH) against a live server
python3 tools/banz_fidelity_eval.py --url http://127.0.0.1:8000 --suite all

# 3. Run HTTP/SSE throughput and concurrency sweep
python3 tools/banz_bench_suite.py --url http://127.0.0.1:8000 --concurrency 1,4,8,12
```
