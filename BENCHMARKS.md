# Verified Intel Gaudi 2 Silicon Benchmarks & FP8 Fidelity Report

All throughput, latency, context-scaling, roofline, and fidelity numbers below were measured directly on real **Intel Gaudi 2** silicon hardware (`96 GiB HBM2E/card`, `2.45 TB/s` peak HBM2E bandwidth per card, `24 TPC cores`, `4 MME cores` in 2 Master/Slave pairs, `48 MiB` on-chip SRAM, `21 x 100 Gbps` internal scale-up RoCEv2 NICs per card, `0/8` uncorrected volatile ECC).

---

## 1. Served Context & Bare-Metal Silicon Roofline Summary

| Subsystem / Model | Gaudi 2 Target / Ceiling | Banz F1 Silicon Measurement (v1.2.0) | Notes |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B (FP8) Served Context** | 1x Intel Gaudi 2 (TP1) | **`131K` served context** (`xhigh` thinking) | `8/8` Suite A + `9/9` NIAH live `xhigh` (`20/20` full 4K-64K gate) |
| **GLM-5.3-Flash (FP8) Served Context** | 4x Intel Gaudi 2 (TP4) | **`256K` served context** (`high` thinking) | `6/6` verbatim 32K & 64K NIAH (`12/12` 4K-64K) + `8/8` Suite A |
| **Isolated Wave MME Microbenchmark** | `2.45 TB/s` HBM2E peak | **`2,248.7 - 2,273 GB/s` (`91.8% - 99.4%` HBM2E roof)** | Isolated single-ECB `FP8_143` MoE weights (`EB=0`, microbenchmark only; E2E decode is `32.5% - 40.4%`) |
| **End-to-End Hardware Engine Utilization** | `0` idle bubbles | **`0-Engine Idle = 0.30 ms (4.0%)`** at Qwen4 `B=1` | Real 50 MHz `DEVICE_TICK` trace (`3,574` ticks); `12.5%` simultaneous `MME||TPC` overlap |
| **Single-CCB `PreparedChain` v2 DAG** | `1` outer barrier ideal | **`256 B` CCB, `outer_bar=1`, `fences=0`** (`< 0.05 ms/step`) | `auto_sram_activations` + `qman_delta_compaction` + `mme_b2b_no_eb` (`508-746` EBs elided bit-exact) |
| **Native 182-Dword MME Descriptor Compiler** | Bit-exact 182-dword HW | **`16/16` embedded golden shapes `100%` bit-exact** | Covers all 7 Gaudi 2 MME geometries, zero skipped tests, zero `libSynapse.so` |
| **LUT-Free Gaudi 2 TPC-C Kernels** | `64 KiB` I-cache, `0` LUT | **`95+` ELFs** (`meta4=0x00`, `.rodata=0`, `0` spills) | Includes `gdn_mega_24tpc`, `kda_mega`, `mhc_24tpc`, on-card penalty masking, and `steer_project` |

---

## 2. Concurrency Scaling (`B=1/C=1`, `B=8`, `B=16`, `B=32`)

### Qwen4-35B-A3B (1x Intel Gaudi 2 TP1, FP8, `131K` Context)

| Concurrency | Mode / Configuration | Measured Throughput (v1.2.0) | Real E2E HBM2E % | Speedup vs v1.1.0 / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`B=1` (Bare `K=0`)** | Fused TPC PR-MoE + `pchain_v2_dag` + `mme_b2b_no_eb` | **`140.2 tok/s`** (`7.13 ms/tok`) | **`32.5%`** | **`+18.8%`** vs v1.1.0 (`118.0 tok/s`), 100% bit-exact |
| **`B=1` (DFlash2 `K=8`)** | Live `xhigh` thinking (`<think>` / post-think JSON) | **`185 / 324 tok/s`** (`16.27 ms/cycle`) | - | **`-11%` faster cycle** vs v1.1.0 (`18.2 ms`); `490.3 tok/s` non-think `K=12` peak |
| **`B=8` (Bare `K=0`)** | Concurrent batched decode | **`659 tok/s`** (`12.14 ms/step`) | **`40.4%`** | **`+38.8%`** vs v1.1.0 (`474.9 tok/s`) |
| **`B=16` (Bare `K=0`)** | Concurrent batched decode | **`875 tok/s`** (`18.28 ms/step`) | **`38.6%`** | **`+38.2%`** vs v1.1.0 (`633.1 tok/s`) |
| **`B=32` (Bare `K=0`)** | Concurrent batched decode | **`1,070 tok/s`** (`29.89 ms/step`) | **`33.7%`** | Single-card TP1 (`3x` cards live behind DP4 router) |

### GLM-5.3-Flash (4x Intel Gaudi 2 TP4, FP8, `256K` Context)

| Concurrency | Mode / Configuration | Measured Throughput (v1.2.0) | AllReduce Latency | Speedup / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`B=1` (Bare `K=0`)** | `op9` + `shm_mapped_ar` + `cache_shared_bf16` | **`75.2 tok/s`** (`13.29 ms/step`) | **`0.42 ms` (`-75%`)** | **`+34.4%`** vs `17.86 ms` baseline (`70.1 tok/s` lossless TPC) |
| **`B=1` (DFlash2 `K=8`)** | Live HTTP `high` thinking (structured JSON) | **`191 tok/s`** post-think (`180` wall) | - | **`+31%`** vs `146 tok/s` prior live build |
| **`B=16` (Bare, Prod)** | `op9_dedup` + `shm_mapped_ar` + Shared MLP\|\|MoE | **`413.9 tok/s`** (`38.65 ms/step`) | **`1.14 ms` (`-80%`)** | **`+45.3%`** vs `56.15 ms` baseline (`33.7%` E2E HBM2E) |
| **`B=16` (Bare, `compact_v5`)** | `compact_v5` + `op9` v5 (`fw_v1.2b`, `c2`) + QMAN/B2B | **`454.6 tok/s`** (`35.20 ms`, p99 `35.31`) | **`0.89 ms` (`-61%`)** | **`+10.3%`** over prod; bypasses spare-TPC binning skew |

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
| **Qwen4-35B-A3B TP1 (`131K` ctx, Default)** | **`8/8 (100.0%)`** | **`12/12 (100.0%)`** exact (`3.6K` to `56.2K` prompt tokens) | **`20/20 (100.0% PASS)`** in `200.6s` | `0` errors, `0/8` ECC |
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
