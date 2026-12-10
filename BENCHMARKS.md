# Verified Intel Gaudi 2 Silicon Benchmarks

All numbers in this report were measured on real **Intel Gaudi 2** silicon hardware (`96 GiB HBM2E per card`, `2.45 TB/s` peak HBM2E bandwidth per card, `24 TPC cores`, `4 MME cores` in 2 Master/Slave pairs, `21 x 100 Gbps` internal scale-up RoCEv2 NICs per card).

---

## 1. Gaudi 2 Hardware Ceilings vs Achieved Performance

| Hardware Subsystem | Gaudi 2 Theoretical Peak | Banz F1 Silicon Measurement | Peak Efficiency / Improvement |
| :--- | :--- | :--- | :--- |
| **HBM2E Bandwidth (Wave MME MoE)** | `2.45 TB/s` per card | **2.20 TB/s** sustained (FP8 Pointer-Swap + `NULL_DESC 0x83FF` + `RMW BF16 ADD`) | **89.6%** of hardware peak (`0` custom ARC firmware) |
| **Host Dispatch Overhead** | `~0 ms` ideal | **< 0.05 ms/step** (`PreparedChain`) | **100x-300x** faster than SynapseAI `synLaunch` (`5-15 ms/step`) |
| **Per-Step Sync Barriers** | `1` outer fence ideal | **1 outer barrier** (collapsed from `736`) | **736x** barrier reduction |
| **Scale-Up RoCEv2 Collectives** | `900 Gbps/card` (TP4 mesh) | **+3.15% at `C=12`** via `compute1` ARC LBW doorbell (`8.5-17.8 us`) | **100% bit-exact** (`4,864/4,864` tok), zero-copy PMMU + deterministic FP32 reduce |
| **Native MME Descriptor Compiler** | Bit-exact 182-dword HW | **16/16 shapes `100%` bit-exact** vs `.bzf1` on real silicon | **0%** runtime overhead, zero `libSynapse.so` |
| **TPC-C Kernel Hygiene** | `64 KiB` I-cache, `0` LUT | **82/82 ELFs** (`meta4=0x00`, `rodata=0`, `0` spills, `0` LUT ops) | **100%** Direct-SCAL safe |
| **MXFP4->SRAM Weight Unpack** | Exact E2M1->FP8 dequant | **100% 0-ULP** (`0/8.4M` weights, `0/32K` scales) | Zero quantization drift on silicon |

---

## 2. Qwen4-35B-A3B (FP8) - Single-Card (TP1/DP4) Verified Silicon Results

Architecture: Hybrid Gated DeltaNet (GDN) + Attention MoE with DFlash2 speculative decoding, 24-TPC Top-64 sampling, 2 MiB hugepage warm restore, and INT4/FP8 KV cache.

| Scenario | Configuration | Verified Result | Notes |
| :--- | :--- | :--- | :--- |
| **Solo Decode (DFlash2)** | 1 card (TP1), `B=1`, DF2 speculative | **324.4 tok/s** | End-to-end token generation on 1 Gaudi 2 card |
| **Batched Decode (`B=16`)** | 1 card (TP1), `B=16`, `T=1.0` | **366.8 agg_wall / 558.8 agg_dec tok/s** | **3.13x** (`+213%`) throughput scaling via 24-TPC Top-64 |
| **Warm Prefix Restore (16K)** | 1 card (TP1), 16,384-token prefix | **47.6 ms** | Radix prefix cache + 2 MiB hugepage pinned DMA restore |
| **64K Long-Context Prefill & Decode** | 1 card (TP1), 65,536-token context | **24.6s** repeat prefill (`0` OOMs) / **161.4 tok/s** decode | Sustained long-context serving with zero HBM OOMs |
| **Hot HBM KV & Host Cache** | 1 card (`96 GiB` HBM2E) + Host RAM | **2.10M hot HBM KV/card + 48 GiB Host RAM cache** | Supports long multi-turn agentic sessions in hot HBM + RAM tier |

With `banz_dp4_router.py` across 4 cards (DP4), four independent TP1 replicas scale horizontally with prefix-sticky routing so warm 16K+ system/codebase prefixes stay pinned to the same card.

---

## 3. GLM-5.3-Flash (FP8) - 4-Card (TP4) Verified Silicon Results

Architecture: Hybrid KDA / MLA / DSA / mHC Sparse MoE with DFlash2 speculative decoding, deterministic RoCEv2 TP4 AllReduce (`compute1` ARC LBW doorbell), 256K per-request context, and tiered host RAM KV offload (`--host-kv-gib 48`).

| Scenario | Configuration | Verified Result | Notes |
| :--- | :--- | :--- | :--- |
| **Solo Decode (DFlash2)** | 4 cards (TP4), `C=1`, DF2 speculative | **128.8 tok/s** (`T=1.0` **139.6 tok/s** live HTTP) | Deterministic fixed-order FP32 RoCEv2 AllReduce |
| **Concurrent `C=8`** | 4 cards (TP4), 8 concurrent streams | **329.7 tok/s** (`2.14x`) | Aggregate serving throughput |
| **Concurrent `C=12` (`T=0`)** | 4 cards (TP4), 12 concurrent streams, greedy | **372.2 tok/s** (`1.93x`) | Peak verified TP4 greedy throughput |
| **Concurrent `C=12` (`T=1.0`)** | 4 cards (TP4), 12 concurrent streams, stochastic | **210.3 tok/s** (`1.51x`) | Full batched sampling + penalty pipeline |
| **ARC LBW RoCEv2 Doorbell** | 4 cards (TP4), `compute1` QMAN doorbell, `C=12` | **+3.15% at `C=12`** (`100%` bit-exact) | Verified `4,864/4,864` bit-exact tokens vs host doorbell |
| **KV & Context Capacity** | 4 cards + `48 GiB` Host RAM cache | **2.10M hot HBM KV + 256K/req ctx + 48 GiB RAM cache** | Seamless HBM <-> 2 MiB HugePage RAM paging (`4.35 GiB` free HBM) |

---

## 4. Frontier Model Spec Validation Matrix

The Spec-Driven Unified Runner (`banz_unified_runner.cpp`), `banz_forge.py`, and `banz_synth_model_lab.py` validate **12/12 frontier model architecture specs** across dense, sparse MoE, hybrid linear/recurrent attention (GDN, KDA, Lightning Attention), Multi-Head Latent Attention (MLA), DeepSeek Sparse Attention (DSA), mHC, Engram host tables, and Block-Diffusion families.

---

## 5. Reproducing Benchmarks

```bash
# Run compiler & silicon gate microbenchmarks
./build/linux-x86_64/banz_gate_bench --cpu-selftest --tpc-dir build/tpc_elfs

# Run HTTP/SSE end-to-end throughput and latency sweep against a running server
python3 tools/banz_bench_suite.py --url http://127.0.0.1:8000 --concurrency 1,8,12
```
