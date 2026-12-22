# Changelog

All notable changes to `banz-f1-engine` are documented in this file.

## [v1.3.0] - DeepSeek-V4.1-Flash EP4 Champion, Qwen4 W4C+W4D Fused Spec (`524K`), FP4 MLA KV + Host Offload & Self-Healing DP4 Router

### Added
- **DeepSeek-V4.1-Flash 4-Card EP4 Champion Stack:**
  - Merged `CORE_PLUS_SINKHORN` fused TPC ops (`banz_dsv4_dec_hc_stage_q32_bf16`, `banz_dsv4_dec_dq_sinkhorn_bf16`, `banz_dsv4_ep4_reduce_sinkhorn_f8`, `banz_dsv4_ep4_router_pack_qman`), `1-Chain In-Chain RoCE AR v3` (`ChainOpKind::kRoceInChainAr`), Dynamic Paged KV Pool (`2.34 GiB/card` sizing fix), 50 MHz hardware profiler, and `deploy/dsv41/best_config.env` (`BANZ_DSV41_MME_IDX=0`, `EPLB=0`).
  - Live silicon verified: **`156.7 tok/s`** 1U exact code, **`143.8 tok/s`** 1U exact math, **`357.5 tok/s`** 8U coherent decode, **`3,736.6 tok/s`** 8K cold prefill, **`109K+`** recall PASS, **`12.79 GiB/card`** free HBM, and multi-turn **Vision Turn-1/Turn-2 PASS**.
- **Audited 0-Spill FP4 MLA KV Kernels & 64 GiB Host-RAM KV Offload:**
  - Added 5 audited `0`-spill bit-exact FP4 MLA KV kernels (`banz_dsv41_idx_k_gather_fp4`, `banz_dsv41_idx_score_fp4`, `banz_dsv41_kv_write_fp4`, `banz_dsv4_kv_gather_fp4`, `mla_dsa_attn_decode_sink_fp4`) and host-RAM KV offload (`tools/banz_dsv41_kv_host.hpp`), with opt-in flags defaulting to `0` cleanly, plus multi-turn Vision Turn-2 fix (`109/109` CTests + ASan/UBSan + TSan PASS).
- **Qwen4-35B-A3B W4C+W4D Fused Speculative Decode (`524K` Context, Vision PASS):**
  - Sampled + any-slot + long-context fused speculative decode (`W4C`) plus drafter fix, Top-64, and `0`-spill Top-16 kernel (`banz_qwen4_df2_topk16_bf16.c`, `W4D`).
  - Live DP4 silicon verified: **`357.3 tok/s`** greedy math, **`305.9 tok/s`** sampled math, **`256.5 tok/s`** sampled code, **`524K`** served context, and Vision PASS.
- **Self-Healing DP4 Router & Keeper:**
  - Upgraded `tools/banz_dp4_router.py`, `tools/banz_router_v110.py`, `scripts/banz_keeper.py`, `deploy/start_champions.sh`, and `deploy/rolling_restart_qwen4.sh` with `5s` dead-worker failover, drain-before-restart, `240s` DeepSeek boot grace, and `tools/test_router_self_heal.py`.

---

## [v1.2.0] - PreparedChain v2 DAG, Auto-SRAM, MME B2B No-EB, GLM-5.3 +45% TP4 Lift & Qwen4 140 t/s Bare Decode

### Added
- **PreparedChain v2 DAG Scheduler, Auto-SRAM Activation Pinning & QMAN Delta Compaction:**
  - `PreparedChain` v2 DAG with `auto_sram_activations=on`, `qman_delta_compaction=on`, and `mme_b2b_no_eb=on` (post-SRAM footprint restamping + full `mme_inflight` tracking, eliding `508-746` MME engine barriers/step bit-exact).
  - Real 50 MHz hardware clock trace (`3,574 DEVICE_TICK`s at Qwen4 `B=1`) confirms **`0-Engine Idle` is down to `0.30 ms` (`4.0%`)**, with `12.5%` simultaneous `MME||TPC` overlap.
  - Added `engine/include/banz/runtime_patch.hpp` + `tpc_kernels/banz_steer_project_bf16.c` for zero-weight-mutation runtime steering hooks.
- **Qwen4-35B-A3B TP1 Speed & Fidelity Lift (1x Gaudi 2, `131K` Context, `reasoning_effort=xhigh`):**
  - Bare `K=0` decode jumped **`+18.8%`** (`118.0 -> 140.2 tok/s`, `7.13 ms/tok`, `32.5%` real E2E HBM2E).
  - Batched bare decode reached **`B=8` `659 tok/s` (`12.14 ms`, `40.4%` E2E HBM2E)**, **`B=16` `875 tok/s` (`18.28 ms`, `38.6%` E2E HBM2E)**, and **`B=32` `1,070 tok/s` (`29.89 ms`)**.
  - DFlash2 `K=8` cycle time cut **`-11%`** (`18.2 -> 16.27 ms/cycle`), reaching **`324 tok/s`** live post-think JSON (`185 tok/s` `<think>`, `490.3 tok/s` non-think `K=12` peak).
  - Live `xhigh` Fidelity Gate (`tools/banz_fidelity_eval.py`): **`8/8 (100.0%)` Suite A + `9/9 (100.0%)` Suite B NIAH** (`0` errors, `0/8` ECC).
- **GLM-5.3-Flash TP4 Real Silicon Lift (4x Gaudi 2, `256K` Context, `reasoning_effort=high`):**
  - Wired `cache_shared_bf16=on` (`-84` FP8 dequant ops/step), unlocked `shm_mapped_ar=on` with `op9`/`op9_dedup`, added Shared MLP (`MME`) || Routed MoE (`TPC`) overlap, and stacked `mhc_sink_norm_parallel + hc_fn_splitk_bgemm + mla_batch16_t1 + kda_mega + df2_oncard_topk64 + auto_sram + qman_delta`.
  - Bare `B=1` jumped **`+34.4%`** (`17.86 -> 13.29 ms`, **`75.2 tok/s`**, AllReduce `-75%` `1.70 -> 0.42 ms`); bare `B=16` jumped **`+45.3%`** (`56.15 -> 38.65 ms`, **`413.9 tok/s`**, AllReduce `-80%`).
  - On-card ARC `op9` v5 `compact_v5` (`fw_v1.2b`, `c2` repair-free) + QMAN/MME B2B fixes reached **`454.6 tok/s` (`35.20 ms`, p99 `35.31 ms`, `+10.3%` over prod)** at `B=16`, cutting TP4 AllReduce wait by **`-61%`** by bypassing factory spare-TPC binning skew.
  - Live HTTP DFlash2 structured JSON jumped **`+31%`** (`146 -> 191 tok/s` post-think, `180 tok/s` full wall).
- **Hardened Safety Gates & Rust Zero-Trace SSE Server:**
  - Closed all 5 independent P0 safety gates: `op9` heterogeneous dedup `T<=32` fail-closed, `mme_b2b_no_eb` post-SRAM footprint restamping + multi-inflight tracking, and GLM in-chain RoCE `MON_ARM+FENCE` receive barrier + `pl_red` lifetime hold + transactional snapshot/restore.
  - Wave-24 Rust Zero-Trace SSE server (`485/485` tests passing, zero clippy warnings).

---

## [v1.1.0] - Custom MME ARC ABI v4 (`fw_v1.2a`), 85 LUT-Free ELFs, On-Card CoW Penalty Masking & Honest FP8 Fidelity Suite

### Added
- **Volatile Custom MME Engine ARC ABI v4 (`fw_v1.2a`) + 2 Fused LUT-Free MoE TPC ELFs (`-84` ops/step) + 48 MiB SRAM:**
  - Single-CCB `PreparedChain` (`256 B` CCB, `outer_bar=1`, `fences=0`) with `ChainOpKind::kWaveMmeOp9` (opt-in `wave_mme_arc_op9=on`, fail-closed without `--allow-experimental`).
  - Added `tpc_kernels/banz_moe_gu_scale_swiglu_f8_bf16.c` and `tpc_kernels/banz_moe_dn_scale_scatter_bf16.c` (`85/85` LUT-free TPC-C ELFs total).
  - **GLM-5.3-Flash TP4 (`wave_mme_arc_op9=on`):** **`+46.6%` (`256.9` vs `175.2` agg tok/s) at `C=12`**, **`+45.4%` (`237.9` vs `163.7`) at `C=8`**, **`+27.5%` (`146.5` vs `114.9`) at `C=4`**, `-36.9%` `B=1` TTFT, `100%` TP4 deterministic, `8/8 (100.0%)` Suite A fidelity in `7.40s`, `0` extra weight HBM.
  - **Qwen4-35B-A3B TP1:** Single-pass `per_nblk128` + `fw_v1.2a` passes **`20/20 (100.0%)`** honest FP8 fidelity in `152.9s` (`1.31x` faster vs `200.6s` default, `0` errors, `0/8` ECC).
  - **Bare-Metal Silicon Roofs:** Zero-firmware single-chain Wave MME reaches **`2,248.7 GB/s` (`91.8%` HBM roof)** on 42L GLM shapes; volatile `~11 KB` custom MME ARC `fw_v1.2a` verified **`10,485,760/10,485,760` bit-exact** (`TELEM=0`), **`1,576 GB/s`** DFlash2 `T=8 U=64`, `0/8` ECC.
- **On-Card CoW Penalty Masking (`tpc_kernels/banz_apply_penalties_bf16.c` + `tools/banz_device_penalty.hpp` + `tests/test_banz_device_penalty.cpp`):**
  - Default `device_penalty_mask=on` applies repetition, frequency, and presence penalties on Gaudi 2's 24 TPC cores before Top-64 sampling (`372,389/372,389` unit checks).
  - **Qwen4 `B=16` penalized decode:** **`362.5-364.4 tok/s` wall (`555.1 tok/s` decode = `2.85x` faster vs host penalty fallback, `98.6-99.1%` recovery)**.
  - **GLM-5.3 TP4 penalized non-spec decode:** **`+14.3% to +17.7%`** across `C=1..12` (`90%` recovery, bit-exact `>8192` token truncation fallback).
- **Cold Prefill ECB Pointer Swap (`tools/banz_dsa_cow_ecb_swap.hpp`):**
  - Default `dsa_ecb_ptr_swap=on` improves GLM-5.3 TP4 cold unseen prefill to **`1,193-1,213 tok/s` (`+13.4%`, TTFT `13.5s`) at 16.4-16.7K**, **`919 tok/s` (`+13.0%`) at 32.2K**, and **`+10.1%` at 63.4K** (`4/4` bit-exact).
- **Wide DFlash2 Speculative Decode (`K=8` / `K=12` / `auto 8<->12`):**
  - Qwen4-35B-A3B reaches **`345.9 tok/s`** (`2.89 ms/tok`, `AL=6.29`) at `K=8`, peaking at **`490.3 tok/s` (`+22.7%`, `AL=11.04`, `60/60` lossless)** at `K=12` on structured outputs (`auto 8<->12` opt-in `+3.3%` mean).
- **Honest FP8 Fidelity Evaluation Suite (`tools/banz_fidelity_eval.py` + `tools/test_banz_fidelity_eval.py`):**
  - End-to-end verification across AST-sandboxed coding tasks, exact math, JSON schema adherence, tool calls, and 4K/16K/32K/64K NIAH retrieval (**`20/20` Qwen4**, **`8/8` Suite A + `6/6` verbatim 32K/64K NIAH GLM-5.3**).
- **13th CPU CTest Suite & Embedded Golden MME Shapes:**
  - Added `engine/tests/test_edma_sram_prefetch.cpp` (`13/13` CTest suites), embedded all `16/16` hardware golden MME shapes across all 7 Gaudi 2 geometries in `tests/test_banz_native_mme_desc.cpp` (zero `[SKIP]`), and expanded `tests/test_banz_wave_mme_moe.cpp` to `447/447` checks.
- **Security & Governance:** Added `SECURITY.md` and `.github/CODEOWNERS`.

### Changed
- **Environment-Driven Module Isolation (`engine/src/hw_direct_scal.cpp`):** Replaced hardcoded module ID checks with clean environment-driven `BANZ_ALLOWED_MODULES` and `BANZ_DENIED_MODULES` controls.
- **Rust Server Quality (`server/`):** Zero clippy warnings under `cargo clippy --workspace --all-targets -- -D warnings` with **`475/475` Cargo workspace tests passing**.
- **Forge & Unified Runner (`tools/banz_forge.py`, `tools/banz_unified_runner.cpp`):** Upgraded ELF catalog to `85/85` LUT-free kernels, added `wave_mme_arc_op9` (`fw_v1.2a` ABI v4) lever planning and fail-closed validation, and updated `scripts/build_on_gaudi.sh` for all 85 kernels.
- **Ubuntu 24.04 GitHub Actions CI (`.github/workflows/ci.yml`):** Expanded CI to run all 13 CTest suites, compile all runners and standalone C++20 test binaries, run `cargo clippy -D warnings` + 475 Rust tests, `banz_forge.py` / `banz_autotune.py` / `banz_codegen_tpc.py` self-tests, and `pytest` across Synth Lab, Fidelity Eval, Forge, VUART, Unified Runner, and DP4 Router.

---

## [v1.0.0] - Initial Public Release

### Added
- **Full-Stack Bare-Metal Gaudi 2 Inference Engine:** Clean-room Direct-SCAL graph compiler (`engine/`), Native 182-dword MME descriptor compiler, Direct RoCEv2 scale-up collective engine (`900 Gbps/card`, deterministic FP32 reduce, `compute1` ARC LBW doorbell), and 82 LUT-free Gaudi 2 TPC-C kernels.
- **C++20 Production Model Runners (`tools/`):** Spec-driven `banz_unified_runner.cpp`, Qwen4 TP1/DP4/TP2 runners, and GLM-5.3-Flash TP4 runner.
- **Production Rust OpenAI & Anthropic HTTP/SSE Server (`server/`):** Axum-based OpenAI + Anthropic endpoints, Radix Prefix Cache, optional host RAM KV offload, structured outputs, tool-call parsing, auth, and supervisor recovery.
- **Model Onboarding, Routing & Hardware Observability (`tools/`):** `banz_forge.py`, `banz_pack.py`, `banz_synth_model_lab.py`, `banz_dp4_router.py`, and `banz_vuart_watch.py`.
- **Dual Licensing:** GNU AGPL-3.0-or-later (`LICENSE`) plus Commercial License (`COMMERCIAL_LICENSE.md`) and third-party attributions (`NOTICE`).
