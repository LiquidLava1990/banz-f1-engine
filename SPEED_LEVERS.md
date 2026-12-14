<!-- SPDX-License-Identifier: Apache-2.0 -->
# Banz F1 Speed Lever Registry, Wave-8 Runner Audit & Auto-Forge Guide

**Audit Date:** `2026-12-08` (through **Wave-7 & Wave-8 Live Silicon Proofs**, `W7/W8_GLM53_NODEB_SILICON_RECEIPT.md`, `W7/W8_QWEN4_CARD4_SILICON_RECEIPT.md`, **`75/75` Wave-6 LUT-free TPC-C ELFs** in `kernels/MANIFEST.md` + `3` Wave-7/8 compiled `.c` sources `banz_glm53_mhc_sink_norm_f8.c`, `banz_df2_topk_merge_sel_bf16.c`, `banz_qwen4_hc_pre_mix_t8_bf16.c` = **`78` `.c` files** in `kernels/src/`).

Banz F1 organizes Intel Gaudi 2 optimizations into two layers totaling **`222` distinct lever keys** (plus `7` env-only runtime controls):

| Layer | Distinct Keys | Where Defined | Strict Validator |
|---|---:|---|---|
| **Canonical Engine / Server Registry** | **`76`** (`60` safe, `15` experimental, `1` hw_fault_gated) | `engine/include/banz/speed_levers.hpp` (`BANZ_LEVER_COUNT = 76u`), `engine/src/speed_levers.cpp`, C ABI `BanzSpeedLeversC`, Rust `server/src/speed_levers.rs` (1:1 parity) | `SpeedLevers::merge_model_spec_json(..., strict_production())` (rejects unknown keys & enabled experimental/fault-gated levers) |
| **Runner-Level (`EngineLevers`) Keys** | **`146`** (`144` distinct struct fields incl. multi-line `kda_wy_shared_tmpl` & `kda_wy_f32_io` + `2` virtual `parse_kv` aliases `pure3bit`, `wy_chunk`; includes all Wave-7 & Wave-8 levers) | `tools/banz_glm53_runner.cpp` (`86` fields / `92` `parse_kv` + embedded `reg`), `tools/banz_qwen4_runner.cpp` (`120` fields / `133` `parse_kv`), `tools/banz_qwen4_tp_runner.cpp` (`92` fields / `105` `parse_kv`) | Per-runner `parse_kv()` / `set_kv()` + `tools/check_default_profile.py --strict --binary` |
| **Grand Union (`canonical U runner`)** | **`222`** | All `76` canonical + all `146` non-canonical runner keys (exact `0` overlap double-counting) | `tools/test_banz_forge_auto_levers.py` + `tools/check_default_profile.py` |
| **Env-Only Operational Controls** | **`7`** (key controls; `42` GLM / `10` Qwen4-TP1 / `7` Qwen4-TP `BANZ_*` symbols total) | `getenv("BANZ_*")` in runners (`BANZ_GLM53_DEVICE_SAMPLER`, `BANZ_ALLOW_UNVERIFIED_WY_SHARED`, `BANZ_PREFIX_CACHE_MIB`, `BANZ_INCR_KV_DEQ_MAX_GIB`, `BANZ_RESET_ZERO_KV`, `BANZ_SHUTDOWN_TIMEOUT_MS`, `BANZ_DAEMON_DSA_CTX`) | Wrapper scripts (`deploy/*_runner_wrap.sh`) |

*Note on indices `0..63` vs `64..75`:* The original **64-lever ABI layout** (`0..52` baseline + `53..63` Pass-3) is preserved intact for ABI stability. The **12 Pass-5 canonical levers** occupy stable indices **`64..75`**.

---

## 1. Resolution Precedence (Lowest to Highest)

Every canonical lever tracks its own provenance (`default`, `model_spec`, `env`, `cli`, `runtime_api`), and every batch parser applies changes **atomically** (any error rolls back the entire batch):

1. **`default`**: Built-in Gaudi 2 defaults (`60` safe, `15` experimental default OFF, `1` hardware-fault-gated OFF).
2. **`model_spec`**: Optional top-level `"levers": { ... }` object inside `models/<model>.json` (strictly validated against the `76` canonical levers). Runner-level defaults live in sibling top-level `"runner_levers"` (and `"tp1_runner_levers"` for TP1-only flags rejected by multi-card `banz_qwen4_tp_runner`), cleanly skipped by `SpeedLevers::merge_model_spec_json` via `skip_value(1)`.
3. **`env`**: `BANZ_LEVERS="k1=on,k2=off"` bulk CSV, followed by sorted individual `BANZ_LEVER_<UPPER_NAME>=<value>` variables (unknown `BANZ_LEVER_*` names fail closed), plus legacy runner-specific `BANZ_*` env vars.
4. **`cli`**: `--lever k=v`, `--lever=k=v`, `--levers a=1,b=0`, or `--levers=a=1,b=0`. Hyphenated aliases (such as `warm-tpc-icache`) normalize cleanly to `snake_case`.
5. **`runtime_api`**: Programmatic `SpeedLevers::set(...)`, C ABI `banz_levers_set(...)`, or per-request JSON overrides over `--serve-stdio` (which cannot weaken permanent policy locks).

Boolean values accept (case-insensitive): `on`, `true`, `1`, `yes`, `enable`, `enabled` and `off`, `false`, `0`, `no`, `disable`, `disabled`.

---

## 2. Safety Classes & Permanent Policy Guards

| Safety Class | Count | Behavior |
|---|---:|---|
| `safe` | **60** | Live-verified or standard safe controls; freely toggleable in both permissive and strict production modes. |
| `experimental` | **15** | **All default OFF (`false` for bool, `off` for enums `sub4_weight_unpack`, `expert_parallel_moe`, `fp6_weight_unpack`).** Toggleable ON only in permissive mode (`--allow-experimental`) with an advisory warning; rejected fail-closed under `strict_production()` (`allow_experimental = false`). |
| `hw_fault_gated` | **1** | **ALWAYS rejected fail-closed** when set to ON (`true`) across CLI, env, model JSON, C++ API, C ABI, Rust API, and `validate()`. There is no bypass flag. |

### Non-Negotiable Permanent Policy Locks (`25 / 25 PASS` in Gate A)
- **`dynamic_edma_wd_ctxt` (`hw_fault_gated`, idx 32):** Enabling triggers `EDMA0..2_CORE HBW Read RRESP / Write BRESP` hardware faults on Intel Gaudi 2 due to missing companion Static QMAN `SRC/DST_BASE` setup (`SILICON_GATES_PASS3_RECEIPT.md`, Gate C-WD). Keep `false` permanently. *(Correction vs prior 64-lever doc: do NOT blindly substitute `static_qman_5edma=on`; `static_qman_5edma` is measured NO-GO `-22%` and is set `false` in both shipped production specs.)*
- **Full FP8 Weight Policy (`sub4_weight_unpack="off"` idx 28, `fp6_weight_unpack="off"` idx 68, both `experimental`):** Enforced since Review Audit #32 `P1-1`. Sub-FP8 weight unpack stays `"off"` by default so full FP8 precision is preserved unless explicitly opted in with `--allow-experimental`. Dense linear MME projections (`dense_fp8_143`) stay `true`. `lm_head_fp8_143` is **default-ON (`true`) for FP8 `lm_head` checkpoints** (e.g. Qwen4 `nfast` pack) and **`false` when `lm_head` is BF16, tied to BF16 embeddings, or in an MLA-BF16 pack** (e.g. `models/glm53_flash.json` keeps `lm_head_fp8_143=false` for its BF16 `lm_head`).
- **`enforce_4bit_kv_policy` (default `true`, idx 38):** Permanent `<= 4.0 bits/elem` KV cache ceiling. Rejects `bf16` (16.0 b/e), `fp16` (16.0 b/e), `fp32` (32.0 b/e), `fp8` / `fp8_e4m3` / `int8` (8.0 b/e), and `bit3_qjl1_425` / `bit3_plus_qjl1` (4.25 b/e), both on `kv_mode` and on `kv_cache.dtype` inside `models/*.json`. Model specs cannot disable this lock.
- **Always-Thinking Policy (`preserve_thinking=true` idx 51, `clear_thinking=false` on GLM-5.3, `reasoning_effort="high"` idx 52):** Multi-turn reasoning traces stay preserved by default; global default effort is `high` (never silent `max` or `off`). Server `--force-thinking reject` returns HTTP `400 Bad Request` on `enable_thinking: false` or Anthropic `thinking: {"type": "disabled"}`.
- **`reasoning_effort` GLM Auto-Mapping:** When `model_id` starts with `glm`, setting `reasoning_effort=xhigh` preserves `"value": "xhigh"` while resolving `"wire_value"` / `"resolved_reasoning_effort"` to `"max"`.

---

## 3. Complete Canonical 76-Lever Catalog (Indices `0..63` Preserved + `64..75` Pass-5)

All 9 categories (`runtime`: 14, `kernels`: 12, `mme`: 16, `memory`: 5, `speculation`: 8, `kv`: 7, `collectives`: 5, `loader`: 5, `scheduler`: 4 -> **total `76`**). Columns `Qwen4 TP1` and `GLM-5.3 TP4` show the **effective Wave-6 production values** (combining `models/*.json` + `deploy/*_runner_wrap.sh`; `*` indicates inherited default).

### 3.1 `runtime` (14 levers)

| # | Lever Name | Type | Default | Safety | Allowed | Qwen4 TP1 | GLM-5.3 TP4 | Description |
|---:|---|---|---|---|---|---|---|---|
| 0 | `async_cached_ccb` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Single-doorbell cached host-ECB/CCB submission on the compute stream. |
| 1 | `warm_tpc_icache` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Keep 64 KiB TPC L1 I-cache warm across dispatches; invalidate on epoch change. |
| 2 | `barrier_collapse` | `bool` | `true` | `safe` | `on, off` | `on` | `on`* | Collapse serial barriers into smart `{MME\|TPC}` overlap barrier groups. |
| 3 | `b2b_no_fence` | `bool` | `true` | `safe` | `on, off` | `on` | `on`* | Set `ALLOC_BARRIER_V2` bit 25 (`b2b_exec_with_no_fence`) between back-to-back ECBs. |
| 4 | `ecb_cmd_sfg` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Emit `ECB_CMD_SFG` mid-layer external signals for zero-host-wait chaining. |
| 5 | `high_priority_stream` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Route decode compute stream submissions to the high-priority ARC queue. |
| 6 | `raw_fence_spin` | `bool` | `true` | `safe` | `on, off` | `on` | `on`* | Poll volatile 64-bit `host_fence_counters` directly in userspace (~2 ns) vs ioctl. |
| 7 | `depth2_enqueue_ahead` | `bool` | `true` | `safe` | `on, off` | `on` (`depth2_enqueue`) | `on`* | Double-buffered `flight_slot 0/1` Depth-2 async enqueue-ahead host pipeline. |
| 8 | `two_lane_directwave` | `bool` | `false` | `experimental` | `on, off` | `off`* | `off`* | Two-lane DirectWave draft/verify overlap across dual streams (pending SOB gate). |
| 9 | `chained_step_ecb` | `bool` | `false` | `experimental` | `on, off` | `off`* | `off`* | Whole-step single-doorbell chained ARC ECB image (pending N-2 ordinal gate). |
| 10 | `tpc_two_boxes` | `bool` | `false` | `safe` | `on, off` | `off` | `off` | ARC `enable_two_boxes` (OFF: exact 1-box-per-TPC is `-0.52 ms` Qwen4 / `-3.05 ms` GLM). |
| 11 | `resident_hot_swap` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Keep `.bnzw` arena resident while hot-reloading TPC ELFs (`3.98 ms` 28-ELF swap). |
| 12 | `tdp_600w_lock` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Lock HL-225 OAM cards to 600W P0 TDP via HLML for stable sustained clocks. |
| 13 | `lean_numa1_pin` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* (NUMA 0) | Pin card workers, `FastArShm` SHM, and host-DDR tables to card-local NUMA node. |

### 3.2 `kernels` (14 levers: 10 baseline + 2 Pass-5 + 2 Wave-9 split)

| # | Lever Name | Type | Default | Safety | Allowed | Qwen4 TP1 | GLM-5.3 TP4 | Description |
|---:|---|---|---|---|---|---|---|---|
| 14 | `prmoe_swz_f8` | `bool` | `true` | `safe` | `on, off` | **`off`** | `on` *(alias)* | Deprecated alias for `prmoe_f8mac` (GLM emits one-time warning) / split from `qwen4_swz_f8` in Wave 9. |
| 15 | `prmoe_expert_dedup` | `bool` | `false` | `experimental` | `on, off` | `off`* | `off`* | Group batched MoE routes sharing an expert to reuse loaded FP8 tiles. |
| 16 | `prmoe_fp8_act` | `bool` | `true` | `safe` | `on, off` | `on` | `on` | Dynamic per-route FP8 activations (`1.43-1.78x` via `banz_prmoe_f8mac_fast.o`). |
| 17 | `fused_hc_post_norm` | `bool` | `true` | `safe` | `on, off` | `on` | `on`* | Fuse 4-stream HC post-mix with RMSNorm (`qwen4_hc_post_norm_fused_bf16.o`, `-79` bars). |
| 18 | `fused_hc_pre_mix` | `bool` | `false` | `safe` | `on, off` | **`off`** | `off`* | Fused HC pre-mix mode 4 (default flipped `false` in Wave 9; 1-ULP tie flips vs `T>=2` MME on Qwen4). |
| 19 | `gdn_diag_inv16` | `bool` | `true` | `safe` | `on, off` | `on` | `n/a` | 16x16 strict lower-triangular WY diagonal block inverse for GDN prefill. |
| 20 | `kda_prefill_causal` | `bool` | `true` | `safe` | `on, off` | `n/a` | **`off`** | Parallel WY KDA prefill (`wyoff` beats `wyon` at `T>=1K` until W7 `hilo+shared_tmpl`). |
| 21 | `ple_host_pdma_overlap` | `bool` | `true` | `safe` | `on, off` | `on` | `n/a` | Overlap async `pdma_tx0` host-DDR PLE/Engram prefetch with prior layer. |
| 59 | `decode_compact_elfs` | `bool` | `true` | `safe` | `on, off` | `on` | `on` | Load `<27 KiB` decode-only specialized ELFs (`banz_decode_slim_kda_bf16.o`) for L1 I-cache. |
| 60 | `inner_layer_fusion` | `bool` | `true` | `safe` | `on, off` | `on` | `on` | Fused inner-layer norm/quant/residual kernels + `PreparedChain` epoch snapshots. |
| 70 | `prmoe_grp8_decode` *(P5)* | `bool` | `false` | `safe` | `on, off` | **`off`** | **`off`** | 8-token expert reuse grouping (kept OFF; see `prmoe_f8mac_grp` in Sec 5). |
| 74 | `slim_decode_swiglu_elf` *(P5)* | `bool` | `true` | `safe` | `on, off` | `on` | `on` | `<24 KiB` `banz_decode_slim_swiglu_f8.o` (`3.02x` smaller, `-0.09..-0.26 ms/step` exact). |
| 76 | `prmoe_f8mac` *(W9)* | `bool` | `true` | `safe` | `on, off` | `on` | **`on`** | Native FP8-MAC per-route MoE GEMV (`banz_prmoe_f8mac_fast.o`; replaces `prmoe_swz_f8` alias). |
| 77 | `qwen4_swz_f8` *(W9)* | `bool` | `false` | **`hw_fault_gated`** | `off` only | **`off`** | **`off`** | Legacy Qwen4 SWZ256 MoE layout (**NO-GO, hard-refused fail-closed**). |

### 3.3 `mme` (16 levers: 11 baseline + 5 Pass-5)

| # | Lever Name | Type | Default | Safety | Allowed | Qwen4 TP1 | GLM-5.3 TP4 | Description |
|---:|---|---|---|---|---|---|---|---|
| 22 | `ocp_fp8_div2` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Load-time SIMD halving of OCP E4M3FN weights (`exp==15` `[256..448]` -> G2 max `240`). |
| 23 | `dense_fp8_143` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Run dense linear projections on MME in native `FP8_143`. |
| 24 | `lm_head_fp8_143` | `bool` | `true` | `safe` | `on, off` | `on` (`lm_head_fp8`) | `off` | Run final `lm_head` projection in native `FP8_143` (rescaled `[A-P1-1]`, `cos=0.9981`). |
| 25 | `mme_rmw_bf16_add` | `bool` | `true` | `safe` | `on, off` | `off` | `off` | MME AXI hardware RMW BF16 ADD (`0x03F0340Du`; Gate D1 bit-exact). |
| 26 | `mme_dual_out_03ff` | `bool` | `true` | `safe` | `on, off` | `off` | `off` | MME dual-output `Cout0+Cout1` with non-aliasing mask `0x03FF` (never `0x63FF`). |
| 27 | `sram_lm_head_shortlist` | `enum` | `off` | `safe` | `off, 16k, 32k` | `off` | `off` | Pin hot-token FP8 `lm_head` shortlist rows inside 48 MiB SRAM arena. |
| 28 | `sub4_weight_unpack` | `enum` | `off` | **`experimental`** | `off, int4, mxfp4, nvfp4` | **`off`** | **`off`** | **Policy-locked OFF** (Audit #32 `P1-1` moved `safe -> experimental` for full-FP8 default). |
| 53 | `mme_grouped_moe_prefill` | `bool` | `true` | `safe` | `on, off` | `on` | `on` | Grouped FP8xFP8 MME MoE prefill (`T >= 64`). |
| 54 | `mme_grouped_moe_decode` | `bool` | `true` | `safe` | `on, off` | `off` | `off` | High-batch MME grouped MoE decode (exact `sram_bf16` mode in runner). |
| 55 | `mme_longctx_attn` | `bool` | `true` | `safe` | `on, off` | `on` | `off` | Card-5 tiled SRAM INT4-unpack + MME long-context attention. |
| 58 | `batched_dsa_indexer_mme` | `bool` | `true` | `safe` | `on, off` | `on` | `on` | Batched multi-user DSA / QSA sparse indexer projections & scoring on MME. |
| 64 | `mme_prefill_flash_attn` *(P5)* | `bool` | `false` | **`safe`** | `on, off` | **`on`** | **`on`** | Causal tiled MME FlashAttention prefill (`1.7-2.04x` GLM, `78.6x` vs TPC; promoted `safe` in W9). |
| 65 | `mme_prefill_flash_fp8` *(P5)* | `bool` | `false` | `experimental` | `on, off` | **`off`** | **`off`** | FP8 fast tile override (**NO-GO:** `1.83x` GLM / `2.4x` Qwen4 slower than exact BF16). |
| 66 | `fwht_k_fp8_mme` *(P5)* | `bool` | `false` | `experimental` | `on, off` | `off`* | `off`* | K-Hadamard rotated single-scale FP8 MME experimental path. |
| 67 | `diag_k_scale_eq` *(P5)* | `bool` | `false` | `experimental` | `on, off` | `off`* | `off`* | Diagonal per-K-block scale equalization experimental path. |
| 68 | `fp6_weight_unpack` *(P5)* | `enum` | `off` | `experimental` | `off, fp6_e3m2, int6` | **`off`** | **`off`** | **Policy-locked OFF** under permanent full-FP8 weight rule (`banz_fp6_unpack_bf16.o`). |

### 3.4 `memory` (5 levers: 4 baseline + 1 Pass-5)

| # | Lever Name | Type | Default | Safety | Allowed | Qwen4 TP1 | GLM-5.3 TP4 | Description |
|---:|---|---|---|---|---|---|---|---|
| 29 | `sram_arena_persist` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Persistent 48 MiB on-chip SRAM arena above 64 KiB bottom guard. |
| 30 | `sram_hot_expert_pin` | `bool` | `false` | `experimental` | `on, off` | `off` | `off` | Pin hot routed MoE expert tiles in SRAM when headroom allows. |
| 31 | `static_qman_5edma` | `bool` | `false` | `safe` | `on, off` | **`off`** | **`off`** | 5 `compute_edma` Static QMAN prefetch (**NO-GO `-22%`**, default flipped `false` in Wave 9). |
| 32 | `dynamic_edma_wd_ctxt` | `bool` | `false` | **`hw_fault_gated`** | `off` only | **`off`** | **`off`** | **Hard-refused on Gaudi 2** (`EDMA0..2_CORE HBW RRESP/BRESP` fault, Gate C-WD). |
| 69 | `edma5_sram_prefetch` *(P5)* | `bool` | `false` | `experimental` | `on, off` | `off`* | `off`* | Async `static_qman_5edma` HBM->SRAM prefetch overlapped with MME/TPC. |

### 3.5 `speculation` (8 levers: 5 baseline + 3 Pass-5)

| # | Lever Name | Type | Default | Safety | Allowed | Qwen4 TP1 | GLM-5.3 TP4 | Description |
|---:|---|---|---|---|---|---|---|---|
| 33 | `drafter_mode` | `enum` | `off` | `safe` | `off, mtp, dflash2, dspine2, dfly2, prompt_lookup` | **`dflash2`** | **`dflash2`** | Speculative drafter backend (`dflash2` block 8 promoted on both production nodes). |
| 34 | `dflash2_early_tap_overlap` | `bool` | `false` | **`safe`** | `on, off` | **`on`** | `off` | Overlap DFlash2 context ingest behind target tail layers (`L36..L39` on Qwen4). |
| 35 | `adaptive_curve_k` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Server/engine online `CurveK` estimator adapting draft width `K(B)`. |
| 36 | `ple_conv_spec_rollback` | `bool` | `true` | `safe` | `on, off` | `on`* | `off` | Atomic `(1+K)` CoW state snapshot & rollback (`false` on GLM: no PLE layer). |
| 62 | `batched_drafter_oncard` | `bool` | `true` | `safe` | `on, off` | `on` | `on` | Batched multi-user drafting + on-card `mtp_verify_advance` rollback. |
| 71 | `adaptive_spec_depth` *(P5)* | `bool` | `false` | `safe` | `on, off` | **`on`** | **`off`** | Auto-select draft block by batch `B` (`8->4->2->off`). **OFF on GLM TP4** (`540` fixed vs `289 t/s` adaptive @ `C=16`). |
| 72 | `native_mtp_draft` *(P5)* | `bool` | `false` | `experimental` | `on, off` | `off`* | `off`* | Optional native 1-layer MTP drafter head (`mtp.layers.0` / `layers.45`, `K=1..4`). |
| 73 | `prompt_lookup_spec` *(P5)* | `bool` | `false` | `safe` | `on, off` | `on` | `on` | Lossless n-gram (`n=2..5`) prompt-lookup drafter (`2.85x` on code-edit hits). |

### 3.6 `kv` (7 levers: 6 baseline + 1 Pass-5)

| # | Lever Name | Type | Default | Safety | Allowed | Qwen4 TP1 | GLM-5.3 TP4 | Description |
|---:|---|---|---|---|---|---|---|---|
| 37 | `kv_mode` | `enum` | `int4` | `safe` | `int4, fwht_int4, pure3bit` | `int4` | `int4` | Active `<= 4-bit` paged KV codec (`int4`=4.0, `fwht_int4`=4.0, `pure3bit`=3.125 b/e). |
| 38 | `enforce_4bit_kv_policy` | `bool` | `true` | `safe` | `on, off` | **`on`** | **`on`** | **Permanent lock:** rejects any KV mode or spec `kv_cache.dtype > 4.0 b/elem`. |
| 39 | `cascade_prefix_attn` | `bool` | `false` | **`safe`** | `on, off` | `off` | `off` | Two-stage shared-prefix cascade KV attention (kept `off` in Qwen4 TP1 wrapper). |
| 40 | `prefix_prefill_skip` | `bool` | `false` | **`safe`** | `on, off` | **`on`** | **`on`** | Joint KV + recurrent prefix checkpoint skip (`18.80x` Qwen4 / `20.72x` GLM warm TTFT, W6; promoted `safe` in W9). |
| 56 | `splitkv_int4_inline` | `bool` | `true` | `safe` | `on, off` | `on` | `off` | 24-TPC inline-INT4 Split-KV attention (`-DSKV_NO_L0CS`, Mode 0 GQA / Mode 1 MLA). |
| 57 | `qo_side_fwht` | `bool` | `true` | `safe` | `on, off` | `on` | `on` | Orthogonal FWHT-128 on Q & O instead of cached K/V (`1,841x` rotation cut). |
| 75 | `slim_decode_splitkv_short` *(P5)* | `bool` | `true` | `safe` | `on, off` | `on` | `on` | `<24 KiB` `banz_decode_slim_splitkv_bf16.o` for `ctx < 2048` (`2.54x` smaller). |

### 3.7 `collectives` (5 levers)

| # | Lever Name | Type | Default | Safety | Allowed | Qwen4 TP1 | GLM-5.3 TP4 | Description |
|---:|---|---|---|---|---|---|---|---|
| 41 | `fast_ar_shm` | `bool` | `true` | `safe` | `on, off` | `n/a` (TP2/4 `on`) | `on` | PCIe-SHM AVX-512 FP32-RNE `FastArShm` AllReduce below `roce_min_bytes`. |
| 42 | `pdma_tx_bf16_add` | `bool` | `true` | `safe` | `on, off` | `n/a` (TP2 `on`) | `on` | `pdma_tx0` hardware in-flight H2D BF16 ADD reduction (0 us CPU overhead on TP2). |
| 43 | `split_half_mme_ar` | `bool` | `false` | **`safe`** | `on, off` | `n/a` (TP2/4 `on`) | `on` | Micro-pipeline split-half `O_proj`/`down_proj` MME with AllReduce overlap. |
| 44 | `direct_scaleup_nic` | `bool` | `false` | **`safe`** | `on, off` | `off` | **`on`** | Direct 2.1 Tbps RoCEv2 scale-up NIC (`900G` on TP4; promoted `safe` in W9). |
| 61 | `expert_parallel_moe` | `enum` | `off` | `experimental` | `off, ep2, ep4, ep8` | `off` | `off` | Shard MoE experts across ranks via EP all-to-all (pending multi-card EP receipt). |

### 3.8 `loader` (5 levers)

| # | Lever Name | Type | Default | Safety | Allowed | Qwen4 TP1 | GLM-5.3 TP4 | Description |
|---:|---|---|---|---|---|---|---|---|
| 45 | `skip_load_crc` | `bool` | `false` | `safe` | `on, off` | **`on`** (`--skip-crc`) | `on` (`skip_crc`) | Skip per-tensor CRC32 during warm `.bnzw` load (`2.10 s` / `18.87 GB/s`, Gate E). |
| 46 | `parallel_load_crc` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Verify `.bnzw` CRC32 across `<= 8` threads (`6.03 s` vs `26.14 s` serial). |
| 47 | `load_odirect` | `bool` | `true` | `safe` | `on, off` | `on`* | **`on`** | `O_DIRECT` aligned cold NVMe `.bnzw` reads (`47 s` 302.7 GiB GLM TP4). |
| 48 | `pdma_4mib_double_buf` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Double-buffered 4 MiB PDMA H2D staging ring (~100% PCIe Gen4 x16). |
| 63 | `hugepages_dma` | `bool` | `false` | `safe` | `on, off` | `off` | `on` | Opt-in `MADV_HUGEPAGE` / `MAP_HUGETLB` (zero-sysctl THP fallback). |

### 3.9 `scheduler` (4 levers)

| # | Lever Name | Type | Default | Safety | Allowed | Qwen4 TP1 | GLM-5.3 TP4 | Description |
|---:|---|---|---|---|---|---|---|---|
| 49 | `nanoflow_mixed_step` | `bool` | `true` | `safe` | `on, off` | `on`* | `on`* | Bucketed mixed prefill+decode micro-batching with active-decode tier caps. |
| 50 | `thinking_always_on` | `bool` | `false` | `safe` | `on, off` | `off`* (`--force-thinking`) | `off`* (`--force-thinking`) | Force reasoning/thinking enabled on every request. |
| 51 | `preserve_thinking` | `bool` | `true` | `safe` | `on, off` | **`on`** | **`on`** | **Policy lock:** preserve prior-turn reasoning traces across multi-turn chats. |
| 52 | `reasoning_effort` | `enum` | `high` | `safe` | `high, xhigh, max, low` | **`high`** | **`high`** | **Policy lock:** default `high` (`xhigh -> max` wire auto-map on GLM). |

---

## 4. Complete Runner-Level Lever Catalog (`146` Non-Canonical Keys)

Every non-canonical lever defined in `struct EngineLevers` / `parse_kv()` across `tools/banz_glm53_runner.cpp`, `tools/banz_qwen4_runner.cpp`, and `tools/banz_qwen4_tp_runner.cpp`. Safety tier key: `prod_on` (promoted ON in live wrapper/runner), `safe` (toggleable exact/standard), `opt_in` (off by default, conditional/lossy/experimental/W7-staged), `nogo` (proven regression or defect; keep OFF), `locked` (refused by policy guard).

### 4.1 Shared Across Multiple Runners (`42` keys)

#### 4.1a Shared by All 3 Runners (`14` keys)

| Lever Name | Type | Code Default (GLM / Q1 / QTP) | Prod Qwen4 (TP1 / TP) | Prod GLM-5.3 (TP4) | Tier | Receipt | Measured Impact / Role |
|---|---|---|---|---|---|---|---|
| `cached_ccb` | `bool` | `true / true / true` | `on / on` | `on` | `prod_on` | P2/P3 | Static CCB byte replay mirror of `async_cached_ccb`. |
| `fwht_kv` | `bool` | `true / false / false` | `off / off` | `on` | `safe` | P3/P5 | TurboQuant FWHT-128 orthogonal rotation on MLA/GQA INT4 KV (`+0.003` cos on TP). |
| `lm_head_fp8` | `bool` | `false / false / false` | **`on`** / `off` | `off` | `prod_on` | P5 `[A-P1-1]` | Rescaled per-tensor FP8_143 `lm_head` (`cos=0.9981`, `-0.10 ms` @ `B=1` GLM; active on Qwen4 TP1 + DF2). |
| `moe_ecb_template_patch` | `bool` | `true / true / true` | `on / on` | `on` | `prod_on` | P4/P6-16 | Bounded LRU static ECB template patch cache (zero re-compile on route remix). |
| `mtp_conf_threshold` | `float` | `0.0 / 0.0 / 0.0` | `0.0 / 0.0` | `0.0` | `safe` | P6-07 | Per-user confidence gate for ragged native MTP early-stop (`0` = fixed `K`). |
| `mtp_draft_k` | `u32` | `2 / 2 / 2` | `2 / 2` | `2` | `safe` | P6-07 | Native 1-layer MTP draft depth `K in {1..4}` (active when `drafter_mode=mtp`). |
| `prepared_chain` | `bool` | `true / true / true` | **`on / on`** | **`on`** | `prod_on` | P2/P3/W6 | Direct QMAN `sm=1` SOB+MON+FENCE chaining (`outer_bar=1`; W6 bucketing `1,284 -> 7` builds, `23.29x` ramp!). |
| `prmoe_f8mac` | `bool` | `true / true / true` | **`on / on`** | **`on`** | `prod_on` | P3/P7 P0-2 | Native `v_f8_mac_acc32_b` MoE GEMV (`banz_prmoe_f8mac_fast.o`, `1.43-1.78x`, `109.1 t/s` exact Qwen4 `B=1`). |
| `skip_crc` | `bool` | `true / true / true` | `on / on` | `on` | `prod_on` | Gate E | Alias of `skip_load_crc` (`2.10 s` vs `6.03 s` 8T CRC32). |
| `slim_splitkv_short` | `bool` | `true / true / true` | `on / on` | `on` | `prod_on` | P4/P5 | Alias of `slim_decode_splitkv_short` (`-0.27..-0.53 ms` `ctx < 2048`). |
| `slim_swiglu` | `bool` | `true / true / true` | `on / on` | `on` | `prod_on` | P4/P5 | Alias of `slim_decode_swiglu_elf` (`-0.09..-0.26 ms/step`). |
| `sram_scratch` | `bool` | `true / true / true` | `on / on` | `on` | `prod_on` | P2 | Alias of `sram_arena_persist` (47.998 MiB persistent SRAM arena). |
| `warm_icache` | `bool` | `true / true / true` | `on / on` | `on` | `prod_on` | P2 | Alias of `warm_tpc_icache` (`TPC_CMD 0x0E` vs `0x0F`). |
| `wy_chunk_size` | `u32` | `16 / 64 / 64` | `64 / 64` | **`16`** | `prod_on` | P5/W6 | Parallel WY chunk width: `C=64` for GDN scalar decay, **`C=16`** for KDA (`7.87-8.02x` faster than `C=64`!). |

#### 4.1b Shared by GLM-5.3 TP4 + Qwen4 TP1 (`5` keys)

| Lever Name | Type | Code Default (GLM / Q1) | Prod Qwen4 TP1 | Prod GLM-5.3 TP4 | Tier | Receipt | Measured Impact / Role |
|---|---|---|---|---|---|---|---|
| `df2_draft_fused_kernel` | `bool` | `false / false` | **`on`** | **`on`** | `prod_on` | **W6 (Q1) / W7 (GLM)** | `banz_df2_draft_fused_bf16.o` (#74): Qwen4 TP1 **`-20` bars, `-35` launches, `-0.100 ms/draft`, `362.40 t/s`**; GLM-5.3 TP4 **`-35` bars `B=1` / `-20` `C=16`, `-18.3%` draft ms, `132.6 / 148.4` SS, `475.0 / 480.6` `C=16`, `0` diffs!** |
| `fused_swiglu_f8` | `bool` | `true / false` | **`on`** | **`on`** | `prod_on` | P3/P5 | `banz_swiglu_f8quant_bf16.o` fused SwiGLU -> dynamic FP8_143 (`1.49x` faster; fallback when `gu_swiglu` inactive). |
| `prmoe_f8mac_grp` | `bool` | `false / false` | **`off`** | **`off`** | **`nogo`** | W5-R2 / Audit #2A | **KEEP OFF:** `+0.05..+0.09 ms` & `k0=False fd=186` on Qwen4; unattached/slower on GLM (Sec 5). |
| `prmoe_gu_swiglu_fp8` | `bool` | `false / false` | **`on`** | **`on`** | `prod_on` | **W5-R2** | `banz_prmoe_f8mac_gu_swiglu_fp8.o` (**`-40` bars Qwen4**: `+11.48%` math, `+9.77%` `B=16` `643 t/s`; **`-42` bars GLM**: `-11.1%` `T=8` MoE, `+6.8%` `B=8`, `147.6 t/s` post-11K!). |
| `system_prefix_checkpoint` | `bool` | `false / false` | **`on`** | **`on`** | `prod_on` | **W7 (GLM) / W9 (Q1)** | Multi-point `system+tools` boundary checkpoint (`BANZ_SYSTEM_PREFIX_CHECKPOINT`, `sys_ckpt_ends`). **GLM-5.3 TP4 PROMOTED ON** (W7/W8.1): **`31.5x` brand-new-session Turn-1 (`14.43 s -> 458 ms`, `99.94%` cached)**. **Qwen4 TP1 PROMOTED ON (Wave 9):** `fast_mme` UAF 100% closed (`16/16` stress across `32K/B=4` & `131K/B=16`, `0` faults), **`51.76x` brand-new 22K HTTP Turn-1 (`6,304.1 -> 121.8 ms`, `99.94%` cached)**, **`80.29%` cross-repo `ckpt1=17,715` hit (`1,852.5 ms`)** (`W9_QWEN4_CARD4_SILICON_RECEIPT.md`). |

#### 4.1c Shared by GLM-5.3 TP4 + Qwen4 TP (`2` keys)

| Lever Name | Type | Code Default (GLM / QTP) | Prod Qwen4 TP | Prod GLM-5.3 TP4 | Tier | Receipt | Measured Impact / Role |
|---|---|---|---|---|---|---|---|
| `roce_min_bytes` | `u32` | `524288 / 524288` | `524288` | **`262144`** | `prod_on` | P3/W4 | Hybrid AllReduce crossover: `< threshold` uses `FastArShm`, `>= threshold` uses Direct RoCEv2 (`roce_min_bytes=0` disproven). |
| `split_half_ar` | `bool` | `true / false` | `off` | **`on`** | `prod_on` | P2/P3 | Full-duplex pipelined Split-Half AllReduce mirror of `split_half_mme_ar`. |

#### 4.1d Shared by Qwen4 TP1 + Qwen4 TP (`21` keys)

| Lever Name | Type | Code Default (Q1 / QTP) | Prod Qwen4 (TP1 / TP) | Tier | Receipt | Measured Impact / Role |
|---|---|---|---|---|---|---|
| `c5_tok_major_vec_sc` | `bool` | `false / false` | **`on`** / `off` | `prod_on` | P23-R4 | 32-float 2D `[256, nb]` vector scale load (`MAT_FLAG_TOK_MAJOR_H2_SC=0x80000`) for `h_kv=2` `128K/260K` Card-5 attn. |
| `down_split` | `bool` | `true / true` | `on / on` | `prod_on` | P2 | 24-TPC split `down_proj` MoE GEMV vs 8-TPC accum. |
| `enable_epoch_snapshot` | `bool` | `true / true` | `on / on` | `prod_on` | P3/P6 | `PreparedChain` barrier-epoch snapshot (`-0.16..-0.25 ms/step`; named `epoch_snapshot` on GLM). |
| `fast_fp8_dequant` | `bool` | `true / true` | `on / on` | `prod_on` | P3 | Mode 1 fast FP8->BF16 dequant (`4.83x`, `443/886 GB/s`). |
| `flash_exp2_poly` | `enum` | `deg5 / deg5` | `deg5 / deg5` | `locked` | P6-13 / P7 | Exact Deg-5 minimax Horner `exp2` (`set_kv` rejects lossy override on Qwen4 per `AUDIT_VET_P7_QWEN4.md`). |
| `fp8_hw` | `bool` | `true / true` | `on / on` | `prod_on` | P6-34 | Hardware FP8_143 MoE activation mirror of `prmoe_fp8_act`. |
| `fused_gdn_norm_sig` | `bool` | `false / true` | **`on / on`** | `prod_on` | P3/P23 | `qwen4_hc_pre_fused_bf16.o` mode=1 (`-30` launches/barriers across 30 GDN layers). |
| `fused_qsa_norm_rope` | `bool` | `false / true` | **`on / on`** | `prod_on` | P3/P23 | `qwen4_hc_pre_fused_bf16.o` mode=2 (`-20` launches/barriers across 10 QSA layers). |
| `gdn_slim_split_v2` | `bool` | `false / false` | **`on`** / `off` | `prod_on` | **W4-R2** | `SLIM_FLAG_SPLIT_V2=2` (`grid={2,32,1}`, gated strictly `b_stride==1u`!): `+0.89%` (`362.08 t/s`, `0` diffs, `B=8` regression eliminated). |
| `gpu_sampler` | `bool` | `false / false` | `off / off` | `opt_in` | P3 | On-card greedy argmax / top-64 raw BF16 score D2H. |
| `index_share_for_mtp_iteration` | `bool` | `true / true` | `on / on` | `prod_on` | P6-05/07 | Reuse L39 sparse top-2048 index table across native MTP `K` steps. |
| `int4_kv_swizzled` | `bool` | `true / true` | `on / on` | `prod_on` | P3 | `-T` split-halves SWZ INT4 KV fast layout. |
| `mme_attn_fast_f8` | `bool` | `false / false` | **`off / off`** | **`nogo`** | P6-12 / P7 | Rejected in `set_kv` (`AUDIT_VET_P7_QWEN4.md`); experimental fast-FP8 interior tile. |
| `mme_moe_lossy_oracle_verified` | `bool` | `false / false` | `off / off` | `opt_in` | P3/P5 | Explicit fail-closed CLI gate for opt-in `(c2) per_nblk128` (`72/100 == 72/100` TF100 tie). |
| `moe_scale_mode` | `enum` | `ksplitk128fp8` | **`sram_bf16`** | `prod_on` | P3/P5 | Exact MME MoE block-scale mode (`sram_bf16` passed via `--moe-scale-mode sram_bf16`). |
| `prefill_chunk` | `u32` | `0 / 0` | **`0`** / `0` | `prod_on` | P6-32 / W5 | `0` = auto chunk sizing (lets TP1 `prefill_chunk_2048=on` raise `T>=8192` to `2048`). |
| `prmoe_ksplit` | `u32` | `1 / 1` | `1 / 1` | `safe` | P3 | Gate+Up `K`-split factor (`1..4`; must be `1` for `prmoe_gu_swiglu_fp8`). |
| `sram_hot_pin` | `bool` | `true / true` | `on / on` | `prod_on` | P6-35 | Pin hot BF16 weights in remaining free SRAM (skips FlashAttn window when `max_m < 128`). |
| `swz_f8` | `bool` | `false / false` | **`off / off`** | **`nogo`** | **P7 P0-2** | **KEEP OFF:** corrupts decode with `prepared_chain=off` (`cos=0.721`), loses `98.0 vs 109.1 t/s` with `on` (`max_err 36,079 vs 1.425`). |
| `wy_min_t` | `u32` | `64 / 64` | `64 / 64` | `safe` | P3/P6 | Minimum token count crossover for parallel WY GDN prefill (`>= 16`). |
| `wy_prefill` | `bool` | `true / true` | `on / on` | `prod_on` | P3/P6-04 | Parallel WY `C=64` GDN prefill (`18.09x` vs serial TPC; odd-tail split `P6-04`). |

---

### 4.2 GLM-5.3 TP4 Runner-Only Levers (`55` keys, `tools/banz_glm53_runner.cpp`)

| Lever Name | Type | Code Default | Prod GLM-5.3 TP4 | Tier | Receipt | Measured Impact / Role |
|---|---|---|---|---|---|---|
| `allow_experimental` | `bool` | `false` | `off` *(CLI-only)* | `opt_in` | W9 | CLI-flag-only (`--allow-experimental`; rejected via `--lever`/runtime in Wave 9). |
| `ar_deq_overlap` | `bool` | `false` | **`off`** | **`nogo`** | **W9** | **KEEP OFF (`W9-07`):** exact & 1,000-step soak clean, but `+42` outer `bars` (`5,788->5,830` at `C=16 q=8`) and stacked HTTP `W78` regressed `-3.1%..-7.8%` (Sec 5). |
| `batch16_qabs_oabs_mme` | `bool` | `false` | **`on`** | `prod_on` | **W8** | Batched `B=16` `q_abs/o_abs` MME (`p7.bzf1`): **`-330` MME descriptors/step, `+5.1%` SS fib `134.36`, `+4.0%` code `123.53`, `-388.5 ms` @ `11.9K` / `-501.4 ms` @ `23.1K` DSA, `0` diffs, `+0.08 GiB` (`5.98 GiB` free)!** |
| `batch_mla_absorb` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Batch `16*T` `M=1` absorbed MLA `q_abs/o_abs` into 16 `(T,256,512)` MMEs. |
| `batch_prefill_serve` | `bool` | `true` | `on` | `prod_on` | P6 | Batch concurrent prefill scheduling in `--serve-stdio`. |
| `cache_drafter_batch` | `bool` | `true` | `on` | `prod_on` | P3B/P6 | Cache batched DFlash2 drafter `PreparedChain` plans across steps. |
| `cache_roce_det_launch` | `bool` | `true` | `on` | `prod_on` | P6/W4 | Cache deterministic RoCEv2 FP32 reduce TPC launch descriptors. |
| `clear_thinking` | `bool` | `false` | **`off`** *(locked)* | `locked` | Owner Lock | Refused (`0.14 ms`) if set `true`; enforces always-thinking ON. |
| `cross_layer_mme_tpc_overlap` | `bool` | `true` | **`on`** | `prod_on` | P4/P5/P6 | Overlap FP8 dequant with `mHC`/`kv_b`/`sh_gu` MME (`-0.24..-0.29 ms`). |
| `det_roce_ar` | `bool` | `false` | **`on`** | `prod_on` | P6-17/W4 | Deterministic fixed-order FP32 RNE RoCEv2 reduce (`banz_roce_reduce_bf16.o`, `0` rank diffs, `80.3%` wire roof). |
| `device_route_sort` | `bool` | `false` | **`off`** | `opt_in` | P5 | Keep `false` for `19/19` `128/128` exact DFlash2 parity (`true` adds 1-ULP tie `fd=61/122`; opt-in pure `K=0`). |
| `device_route_sort_dn` | `bool` | `true` | `on` | `prod_on` | P2/P3 (T17) | Also set `flags=0x20` on `down_proj` when `device_route_sort=on`. |
| `dsa_cache_macro` | `bool` | `false` | **`on`** | `prod_on` | **W4** | Macro-chunk DSA plan caching: **`-572.6 ms` `attn_ms` (`-5.2%`), `-652.3 ms` `11.9K` prefill (`+3.9%`)**, `64/64` bit-exact. |
| `dsa_dbl_buf` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Double-buffered SRAM `MME\|\|TPC` overlap in 11-layer DSA indexer. |
| `dsa_mme_prefill` | `bool` | `false` | **`on`** | `prod_on` | **W5** | `banz_mme_dsa_softmax_bf16.o` bitmask-sparse MME DSA prefill: **`11.9K` `17.00 -> 9.92 s` (`1.71x`), `attn_ms 3.29x` faster (`4.89x` ch1)**, `100%` exact `T1`. |
| `dsa_mme_skip_empty` | `bool` | `false` | **`off`** | **`nogo`** | **W6** | **KEEP OFF `<= 36K`:** `0.0%` empty tiles across 5 prompts (`4K..35.9K`), `+4.1%` (`+1,914 ms`) scan overhead at `35.9K` (Sec 5). |
| `dsa_sram_bf16_attn` | `bool` | `true` | `on` | `prod_on` | P3B | Keep DSA sparse attention BF16 working tiles resident in 48 MiB SRAM. |
| `dsa_sram_indexer` | `bool` | `true` | `on` | `prod_on` | P3B | Keep DSA indexer scoring tiles resident in SRAM. |
| `epoch_snapshot` | `bool` | `true` | **`on`** | `prod_on` | P3/P6 | `PreparedChain` barrier-epoch snapshot (`-0.16..-0.25 ms/step`; `parse_kv` alias `enable_epoch_snapshot`). |
| `fast_conv_commit` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Single-launch 2D-strided TPC `conv1d` CoW commit + cached draft ctx. |
| `fast_fp8_deq_mode1` | `bool` | `true` | `on` | `prod_on` | P3 | Mode 1 fast FP8->BF16 dequant (`4.83x`). |
| `flash_exp2_mode` | `string` | `deg5` | `deg5` | `safe` | P6-13 | FlashAttn `exp2` polynomial (`deg5` 0-ULP default \| `deg4` \| `deg3_estrin`). |
| `fold_moe_sh_gu_deq` | `bool` | `true` | `on` | `prod_on` | P3B | Fold shared-expert gate+up FP8 dequant into MoE overlap barrier. |
| `fused_kda_onorm` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Fused `RMSNorm(128)*sigmoid(g2)` across 34 KDA layers (`glm53_mhc_kda_fused_bf16.o`). |
| `fused_kvq_scatter` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Single-launch cached paged scattered INT4 KV quant (`-11` syncs). |
| `fused_mhc_post_ms` | `bool` | `true` | **`on`** | `prod_on` | P6 | Mode-3 6-tensor fused mHC post + mean-square (`B=8 +1.4% -0.49 ms`, `B=16 +1.0% -0.55 ms`). |
| `fused_mla_tr` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Single-launch 3D BF16 transpose inside `batch_mla_absorb`. |
| `gen_dsa_sparse` | `bool` | `true` | `on` | `prod_on` | P5 P1#1 | Live sparse top-2048 DSA MLA for `kv_tot > 4096` (`15/15` exact cold needles `4K..32K`). |
| `glm_down_24box` | `bool` | `true` | `on` | `prod_on` | P6 | 24-TPC balanced box scheduling on MoE `down_proj` decode. |
| `glm_down_24box_verify` | `bool` | `false` | **`on`** | `prod_on` | **W4** | 24-TPC `down_proj` on `T=8` verify: **`-2.16 ms` MoE (`-9.8%`), SS code `+21.2%`, `11.9K T2 +13.8%`**. |
| `h2d_coalesce` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Coalesce per-step metadata H2D copies into 1 PDMA transfer. |
| `index_share_for_mtp` | `bool` | `true` | `on` | `prod_on` | P6 | Draft-only native MTP L45 sparse index sharing (lossless; alias `index_share_for_mtp_iteration`). |
| `index_share_verify` | `bool` | `false` | `off` | `opt_in` | P6 | Experimental verify-step index sharing (requires `allow_experimental=on`). |
| `kda_slim_split_v2` | `bool` | `false` | **`off`** | **`nogo`** | **W4** | **KEEP OFF:** slower everywhere (`B=1 -1.2%`, `q=1 +3.0%`, `q=8 +4.9%`, `spec -1.4%`; Sec 5). |
| `kda_vlm_fast` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | VLM-hoisted 16-tok chunked KDA recurrence (`3.0x`, `32x` fewer `exp/rsqrt`). |
| `kda_wy_delta_hilo` | `bool` | `false` *(multi-line)* | **`off`** | `opt_in` | **W10** | `banz_wy_prefill_ops_hilo_bf16.o` `flags\|=32` (`kWyFlagDeltaHilo`, requires `kda_wy_f32_aux=on`, `.text>=40,064 B`): BF16 hi+lo split of WY `Delta` with FP32 `dH_lo` and `O_intra_lo` residual passes (pending Node B silicon proof). |
| `kda_wy_f32_aux` | `bool` | `false` *(multi-line)* | **`off`** | `opt_in` | **W10** | `banz_wy_prefill_ops_hilo_bf16.o` `flags\|=16` (`kWyFlagF32Aux`, requires `kda_wy_f32_io=on`): keeps WY `U`, `O_intra` (and `O_intra_lo`) in FP32 using `{C,C,128,BF16,0,0,FP32}` BGEMMs (pending Node B silicon proof). |
| `kda_wy_f32_io` | `bool` | `false` *(multi-line)* | **`off`** *(hold)* | **`nogo`** | **W8** | Native `BF16->FP32` WY MME (`p7.bzf1`): `4/4` HTTP needles exact (`+16.4%` `11.9K`), **HOLD** because CLI `23.1K` unsplit tail missed `<|user|>` question (Sec 5). |
| `kda_wy_hilo_fp32` | `bool` | `false` | **`off`** *(hold)* | `opt_in` | **W6 / W7** | `banz_wy_prefill_ops_hilo_bf16.o` (#75): paired w/ `shared_tmpl=on` hits `3,582.5 t/s` pure prefill & `5/5` needles (`wy_bld 5,340->13.1 ms`), held OFF due to greedy divergence vs sequential KDA. |
| `kda_wy_shared_tmpl` | `bool` | `false` *(multi-line)* | **`off`** *(locked w/o hilo)* | **`locked`** | **W4 / W6 / W7** | **Refused while `kda_wy_hilo_fp32=off`** (W4 single-BF16 dropped `FABLE-74821`; Wave-7 permits pairing strictly with `kda_wy_hilo_fp32=on`, or explicit `BANZ_ALLOW_UNVERIFIED_WY_SHARED`). |
| `kv_seq_shard` | `bool` | `false` | `off` | `opt_in` | P6 | Scaffold-only 4x sequence-sharded MLA KV (not wired on live KV path). |
| `lossy_oracle_verified` | `bool` | `false` | `off` | `opt_in` | P3/P5 | Explicit fail-closed CLI gate for `(c2) per_nblk128` (`433.7 t/s @ B=16`, `72/100==72/100` TF100). |
| `mhc_ms_multi_tpc` | `bool` | `true` | `on` | `prod_on` | P6 | Multi-TPC `mhc_ms_bf16.o` mean-square reduction. |
| `mhc_sink_norm_f8` | `bool` | `false` | **`off`** | **`nogo`** | **W8** | `banz_glm53_mhc_sink_norm_f8.o`: `0` diffs, **`-3.1%..-6.7%` slower** (TPC compute outweighs 90 barriers saved; Sec 5). |
| `mla_attn_box1` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | 16-TPC `box={1,1,1}` on `mla_attn` (vs 4-TPC `box={4,1,1}`). |
| `mme_moe_scale_mode` | `enum` | `sram_bf16` | `sram_bf16` | `prod_on` | P3/P5 | Exact `sram_bf16` default (`(c1) per_exp_fp8` L44 banned; `(c2) per_nblk128` opt-in). |
| `moe_mla_overlap` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Hardware `MME\|\|TPC` overlap + multi-offset SRAM dequant (`T17` stacked: `+21%..+84%`). |
| `moe_verify_pin_tpc` | `bool` | `false` | **`off`** | **`nogo`** | **W9** | **HARD KEEP OFF (`W9-09`):** catastrophic `C=16 T=128` cliff (`step 174.73->272.90 ms`, `moe_42l 125.13->199.75 ms`, `ar_90 6.24->29.77 ms`, `spb16 390.11->213.44 agg t/s = -45.3%`; Sec 5). |
| `oncard_verify_max_batch` | `u32` | `32` | `32` | `safe` | P6 | Maximum batch `B` eligible for on-card verify path (`kGlm53MaxOncardVerifyBatch=32u`). |
| `prefill_interleave_slice` | `u32` | `256` | **`1024`** | `prod_on` | **W6** | Chunk slice under concurrent decode: `256 -> 1024` cuts `23K` `90 -> 23` slices (**`53.6 -> 25.50 s`, `2.10x` faster!**). |
| `prefill_seg_cache` | `bool` | `true` | `on` | `prod_on` | P4/P5 | Lightweight `seg_cache` for `T <= 2048` prefill chunks. |
| `prmoe_1box` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Exact 1-box-per-TPC scheduling on `banz_prmoe_f8mac_fast.o`. |
| `prmoe_expert_major` | `bool` | `false` | **`off`** | `opt_in` | **W10** | `banz_prmoe_expert_major_f8_bf16.o` (#79, 0-ULP vs `prmoe_f8mac_fast` `flags=0`): SLM stable counting sort + 4-class snake work scheduler + VLM K=128 replay for `64<=T<=128`, boot-gated `~10.51 MiB` `s_em_ws` (pending Node B silicon proof). |
| `prmoe_reg2_t8` | `bool` | `false` | **`off`** | **`nogo`** | **W4** | **KEEP OFF:** `-4.9%` `B=8` (`+1.80 ms`), `-4.6%` `B=16` (`+2.61 ms`), `-1.4%` `C=16 spec` (Sec 5). |
| `roce_skip_redundant_votes` | `bool` | `false` | **`off`** | `hold` | **W9** | **KEEP OFF in W9 rollout (`W9-08`):** clean isolated CLI win (`ar_90 -3.7%`, `11.9K -140 ms`, `spb16 +1.0%`, `0` `[ROCE WARN]`); pending isolated 1-arm HTTP check (Sec 5). |
| `roce_zero_copy_post` | `bool` | `true` | `on` | `prod_on` | P5 | Zero-copy RDMA post when `direct_scaleup_nic=on`. |
| `sampled_spec_verify` | `bool` | `false` | **`on`** | `prod_on` | W1 B2 / W5 | Exact position-keyed seeded speculative verify for `temperature > 0` requests. |
| `split_half_min_bytes` | `u32` | `262144` | `262144` | `safe` | P3 | Minimum bytes/rank (`256 KiB`) for `split_half_ar` pipelining. |
| `sram_hot_act` | `bool` | `true` | **`on`** | `prod_on` | P2/P3 (T17) | Pin hot decode activations + 2048-tok MLA KV deq in 48 MiB SRAM. |
| `uniform_tail_verify` | `bool` | `true` | `on` | `prod_on` | P3B | Uniform tail padding for batched verify chains. |
| `wy_prewarm` | `bool` | `false` | `off` | `opt_in` | P4/P5 | Init-time prewarm of WY plans (`off`: avoids post-WY SCAL pool starvation). |

*Note: `T17` = the 17 Pass-2/3 turbo levers whose combined ABAB gain on GLM-5.3 TP4 was measured at **`+21.0%` (`B=1`), `+45.8%` (`B=8`), `+71.0%` (`B=16`), `+83.7%` (`T=512` prefill)** (`P5_LIVE_GLM53_TP4_RECEIPT.md` Sec 3A).*

---

### 4.3 Qwen4 TP1 Runner-Only Levers (`35` keys, `tools/banz_qwen4_runner.cpp`)

| Lever Name | Type | Code Default | Prod Qwen4 TP1 | Tier | Receipt | Measured Impact / Role |
|---|---|---|---|---|---|---|
| `c5_causal_ver_suf` | `bool` | `false` | **`on`** | `prod_on` | **W4-R2** | `SharedM64` Stage-2 causal verify suffix (`0x40000`, `8x` fewer ops): **`-11.9 MiB` ECB, `128K` `93.1 t/s` (`+14.1%`), `260K` `66.9 t/s` (`+10.3%`)**. |
| `c5_fast_f8_interior` | `bool` | `false` | **`off`** | **`nogo`** | P23-R4 | **KEEP OFF:** experimental `banz_mme_attn_tile_fast_f8.o` interior tile (Sec 5). |
| `c5_shared_m64_verify` | `bool` | `false` | **`on`** | `prod_on` | P23-R2/R4 | 4-bit 256K `SharedM64` causal verify (`10/10` resident, `0 B` shadow, `11.78x` vs std `K=0` @ `128K`). |
| `depth2_enqueue` | `bool` | `false` | **`on`** | `prod_on` | P2/W5 | Runner mirror of `depth2_enqueue_ahead` (tight next-batch H2D enqueue). |
| `df2_draft_fused_norm` | `bool` | `false` | **`off`** | **`nogo`** | **W5** | **KEEP OFF:** **`-10.53%`** (`361.97 -> 323.86 t/s`, draft `2.204 -> 4.445 ms = 2.02x` slower; Sec 5). |
| `df2_early_ov_fused` | `bool` | `false` | **`on`** | `prod_on` | **W7 / W8** | **PROMOTED ON:** 0-ULP Mode-0 `SKIP_Q` fusion in verify L38/L39 `early_ov`: **`-15` TPC ops off `tag=verify` (`680->665`), `3,584/3,584` exact, W8 peaks `311.1` math / `324.6` `py_128` / `269.8` sampled / `657.9` `B=16`!** |
| `df2_fast_draft` | `bool` | `false` | **`on`** | `prod_on` | P23-R2/R4 | Coalesced H2D slab + 21-TPC 3-way split top-k + cached rollback (`-0.96 ms` draft, `331.3 -> 347.8 t/s`, `0` diff). |
| `df2_topk_merge_oncard` | `bool` | `false` | **`off`** | **`nogo`** | **W8** | **KEEP OFF:** `banz_df2_topk_merge_sel_bf16.o` (`0`-ULP exact `1,536/1,536`, but **`+0.123..+0.131 ms`/draft slower** on single-TPC serial scan; Sec 5). |
| `dflash2_tap` | `string` | `next_attn_hc` | `next_attn_hc` | `safe` | P3 | Target hidden tap point (`next_attn_hc` \| `mean_out`). |
| `force_mme_moe_oracle` | `bool` | `false` | `off` | `opt_in` | P3 | Diagnostic: bypass `min_T` crossover for 40L `T=5` MME MoE oracle. |
| `fused_moe_epilogue` | `bool` | `false` | **`on`** | `prod_on` | P3/P23 | `qwen4_hc_pre_fused_bf16.o` mode=0 (`-119` launches/barriers). |
| `hc_pre_mix_t8` | `bool` | `false` | **`off`** | **`nogo`** | **W8** | **KEEP OFF:** `banz_qwen4_hc_pre_mix_t8_bf16.o` (`+2.67%` @ `T==1`, but **`-15%..-24%` slower at `T>=8`** + shifts `fnv64` vs MME; Sec 5). |
| `incr_kv_deq` | `bool` | `true` | **`on`** | `prod_on` | W1/P3 | Per-layer incremental BF16 KV dequant (drops `kv_bkt` full-history churn). |
| `kv_deq_idx` | `bool` | `false` | **`on`** | `prod_on` | P23-R2/R4 | `banz_int4_kv_dequant_idx_bf16.o` (drops 20 `kv_dpatch` raw barriers -> `segs=1, raw=0`, `0`-ULP exact). |
| `kv_qpatch_coalesce` | `bool` | `false` | `off` | `opt_in` | P3 | Legacy strided KV quant patch (superseded by `kv_quant_idx=on`). |
| `kv_quant_idx` | `bool` | `true` | **`on`** | `prod_on` | W2/P23 | `banz_int4_kv_quant_idx_bf16.o` (`segs=11 -> 1`, `0`-ULP exact). |
| `mme_prefill_flash_resident` | `bool` | `false` | **`on`** | `prod_on` | P23-R4 | Resident reusable FlashAttn template cache (`64K 1.67x`, `128K 3.45x` `77.7 s`, `260K 3.81x` `909 -> 238 s`!). |
| `mme_prefill_flash_sm1p` | `bool` | `false` | **`off`** | **`nogo`** | W2 | **KEEP OFF:** single-pass Mode-2 softmax companion ELF (Sec 5). |
| `no_soset_churn` | `bool` | `false` | `off` | `opt_in` | P2 | `ALLOC_BARRIER_V2(alloc=0, rel=0)` diagnostic toggle. |
| `pchain_autosig` | `bool` | `true` | `on` | `prod_on` | P2 | TPC `QM_SYNC_OBJECT_ADDR` auto-signal in `PreparedChain`. |
| `pchain_dep_waits` | `bool` | `false` | **`on`** | `prod_on` | W2/P23-R4 | VA-range dependency-based waits (`-25.2%` `MON_ARM` packets). |
| `pchain_max_bars` | `u32` | `0` | `0` | `safe` | P2 | Cap chained barriers (`0` = full step). |
| `pchain_preload` | `bool` | `true` | `on` | `prod_on` | P2 | Shadow-register preload before `FENCE`. |
| `pchain_timeout_ms` | `u32` | `10000` | `10000` | `safe` | P2 | Compute-stream wait timeout in milliseconds. |
| `ple_overlap` | `bool` | `false` | `off` (`spec=on`) | `safe` | P3 | Batched 4x PDMA H2D + PLE prefetch overlap (alias `ple_host_pdma_overlap`). |
| `prefill_chunk_2048` | `bool` | `false` | **`on`** | `prod_on` | **W5** | Auto `chunk=2048` for `T>=8192` (`--prefill-chunk 0`): combined w/ shadow **`64K 27.9->21.8 s (3,010 t/s, 1.282x)`, `128K 77.9->58.4 s (2,242 t/s, 1.334x)`**, `31/31` bit-identical! |
| `prefill_fa_bf16_shadow` | `bool` | `false` | **`on`** | `prod_on` | **W5** | Linear BF16 KV shadow during prefill FlashAttn (skips per-Q-tile INT4 unpack; **`64K -3.50 s, 1.143x`**, guarded off w/ `--no-kv-deq-buf`). |
| `prefill_fused_ops` | `bool` | `false` | **`off`** | **`nogo`** | **W7** | **KEEP OFF:** `0` diffs (`31/31` @ `64K`, `29/29` @ `128K`), but **`-0.74%..-3.00%` slower** across cold/warm `64K` & `128K` (Sec 5). |
| `prefill_pool_trim` | `bool` | `false` | **`off`** | **`nogo`** | **W9** | **KEEP OFF (`W9-05`):** `8/8` exact `472916`, no repeat-prefill recovery (`64K +2.675->+2.865 s`, `128K +8.995->+9.090 s`) and **`-8.55%..-24.19%`** long-ctx decode regression (Sec 5). |
| `prmoe_f8mac_dedup_t8` | `bool` | `false` | **`off`** | **`nogo`** | P23-R4 | **KEEP OFF:** `-5.16%..-10.35%` (`+1.49..+2.08 ms`) slower at `T=8/16` (Sec 5). |
| `prmoe_f8mac_reg2_t8` | `bool` | `false` | **`off`** | **`nogo`** | **W4** | **KEEP OFF:** `-8.13%` `sb1_16`, `-10.1%` `B=8`, `-3.59%` `B=16` (Sec 5). |
| `qwen4_gdn_mega` | `bool` | `false` | **`on`** | `prod_on` | P23-R2/R4 | `banz_qwen4_gdn_mega_bf16.o` 5-in-1 GDN megakernel (gated `B==1 \|\| B>=16`: `+7.66%` `B=16`, `0` diff). |
| `qwen4_gdn_mega_v8` | `bool` | `false` | **`off`** | **`nogo`** | **W4** | **KEEP OFF:** `-1.92%` (`+0.372 ms`) slower on DF2 verify (`352.3 vs 359.2 t/s`; Sec 5). |
| `qwen4_gdn_mega_v8_v2` | `bool` | `false` | **`off`** | **`nogo`** | **W4** | **KEEP OFF:** `-2.94%` (`+0.580 ms`) slower on DF2 verify (`348.7 vs 359.2 t/s`; Sec 5). |
| `spec_sampled_verify` | `bool` | `true` | **`on`** | `prod_on` | W1/P23-R4 | Exact seeded sampling-compatible DFlash2/prompt-lookup verify (`sampled_spec_verify` on GLM). |
| `verify_sched_overlap` | `bool` | `false` | `off` | `opt_in` | **W4** | 0-ULP verify co-scheduling (`-0.01..-0.02 ms`, noise-floor `+0.04%..+0.06%`; kept `off` for simplicity). |

---

### 4.4 Qwen4 TP2/TP4 Runner-Only Levers (`12` keys, `tools/banz_qwen4_tp_runner.cpp`)

| Lever Name | Type | Code Default | Prod Qwen4 TP | Tier | Receipt | Measured Impact / Role |
|---|---|---|---|---|---|---|
| `cascade_attn_fp8` | `bool` | `false` | `off` | `safe` | P3 | BF16 (`2.127 ms/L` @ `16K`) beats FP8 (`2.280 ms/L`) on cascade attn. |
| `cascade_prefix_len` | `u32` | `0` | `0` | `safe` | P3 | Explicit shared prefix token count (`0` = auto/none). |
| `mme_attn_fp8` | `bool` | `true` | `on` | `prod_on` | P3 | Card-5 FP8 MME attn (`2.728 ms/L` @ `32K` vs `4.054 ms/L` BF16 @ `20K`). |
| `mme_attn_min_kv` | `u32` | `kQwen4MmeAttnDefaultMinKv` | default | `safe` | P3 | Minimum KV length threshold to switch to Card-5 tiled MME attention. |
| `mme_attn_tile` | `u32` | `0` | `0` | `safe` | P3 | Explicit MME attention tile size (`0` = auto largest fitting SRAM). |
| `qo_fwht` | `bool` | `true` | `on` | `prod_on` | P3/P6 | Alias of `qo_side_fwht` (rotate Q `+1`, inv-rotate O `-1`). |
| `roce_deterministic` | `bool` | `true` | **`on`** | `prod_on` | P7 W2 #8 | Deterministic fixed-order FP32 RNE RoCEv2 (`T=4K +5.2%`, `5,602 t/s`, `0` rank diffs; named `det_roce_ar` on GLM). |
| `split_half_ar_min_bytes` | `u32` | `262144` | `262144` | `safe` | P3 | Minimum bytes/rank (`256 KiB`) for `split_half_ar` (`split_half_min_bytes` on GLM). |
| `splitkv_force_splits` | `u32` | `0` | `0` | `safe` | P3 | Override Split-KV partition count (`0` = auto; `1..24`). |
| `splitkv_int4` | `bool` | `true` | `on` | `prod_on` | P3/P6 | Alias of `splitkv_int4_inline`. |
| `splitkv_l0_cache` | `bool` | `true` | `on` | `prod_on` | P3 | 256B L0 coalescing on packed INT4 KV loads. |
| `unify_dflash2_skv_splits` | `bool` | `true` | `on` | `prod_on` | P3/P6-38 | Unify Split-KV split counts during DFlash2 verify (eliminates token-60 1-ULP diff; requires `df2_ready`). |

---

### 4.5 Virtual `parse_kv` Aliases (`2` keys) & Key Env-Only Controls

- **Virtual non-canonical `parse_kv` aliases (`2` keys):**
  - `pure3bit` (`banz_qwen4_runner.cpp`, `banz_qwen4_tp_runner.cpp`): shorthand setting `kv_mode=pure3bit` (`3.125 b/elem`).
  - `wy_chunk` (`banz_glm53_runner.cpp`): shorthand alias for `wy_chunk_size`.
- **Key env-only controls (no `--lever` key):**
  - `BANZ_GLM53_DEVICE_SAMPLER` (`0`/`1`, **KEEP `0` / UNSET**, see Sec 5).
  - `BANZ_ALLOW_UNVERIFIED_WY_SHARED` (`0`/`1`, required alongside `kda_wy_shared_tmpl=on` safety bypass).
  - `BANZ_PREFIX_CACHE_MIB` (default `4096` in `deploy/glm53_nodeb_runner_wrap.sh`, host-RAM hybrid prefix checkpoint budget).
  - `BANZ_INCR_KV_DEQ_MAX_GIB` (Qwen4 TP1 incremental BF16 KV dequant arena cap).
  - `BANZ_RESET_ZERO_KV` (Qwen4 TP1/TP diagnostic KV zero-on-reset control).
  - `BANZ_SHUTDOWN_TIMEOUT_MS` (Qwen4 TP graceful shutdown deadline).
  - `BANZ_DAEMON_DSA_CTX` (GLM-5.3 daemon DSA context sizing override).

---

## 5. Proven NO-GO / Keep-OFF Levers (Silicon-Measured)

**NEVER re-enable these levers in production configs, deploy wrappers, or forged model profiles without a new Wave-7+ live silicon ABAB receipt proving both speedup AND exactness.**

| Lever / Env Var | Scope | Locked Value | Safety / Status | Silicon Receipt | Exact Reason & Measured Regression |
|---|---|---|---|---|---|
| **`dynamic_edma_wd_ctxt`** | Canonical (idx 32) | **`false`** | **`hw_fault_gated`** (no bypass) | `SILICON_GATES_PASS3_RECEIPT.md` (Gate C-WD) | Triggers `EDMA0..2_CORE HBW Read RRESP / Write BRESP` hardware faults due to missing companion Static QMAN `SRC/DST_BASE` setup. |
| **`static_qman_5edma`** | Canonical (idx 31) | **`false`** | NO-GO perf | Pass-3/4/6 live | **`-22%`** regression on live silicon; explicitly set `false` in both shipped `models/*.json`. |
| **`df2_draft_fused_norm`** | Qwen4 TP1 | **`false`** | NO-GO perf | `W5_QWEN4_CARD4_SILICON_RECEIPT.md` (Cut #3) | **`-10.53%`** end-to-end (`361.97 -> 323.86 t/s`), draft latency **`2.204 -> 4.445 ms` (`+2.24 ms`, `2.02x` slower!)**. Superseded by Wave-6 `df2_draft_fused_kernel=on` (`-0.100 ms/draft`). |
| **`prmoe_f8mac_grp`** *(+ `prmoe_grp8_decode`)* | Qwen4 TP1 & GLM-5.3 | **`false`** | NO-GO parity + perf | `W5_QWEN4_CARD4_SILICON_RECEIPT.md` (W5-R2) & Review Audit #2A P1-1 | On Qwen4: **`+0.05..+0.09 ms` slower** than `prmoe_gu_swiglu_fp8` alone AND **failed self-consistency** (`ARM_C_mh_256`: `k0=False, fd=186`). On GLM-5.3: deprecated with **no `flags=0x20` kernel attached**; only disables overlapped MoE & shared-expert fold at `T==1`. |
| **`prmoe_f8mac_reg2_t8`** | Qwen4 TP1 | **`false`** | NO-GO perf | `W4_QWEN4_CARD4_SILICON_RECEIPT.md` | Slower across every batch: **`-8.13%` `sb1_16` (`+1.690 ms`), `-10.1%` `B=8` (`+2.028 ms`), `-3.59%` `B=16` (`+1.018 ms`)** vs `banz_prmoe_f8mac_fast.o`. ELF remains shipped (`f8r2=1`), lever OFF. |
| **`prmoe_f8mac_dedup_t8`** | Qwen4 TP1 | **`false`** | NO-GO perf | `P23_R4_QWEN4_CARD4_FINALE_RECEIPT.md` | **`-5.16% .. -10.35%` (`+1.49 .. +2.08 ms`) slower** than `banz_prmoe_f8mac_fast.o` at `T=8/16`. VLM weight-cache traffic exceeds reuse savings at `E=256`. |
| **`prmoe_reg2_t8`** | GLM-5.3 TP4 | **`false`** | NO-GO perf | `W4_GLM53_NODEB_SILICON_RECEIPT.md` | Slower everywhere: **`B=8 +1.80 ms (-4.9%)`, `B=16 +2.61 ms (-4.6%)`, `T=8 moe_42l +0.20 ms`, `C=16 spec -1.4%` (`413.6 -> 407.9 t/s`)**. |
| **`kda_slim_split_v2`** | GLM-5.3 TP4 | **`false`** | NO-GO perf | `W4_GLM53_NODEB_SILICON_RECEIPT.md` | Bit-exact `128/128`, but slower everywhere: **`B=1 +0.22 ms (-1.2%)`, `kda_34l q=1 +3.0%`, `q=8 +4.9%`, `C=1 spec -1.4%`**. *(Contrast: GDN `gdn_slim_split_v2=on` gated to `b_stride==1u` IS a `+0.89%` win on Qwen4!)* |
| **`c5_fast_f8_interior`** *(+ `mme_attn_fast_f8`)* | Qwen4 TP1 / TP | **`false`** | NO-GO / rejected | `P23_R4_QWEN4_CARD4_FINALE_RECEIPT.md` & `AUDIT_VET_P7_QWEN4.md` | Experimental fast-FP8 interior tile (`banz_mme_attn_tile_fast_f8.o`); no benefit over exact full FP8 (`81.55 / 60.63 t/s` warm; `95.94 t/s` W5). `mme_attn_fast_f8` is rejected in `set_kv`. |
| **`mme_prefill_flash_sm1p`** | Qwen4 TP1 | **`false`** | Keep-OFF | `deploy/qwen4_nodea_runner_wrap.sh` / `kernels/MANIFEST.md` (#67) | Compact Wave-2 single-pass Mode-2 softmax companion (`banz_mme_prefill_flash_sm1p_bf16.o`). Kept OFF; full 2-pass exact BF16 `banz_mme_prefill_flash_bf16.o` + `prefill_fa_bf16_shadow=on` hits `3,010.38 t/s` @ `64K` without single-pass `m_hint` retry risk. |
| **`fused_hc_pre_mix`** | Canonical (idx 18) / Qwen4 | **`false`** | NO-GO parity | `P23_R4_QWEN4_CARD4_FINALE_RECEIPT.md` | Introduces `T==1` TPC vs `T>=2` MME 1-ULP tie flips breaking strict `0`-diff parity across `B=1 <-> T=8 <-> B=16` (and aborts if `w_up_T==0` on TP runner). |
| **`qwen4_gdn_mega_v8`** *(+ `qwen4_gdn_mega_v8_v2`)* | Qwen4 TP1 | **`false`** | NO-GO perf | `W4_QWEN4_CARD4_SILICON_RECEIPT.md` | `0` diffs, but slower on DF2 `T=8` verify: **`-1.92%` (`+0.372 ms`, `352.30 vs 359.21 t/s`)** for `v8` and **`-2.94%` (`+0.580 ms`, `348.65 vs 359.21 t/s`)** for `v8_v2`. *(Keep `qwen4_gdn_mega=on` gated to `B==1 \|\| B>=16` decode!)* |
| **`BANZ_GLM53_DEVICE_SAMPLER`** | GLM-5.3 env-only | **`0` / unset** | NO-GO perf | `W5_GLM53_NODEB_SILICON_RECEIPT.md` & `W6_GLM53_NODEB_SILICON_RECEIPT.md` | On `C=16 T=1.0`: **W5 steady `301.72 -> 289.66 t/s (-4.0%)`**; **W6 verify step `224.14 -> 236.09 ms (+12.0 ms/step)` slower** (`e2e 235.86 -> 228.93`). Host 4-way striped sampler is faster. |
| **`dsa_mme_skip_empty`** | GLM-5.3 TP4 | **`false`** | NO-GO `<= 36K` | `W6_GLM53_NODEB_SILICON_RECEIPT.md` | **`0.0%` empty tiles (`mme_skip=0`)** across all 5 real prompts (`4K, 11.9K, 23.1K, 27.0K, 35.9K`, incl. 20-domain diverse archive); adds **`+4.1%` (`+1,914 ms`)** host scan/stride overhead at `35.9K` (`414/414` bit-exact vs `off`). Revisit only for `bk=128` or `seq >= 64K`. |
| **`kda_wy_shared_tmpl`** *(unguarded, w/o `kda_wy_hilo_fp32`)* | GLM-5.3 TP4 | **`false`** | **3-layer locked** (accuracy defect) | `W4_GLM53_NODEB_SILICON_RECEIPT.md` | Wave-4 BF16 dropped needle digits (**`FABLE-74821` vs `FABLE-749281`!**) at `11.9K` and slashed HTTP `T2 acc` **`3.10 -> 1.70` (`T=0`) / `2.74 -> 1.25` (`T=1.0`)**. Refused in env, `parse_kv`, and model-spec loader. **Hold for Wave-7 unlock paired strictly with `kda_wy_hilo_fp32=on`.** |
| **`kda_wy_hilo_fp32`** *(alone, w/ `shared_tmpl=off`)* | GLM-5.3 TP4 | **`false`** *(W7)* | Hold (LRU thrash until paired) | `W6_GLM53_NODEB_SILICON_RECEIPT.md` | Fixes digit drop (**`5/5` exact `FABLE-749281`**) and cuts non-DSA `compute_ms` **`-31.4%`** (`4,130 -> 2,832 ms` @ `11.9K`), BUT wall is **`1.76-1.88x` slower** (`9.27 -> 17.42 s`, `wy_hits=0/204`, `+5,340 ms` rebuild) while `kda_wy_shared_tmpl=off`. |
| **`swz_f8`** | Qwen4 TP1 / TP | **`false`** | NO-GO accuracy + perf | `AUDIT_VET_P7_PERF_INQUISITOR.md` (`P0-2`) | Corrupts decode when `prepared_chain=off` (**`cos=0.721`**) and loses to `prmoe_f8mac` even with `prepared_chain=on` (**`98.0 vs 105.9-109.11 t/s`, `max_err 36,079 vs 1.425`**). |
| **`mme_prefill_flash_fp8`** | Canonical (idx 65) | **`false`** | NO-GO perf | `P5_LIVE_GLM53_TP4_RECEIPT.md` | **`1.83x` slower** FA on GLM (`51.0 vs 27.9 ms` @ `2K`, `204.2 vs 111.4 ms` @ `8K`) and **`2.4x` slower** on Qwen4 vs exact BF16 FlashAttention. |
| **`mhc_sink_norm_f8`** | GLM-5.3 TP4 | **`false`** | NO-GO perf | `W8_GLM53_NODEB_SILICON_RECEIPT.md` (Part A) | `0` diffs (`100%` bit-exact), but **`-3.1%..-6.7%` slower** on every deterministic test (`SS fib -3.8%`, `SS code -3.5%`, `post-11K -6.7%`, `C=16 -3.1%` `+6.91 ms`); TPC compute outweighs 90 barriers saved. |
| **`kda_wy_f32_io`** | GLM-5.3 TP4 | **`false`** | Hold (23K tail) | `W8_GLM53_NODEB_SILICON_RECEIPT.md` (Part C) | Native `BF16->FP32` WY MME (`p7.bzf1`): `4/4` HTTP needles exact (`+16.4%` `11.9K`, `3,554 t/s` pure), **HOLD** because CLI `23.1K` unsplit tail missed `<|user|>` question (`4/5`). |
| **`hc_pre_mix_t8`** | Qwen4 TP1 | **`false`** | NO-GO perf + parity | `W8_QWEN4_CARD4_SILICON_RECEIPT.md` (Part A) | `+2.67%` (`118.99 -> 122.17 t/s`) at `T==1`, but **`-15%..-24%` slower at `T >= 8`** (`+3.67 ms` `T=8`, `+8.01 ms` `T=16`, `B=8 -18.07%`, `B=16 -24.41%`, sampled DF2 `-18%..-39%`) AND shifts `fnv64` (`0x335a... -> 0x5679...`) vs MME. |
| **`df2_topk_merge_oncard`** | Qwen4 TP1 | **`false`** | NO-GO perf | `W8_QWEN4_CARD4_SILICON_RECEIPT.md` (Part B) | `100%` `0`-ULP exact (`1,536/1,536` tokens), but **`+0.123..+0.131 ms`/draft slower (`+4.9%..+6.0%`)** on single-TPC serial scan (`-0.56%..-0.78%` greedy, `-0.93%..-0.95%` sampled). |
| **`prefill_fused_ops`** | Qwen4 TP1 | **`false`** | NO-GO perf | `W7_QWEN4_CARD4_SILICON_RECEIPT.md` (Part A) | `0` diffs (`31/31` @ `64K`, `29/29` @ `128K`, `8/8` passkey `472916`), but **`-0.74%..-3.00%` slower** across cold/warm `64K` (`21.67->22.34 s`) and `128K` (`58.38->59.67 s`). |
| **`prefill_pool_trim`** | Qwen4 TP1 (`W9-05`) | **`false`** | NO-GO perf | `W9_QWEN4_CARD4_SILICON_RECEIPT.md` (Part 2A) | `8/8` verbatim exact `472916`, but zero repeat-prefill recovery (`64K +2.675->+2.865 s`, `128K +8.995->+9.090 s`) and **`-8.55%..-24.19%`** long-ctx decode slowdown (`64K` R2 `157.09->140.25`, `128K` R1 `74.44->56.43`, R2 `105.98->96.92 t/s`). |
| **`pchain_dep_waits`** *(GLM-5.3 ONLY!)* | GLM-5.3 TP4 (`W9-06`) | **`false`** *(GLM)* / **`true`** *(Q1)* | NO-GO perf *(GLM only)* | `W9_GLM53_NODEB_SILICON_RECEIPT.md` | Elided `0` `op_waits` and only `1-2` `mon_arms` (`10->8` CLI, `12->11` HTTP) while raising `ibars` by **`+42`**, slowing CLI `code -4.8%`, `spb16 -3.9%` (`390.1->374.8`), and HTTP `fib`/`post-11K`. *(Contrast: **PROMOTED ON** on `banz_qwen4_runner`, `-25.2%` `MON_ARM` packets!)* |
| **`ar_deq_overlap`** | GLM-5.3 TP4 (`W9-07`) | **`false`** | NO-GO perf | `W9_GLM53_NODEB_SILICON_RECEIPT.md` | Exact & 1,000-step `B=1` + 100-step `B=16` soak clean (`0` hangs), but added **`+42` outer `bars`** (`5,788->5,830` at `C=16 q=8`) and stacked HTTP `W78` regressed **`-3.1%..-7.8%`** (`fib 135.15->127.92`, `post-11K 152.60->140.77`, `11.9K 9,356->9,860 ms`). |
| **`roce_skip_redundant_votes`** | GLM-5.3 TP4 (`W9-08`) | **`false`** | Hold (1-arm HTTP pending) | `W9_GLM53_NODEB_SILICON_RECEIPT.md` | Clean isolated CLI win (`ar_90 6.237->6.007 ms [-3.7%]`, `spb16 390.11->393.84 [+1.0%]`, `11.9K 9,004->8,864 ms [-140 ms]`, `roce_det_runtime_failed=0`), kept `off` in Wave-9 rollout pending isolated 1-arm HTTP check (HTTP only ran stacked with `W9-07`). |
| **`moe_verify_pin_tpc`** | GLM-5.3 TP4 (`W9-09`) | **`false`** | **HARD NO-GO perf** | `W9_GLM53_NODEB_SILICON_RECEIPT.md` | Catastrophic `C=16 T=128` cliff: `prof_c16q8 step 174.73->272.90 ms` (**`1.56x` slower**), `moe_42l 125.13->199.75 ms` (`1.60x`), `ar_90 6.24->29.77 ms` (`4.77x` rank skew), **`spb16 390.11->213.44 agg t/s` (`-45.3%`!)**. |

*Resolved prior lock:* `system_prefix_checkpoint` on `banz_qwen4_runner` was closed and **PROMOTED ON** in Wave 9 after fixing the `fast_mme` UAF (`W9_QWEN4_CARD4_SILICON_RECEIPT.md`: `16/16` stress across `32K/B=4` & `131K/B=16`, `5/5` HTTP multi-point SSE, `51.76x` brand-new 22K session `6,304.1 -> 121.8 ms`, `0` faults).

---

## 6. Cross-Codebase Registry Parity Gaps (Tracked for Wave 8)

Read-only audit across `engine/`, `server/`, `tools/`, `models/`, `deploy/`, and `bench_results/` identified **10 exact gaps** to close in Wave 8 (outside Wave-7 read-only scope):

1. **Canonical registry promotion backlog (`146` non-canonical runner keys):** `engine/src/speed_levers.cpp` and `server/src/speed_levers.rs` hold `76` levers, while the 3 runners expose `146` additional distinct keys (including Wave-7/8 levers and **`28+` Wave 1..8 promoted production winners**: `prepared_chain`, `enable_epoch_snapshot`, `prmoe_f8mac`, `prmoe_gu_swiglu_fp8`, `df2_fast_draft`, `df2_draft_fused_kernel`, `df2_early_ov_fused`, `batch16_qabs_oabs_mme`, `system_prefix_checkpoint`, `qwen4_gdn_mega`, `gdn_slim_split_v2`, `kv_quant_idx`, `kv_deq_idx`, `incr_kv_deq`, `mme_prefill_flash_resident`, `prefill_fa_bf16_shadow`, `prefill_chunk_2048`, `c5_shared_m64_verify`, `c5_tok_major_vec_sc`, `c5_causal_ver_suf`, `pchain_dep_waits`, `dsa_cache_macro`, `dsa_mme_prefill`, `glm_down_24box_verify`, `fused_mhc_post_ms`, `cross_layer_mme_tpc_overlap`, `prefill_interleave_slice`, `sampled_spec_verify`, `det_roce_ar`, `roce_min_bytes`).
2. **3 promoted canonical levers still tagged `Experimental` in `speed_levers.{cpp,rs}`:** `prefix_prefill_skip` (idx 40), `direct_scaleup_nic` (idx 44), and `mme_prefill_flash_attn` (idx 64). Promoting them to `Safe` removes `--allow-experimental` from `deploy/glm53_nodeb_runner_wrap.sh` and lets them live directly inside `"levers"`.
3. **1 semantic collision (`prmoe_swz_f8`, idx 14):** Means `prmoe_f8mac` (good kernel) on GLM-5.3 (`true`) vs `swz_f8` (corrupting kernel, `P0-2`) on Qwen4 (`false`). Split/deprecate cleanly in Wave 8.
4. **9 divergent runner naming pairs (GLM-5.3 vs Qwen4):** `sampled_spec_verify` vs `spec_sampled_verify`; `det_roce_ar` vs `roce_deterministic`; `epoch_snapshot` vs `enable_epoch_snapshot`; `index_share_for_mtp` vs `index_share_for_mtp_iteration`; `prmoe_reg2_t8` vs `prmoe_f8mac_reg2_t8`; `mme_moe_scale_mode` vs `moe_scale_mode`; `lossy_oracle_verified` vs `mme_moe_lossy_oracle_verified`; `fast_fp8_deq_mode1` vs `fast_fp8_dequant`; `flash_exp2_mode` vs `flash_exp2_poly` (plus `split_half_min_bytes` vs `split_half_ar_min_bytes`).
5. **4 canonical default drifts vs silicon truth:** `static_qman_5edma` (def `true`, NO-GO `-22%`), `fused_hc_pre_mix` (def `true`, NO-GO on Qwen4), `prmoe_swz_f8` (def `true`, NO-GO on Qwen4), `kda_prefill_causal` (def `true`, OFF on GLM-5.3 until W7 `hilo+shared_tmpl`).
6. **C++ `EngineLevers` defaults lag `deploy/*_runner_wrap.sh`:** `27` promoted Wave 3..6 flags still default `false` in C++ runner structs and depend on wrapper `--lever` overrides (`prmoe_gu_swiglu_fp8`, `df2_draft_fused_kernel`, `dsa_mme_prefill`, `dsa_cache_macro`, `glm_down_24box_verify`, `prefill_fa_bf16_shadow`, `prefill_chunk_2048`, `gdn_slim_split_v2`, `c5_shared_m64_verify`, `c5_tok_major_vec_sc`, `c5_causal_ver_suf`, `kv_deq_idx`, `qwen4_gdn_mega`, `df2_fast_draft`, `mme_prefill_flash_resident`, `pchain_dep_waits`, `fused_moe_epilogue`, `fused_gdn_norm_sig`, `fused_qsa_norm_rope`, `fused_swiglu_f8`, `lm_head_fp8`, `det_roce_ar`, `sampled_spec_verify`, `barrier_collapse`, `b2b_no_fence`, `raw_fence_spin`, `depth2_enqueue`).
7. **Qwen4 TP2/TP4 runner lags Qwen4 TP1:** `banz_qwen4_tp_runner.cpp` lacks `16` TP1-only Wave 2..6 levers (`prmoe_gu_swiglu_fp8`, `df2_draft_fused_kernel`, `df2_fast_draft`, `qwen4_gdn_mega`, `kv_quant_idx`, `kv_deq_idx`, `incr_kv_deq`, `mme_prefill_flash_resident`, `prefill_fa_bf16_shadow`, `prefill_chunk_2048`, `c5_shared_m64_verify`, `c5_causal_ver_suf`, `pchain_dep_waits`, `fused_moe_epilogue`, `fused_swiglu_f8`, `spec_sampled_verify`), requiring top-level `tp1_runner_levers`.
8. **Stale `models/schema.json`:** Still documents `64` levers (`0..63`, missing `64..75`), lacks `"qsa_3tensor_index_qk_proj"` in `sparse_indexer.kind` enum, and omits optional `runner_levers` / `tp1_runner_levers` properties. (`tools/banz_forge.py` includes a read-only schema-v1 compat allowlist until `models/schema.json` is bumped.)
9. **`--list-levers` output format mismatch:** `banz_glm53_runner --list-levers` prints `1` JSON line; `banz_qwen4{,_tp}_runner --list-levers` prints `80` lines (`76` canonical + `4` P6 extensions, omitting newer W4..W6 runner levers).
10. **Prior `SPEED_LEVERS.md` doc drift (CLOSED in this update):** Previously stuck at `64` levers (`53/10/1`), missed `64..75`, had 4 stale safety classes (`sub4_weight_unpack`, `dflash2_early_tap_overlap`, `cascade_prefix_attn`, `split_half_mme_ar`), listed `static_qman_5edma=on`, and documented `0` of `146` runner levers. *(Also note `bench_results/auto_profile_lookup.json` `levers` maps currently mix diagnostic telemetry fields like `barriers`, `ccb_gpu_ms`, `source_log`, `tag` alongside real lever keys: `100` distinct keys across `54` decode / `46` prefill winners.)*

---

## 7. Shipped Wave-9 Production Profiles (`models/*.json` + `deploy/*.sh` + Server, `78`-Lever 1:1 Registry)

### 7.1 Qwen4-35B-A3B (`models/qwen4_35b_a3b.json` + `deploy/qwen4_nodea_runner_wrap.sh`, Node A DP4 `4x TP1`)
- **Headline Wave-9 silicon metrics (`W9_QWEN4_CARD4_SILICON_RECEIPT.md`):** **`324.67 t/s` `py_128` mean (`324.70` peak, NEW ALL-TIME PEAK!)**, **`312.46 t/s` `sb1_16` (`ver=15.407 ms`, NEW PEAK!)**, **`310.96 t/s` math (`mh_256`)**, **`246.46 t/s` `fb_384`**, **`657.65 t/s` `B=16` `df2` `sum_dec` (`144/144` ramp exact, `7` `tag=decode` PCHAIN builds)**, **`51.76x` brand-new 22K HTTP session Turn-1 (`6,304.1 -> 121.8 ms`, `99.94%` hit)**, **`49.64x` 2nd cross-repo session (`127.0 ms`)**, **`80.29%` cross-repo `ckpt1=17,715` hit (`1,852.5 ms`, `3.66x` vs W8.1)**, **`35.68x` Turn-2 continuation (`176.7 ms`)**.
- **Promoted Wave 5..9 `tp1_runner_levers`:** `prefill_chunk=0`, `prefill_fa_bf16_shadow=true`, `prefill_chunk_2048=true`, `prmoe_gu_swiglu_fp8=true`, `df2_draft_fused_kernel=true`, `df2_early_ov_fused=true` *(W7/W8)*, **`system_prefix_checkpoint=true`** *(W9: `fast_mme` UAF 100% closed, `16/16` stress + `5/5` HTTP PASS, raised `16`-entry prefix cap)*.
- **Locked OFF in `tp1_runner_levers` / wrapper:** `df2_draft_fused_norm=off`, `df2_topk_merge_oncard=off` *(W8)*, `hc_pre_mix_t8=off` *(W8)*, `prefill_fused_ops=off` *(W7)*, **`prefill_pool_trim=off`** *(W9-05)*, `prmoe_f8mac_grp=off`, `prmoe_f8mac_reg2_t8=off`, `prmoe_f8mac_dedup_t8=off`, `c5_fast_f8_interior=off`, `mme_prefill_flash_sm1p=off`, `fused_hc_pre_mix=off`, `swz_f8=off`, `cascade_prefix_attn=off`, `static_qman_5edma=off`, `sub4_weight_unpack=off`, `fp6_weight_unpack=off`, `dynamic_edma_wd_ctxt=off`.

### 7.2 GLM-5.3-Flash (`models/glm53_flash.json` + `deploy/glm53_nodeb_runner_wrap.sh`, Node B `TP4` Direct RoCEv2, `p7.bzf1`, STRICT MODE)
- **Strict mode restored (NO `--allow-experimental`!) & MME cache (`p7.bzf1`):** `W9-04` promoted `prefix_prefill_skip`, `direct_scaleup_nic`, and `mme_prefill_flash_attn` to `Safe` in `speed_levers.{cpp,rs}` (`78` canonical levers); `deploy/glm53_nodeb_runner_wrap.sh` runs cleanly with `allow_experimental=false`.
- **Headline Wave-9 silicon metrics (`W9_GLM53_NODEB_SILICON_RECEIPT.md`):** **`135.15 t/s` SS `T=0 fib` (NEW ALL-TIME HTTP RECORD!)**, **`124.17 t/s` SS `T=0 code` (NEW RECORD!)**, **`152.60 t/s` post-11K `T=0 fib` (`sm=6.517 ms`, NEW RECORD!)**, **`9,355.6 ms` (`1,267.9 t/s`) `11.9K` cold T1 / `594.8 ms` T2 warm**, **`471.08 t/s` `C=16 T=0` steady (`366.04` e2e)**, **`31.5x` W8.1 brand-new-session Turn-1 (`14.43 s -> 458 ms`, `99.94%` cached)**.
- **Promoted Wave 4..9 `runner_levers`:** 16 of 17 Pass-2/3 turbo levers ON (`device_route_sort=false` for exact DFlash2 parity!), `enable_epoch_snapshot=true`, `cross_layer_mme_tpc_overlap=true`, `fused_mhc_post_ms=true`, `glm_down_24box_verify=true`, `dsa_cache_macro=true`, `dsa_mme_prefill=true`, `prmoe_gu_swiglu_fp8=true`, `df2_draft_fused_kernel=true` *(W7)*, `system_prefix_checkpoint=true` *(W7/W8/W8.1)*, `batch16_qabs_oabs_mme=true` *(W8, `p7.bzf1`)*, `direct_scaleup_nic=true`, `det_roce_ar=true`, `sampled_spec_verify=true`, `prefill_interleave_slice=1024`, `wy_chunk_size=16`.
- **Locked OFF:** **`pchain_dep_waits=off`** *(W9-06)*, **`ar_deq_overlap=off`** *(W9-07)*, **`roce_skip_redundant_votes=off`** *(W9-08 hold)*, **`moe_verify_pin_tpc=off`** *(W9-09 hard NO-GO)*, `mhc_sink_norm_f8=off` *(W8)*, `kda_wy_f32_io=off` *(W8 hold)*, `adaptive_spec_depth=off`, `device_route_sort=off`, `prmoe_f8mac_grp=off`, `prmoe_reg2_t8=off`, `kda_slim_split_v2=off`, `kda_prefill_causal=off`, `kda_wy_hilo_fp32=off`, `kda_wy_shared_tmpl=off`, `dsa_mme_skip_empty=off`, `BANZ_GLM53_DEVICE_SAMPLER` unset/`0`, `clear_thinking=false`, `static_qman_5edma=off`, `sub4_weight_unpack=off`, `fp6_weight_unpack=off`, `dynamic_edma_wd_ctxt=off`.

### 7.3 Server (`banz-f1-server`) & DP4 Router Promoted Controls (Wave 7 / 8 / 9)
- **Live context-length ceiling (`--max-context-tokens 131072`, Wave 9):** Clamps advertised `/v1/models` `context_length`, `/v1/engine/status` `max_context_tokens`, KV pool sizing, and prompt-length guards downward to the runner's live `131,072`-token arena cap (eliminates `[1m]` auto-compaction overflow past `131K`).
- **GLM effort floor (Finding #15, Wave 9):** `banz-f1-server` rejects both `off` and `low` on GLM-5.3-Flash (`high` / `max` only); `codex-local` `reasoning_level.Policy.utility` defaults to `high`.
- **Multi-point `sys_ckpt_ends` (Wave 8.1):** Emits exact BPE-safe `[ckpt1, ckpt2]` token boundaries (end of `system+tools` + end of leading `<system-reminder>`/`cache_control` block) for cross-repo and same-repo cold-start hits.
- **Auto concurrent prefill budget (`--prefill-budget-tokens 0`, default auto):** Emits **`2048`-token slices when solo** and automatically drops to **`1024`-token slices when decode requests are active**. Measured on GLM-5.3 `23K + 2 concurrent decode` (`W7_GLM53_NODEB_SILICON_RECEIPT.md`): **`itl_p95: 2,778.4 -> 1,527.1 ms` (`1.82x` tighter, `-45.0%`)**, **`itl_max: 3,267.7 -> 1,733.9 ms` (`1.88x` tighter, `-46.9%`)**, `23K` TTFT `27.62 s` (`1.94x` vs legacy `53.6 s` `256`-slice).
- **DP4 Router two-tier `system+tools` prefix affinity (`banz-f1-qwen4-dp4-router`):** Routes incoming sessions first on full session prefix affinity, then falls back to shared `system+tools` boundary hash affinity before least-loaded dispatch; exports **`system_prefix_hits_total`** telemetry counter on `/metrics`.

---

## 8. How `banz_forge.py` Auto-Selects Levers for Any New Model

`tools/banz_forge.py` implements **`recommend_lever_profile(spec, tp=None)`** using **pure architecture attributes (ZERO hardcoded model names**; renaming `model_id` / `family` / `hf_reference.model_type` yields the exact same lever profile!).

| Detected `ModelSpec` Property | Canonical `"levers"` Effect | Runner Profile Effect (`tp1_runner_levers` / `tp4_runner_levers`) | Promoted Kernels Wired (`78`-Source Map) |
|---|---|---|---|
| **Always (permanent locks + defaults)** | `enforce_4bit_kv_policy=true`, `kv_mode="int4"`, `qo_side_fwht=true`, `sub4_weight_unpack="off"`, `fp6_weight_unpack="off"`, `dense_fp8_143=true`, `lm_head_fp8_143` (`true` default for FP8 `lm_head`, `false` for BF16 / tied / MLA-BF16 packs), `preserve_thinking=true`, `reasoning_effort="high"`, `dynamic_edma_wd_ctxt=false`, `static_qman_5edma=false`, `tpc_two_boxes=false`, `fused_hc_pre_mix=false`, `decode_compact_elfs=true`, `slim_decode_swiglu_elf=true`, `slim_decode_splitkv_short=true` | `prepared_chain=true`, `enable_epoch_snapshot=true`, `mme_prefill_flash_attn=true`, `mme_prefill_flash_fp8=false`, `prefix_prefill_skip=true`, `mme_moe_scale_mode="sram_bf16"` (MLA) / `moe_scale_mode="sram_bf16"` (non-MLA); `system_prefix_checkpoint=true` (both MLA/KDA & Qwen4 TP1 as of Wave 9); **`prefill_fused_ops=false`** & **`prefill_pool_trim=false`** (TP1); every bag filtered strictly to target runner's accepted `set_kv`/`parse_kv` keys, with runner-applicable NO-GO locks emitted first | `banz_mme_prefill_flash_bf16.c`, `banz_decode_slim_swiglu_f8.c`, `banz_decode_slim_splitkv_bf16.c`, `turboquant_fwht_bf16.c`, `banz_int4_kv_quant_idx_bf16.c`, `banz_int4_kv_dequant_idx_bf16.c` |
| **`attention`: MLA (`kv_lora_rank > 0`)** | `splitkv_int4_inline=false`, `mme_longctx_attn=false`, `dflash2_early_tap_overlap=false` | `batch_mla_absorb=true`, **`batch16_qabs_oabs_mme=true`** *(W8, `p7.bzf1`)*, **`system_prefix_checkpoint=true`** *(W7/W8)*, `fused_mla_tr=true`, `fused_kvq_scatter=true`, `mla_attn_box1=true`, `sram_hot_act=true`, `fwht_kv=true`, `cross_layer_mme_tpc_overlap=true` | `mla_dsa_attn_decode_bf16.c`, `banz_splitkv_int4_attn_bf16.c` |
| **`attention`: GQA / SparseGQA / Sliding** | `splitkv_int4_inline=true`, `mme_longctx_attn=(max_pos>=32768)` | TP1: `mme_prefill_flash_resident=true`, `prefill_fa_bf16_shadow=true`, `prefill_chunk=0`, `prefill_chunk_2048=true`, **`prefill_fused_ops=false`**, **`prefill_pool_trim=false`**, **`system_prefix_checkpoint=true`** *(W9)*, `incr_kv_deq=true`, `kv_quant_idx=true`, `kv_deq_idx=true`, `c5_shared_m64_verify=true`, `c5_causal_ver_suf=true`, `c5_tok_major_vec_sc=(num_kv_heads==2)`, `pchain_dep_waits=true`, `fused_qsa_norm_rope=rope_enabled` | `banz_mme_attn_tile_bf16.c`, `banz_splitkv_int4_attn_bf16.c`, `rope_neox_head_bf16.c`, `banz_megafused_norm_rope_f8.c` |
| **`sparse_indexer.enabled`** | `batched_dsa_indexer_mme=true` | MLA+DSA: `dsa_dbl_buf=true`, `dsa_sram_indexer=true`, `dsa_sram_bf16_attn=true`, `dsa_cache_macro=true`, `dsa_mme_prefill=true`, **`dsa_mme_skip_empty=false`**, `gen_dsa_sparse=true`, `index_share_for_mtp=true` | `indexer_score_bf16.c`, `dsa_kpool_topk_bf16.c`, `dsa_kpool_softmax_bf16.c`, `banz_mme_dsa_softmax_bf16.c`, `layer_norm_bf16.c` |
| **`recurrent.kind == "KDA"`** | **`kda_prefill_causal=false`** | `kda_vlm_fast=true`, `fused_kda_onorm=true`, `fast_conv_commit=true`, **`wy_chunk_size=16`**, **`kda_slim_split_v2=false`**, **`kda_wy_hilo_fp32=false`**, **`kda_wy_shared_tmpl=false`**, **`kda_wy_f32_io=false`** *(W8 hold)* | `kda_recurrent.c`, `banz_decode_slim_kda_bf16.c`, `glm53_mhc_kda_fused_bf16.c`, `banz_wy_prefill_ops_bf16.c`, `banz_wy_prefill_ops_hilo_bf16.c` |
| **`recurrent.kind == "GDN"`** | `gdn_diag_inv16=true` | `wy_prefill=true`, **`wy_chunk_size=64`**, `wy_min_t=64`, `fused_gdn_norm_sig=true`, `gdn_slim_split_v2=true` (`b_stride==1u`), TP1 `qwen4_gdn_mega=true` (`B==1\|\|B>=16`), **`qwen4_gdn_mega_v8=false`** | `gdn_recurrent.c`, `gdn_diag_inv16_bf16.c`, `banz_decode_slim_kda_bf16.c`, `banz_qwen4_gdn_mega_bf16.c`, `banz_wy_prefill_ops_bf16.c` |
| **`ffn.moe.enabled`** | `prmoe_fp8_act=true`, `prmoe_grp8_decode=false`, `prmoe_swz_f8=is_mla`, `mme_grouped_moe_prefill=true`, `mme_grouped_moe_decode=false` | `prmoe_f8mac=true`, `prmoe_1box=true`, `prmoe_gu_swiglu_fp8=true`, `fused_swiglu_f8=true`, `moe_ecb_template_patch=true`, `swz_f8=false`, **`prmoe_f8mac_grp=false`**, **`prmoe_f8mac_reg2_t8=false`**, **`prmoe_f8mac_dedup_t8=false`**, **`prmoe_reg2_t8=false`**, **`device_route_sort=false`** | `banz_prmoe_f8mac_fast.c`, `banz_prmoe_f8mac_gu_swiglu_fp8.c`, `banz_swiglu_f8quant_bf16.c`, `banz_moe_mme_ops_bf16.c` |
| **`residual.kind == "mHC"`** | `fused_hc_post_norm=true`, **`fused_hc_pre_mix=false`** | Sinkhorn (`iters>0`): `fused_mhc_post_ms=true`, `mhc_ms_multi_tpc=true`, **`mhc_sink_norm_f8=false`** *(W8)*. Low-rank (`iters==0`): `fused_moe_epilogue=true`, **`hc_pre_mix_t8=false`** *(W8)* | `mhc_sinkhorn_f32.c`, `mhc_collapse_bf16.c`, `mhc_ms_post_bf16.c`, `banz_fused_norm_hc_f8.c`, `banz_glm53_mhc_sink_norm_f8.c`, `qwen4_hc_post_norm_fused_bf16.c`, `qwen4_hc_pre_fused_bf16.c`, `banz_qwen4_hc_pre_mix_t8_bf16.c` |
| **`engram_host_prefetch.enabled`** | `ple_host_pdma_overlap=true`, `ple_conv_spec_rollback=(has_engram and is_spec)` | `ple_overlap=true` (when accepted by runner) | `engram_gate_fuse_bf16.c`, `qwen4_ple_gate_bf16.c`, `qwen4_ple_conv1d_d3_bf16.c` |
| **`decode_loop.speculation`** | `drafter_mode` (`dflash2` > `mtp` [if `native_mtp>0`] > `dspine2` > `prompt_lookup` > `off`), `adaptive_spec_depth=(tp<4)`, `prompt_lookup_spec=true`, `batched_drafter_oncard=true` | `df2_fast_draft=true` (TP1), **`df2_draft_fused_kernel=true`** (TP1 **AND** MLA TP4!), **`df2_early_ov_fused=true`** (GQA TP1, W7/W8), **`df2_draft_fused_norm=false`** (TP1), **`df2_topk_merge_oncard=false`** (TP1, W8), `spec_sampled_verify=true` / `sampled_spec_verify=true`, `glm_down_24box_verify=(is_mla and is_moe and is_spec)`, optional `--dflash2-dir "${DFLASH2_DIR}"` when `dflash2` supported | `banz_df2_draft_fused_bf16.c`, `banz_df2_topk_merge_sel_bf16.c`, `dflash2_conv_bf16.c`, `dflash2_selector_bf16.c`, `dspine2_ops_bf16.c`, `mtp_verify_advance_bf16.c` |
| **`tp >= 2` (TP2 / TP4 / TP8)** | `fast_ar_shm=true`, `pdma_tx_bf16_add=true`, `split_half_mme_ar=true`, `hugepages_dma=(tp>=4)` | `direct_scaleup_nic=true` *(Safe as of W9-04; strict mode with NO `--allow-experimental`!)*, `det_roce_ar=true` / `roce_deterministic=true`, `roce_min_bytes=(262144 if is_mla else 524288)`, `roce_zero_copy_post=true` (MLA), `split_half_ar=true`, `prefill_interleave_slice=1024` (MLA) | `banz_roce_reduce_bf16.c` |

---

## 9. Same-Day New-Model Plugin Guide (`banz_forge.py` Workflow)

Onboarding any brand-new HuggingFace checkpoint onto Banz F1 requires **zero new C++ engine classes**:

1. **Inspect HF checkpoint (~10 s, CPU-only; auto-embeds `levers` + `runner_levers` + `78`-source gap diff):**
   ```bash
   python3 tools/banz_forge.py inspect /mnt/fastmodels/Nova-70B-FP8 --out models/nova_70b_fp8.json
   ```
2. **Generate full Wave-6 lever plan, `auto_profile_lookup` snippet, and deploy wrapper:**
   ```bash
   python3 tools/banz_forge.py lever-plan models/nova_70b_fp8.json --tp 4 \
     --emit-wrapper deploy/nova_70b_runner_wrap.sh --json > nova_lever_plan.json
   ```
3. **Generate `p7` MME GEMM bake plan (`34` decode/verify/prefill buckets `1..4096`) & Day-1 oracle scan:**
   ```bash
   python3 tools/banz_forge.py mme-plan models/nova_70b_fp8.json --tp 4 --p7 --out nova_mme_p7.json
   python3 tools/banz_forge.py oracle /mnt/fastmodels/Nova-70B-FP8
   ```
4. **Pack weights (`<= 8` CPU threads) & serve immediately:**
   ```bash
   python3 tools/banz_pack.py --model /mnt/fastmodels/Nova-70B-FP8 \
     --spec models/nova_70b_fp8.json --tp 4 --pack \
     --out /mnt/fastmodels/banz-packs/nova_70b_tp4 --jobs 8

   banz-f1-server --serve --spec models/nova_70b_fp8.json \
     --weights /mnt/fastmodels/banz-packs/nova_70b_tp4 --tp 4 \
     --strict-levers --force-thinking reject
   ```
5. **Inspect active levers at runtime:** `GET /v1/engine/levers` returns the full `76`-lever JSON catalog, provenance (`default` / `model_spec` / `env` / `cli` / `runtime_api`), `resolved_reasoning_effort`, safety breakdown (`60 / 15 / 1`), prefix/radix KV cache hit stats, and any advisory warnings.

### 9.1 Minimal C++20 / Rust Registry Integration Reference
```cpp
#include "banz/speed_levers.hpp"
banz::SpeedLevers levers; // BANZ_LEVER_COUNT == 76u (60 safe, 15 experimental, 1 hw_fault_gated)
auto opts = banz::LeverApplyOptions::strict_production();
if (auto r = levers.merge_model_spec_json(spec_json_str, opts); !r.ok()) return 2;
if (auto r = levers.apply_process_env(opts); !r.ok()) return 2;
if (auto r = levers.parse_overrides(cli_csv, banz::LeverSource::Cli, opts); !r.ok()) return 2;
if (auto r = levers.validate(opts); !r.ok()) return 2;
```
```rust
// server/src/lib.rs & http_server.rs
use crate::speed_levers::{ApplyOptions, SpeedLevers};
let mut levers = SpeedLevers::default();
levers.merge_model_spec_json(raw_json, ApplyOptions::strict_production())?;
levers.validate(ApplyOptions::strict_production())?;
```

---

## 10. Wave 12-25 Runner, Custom ARC Firmware & Serving Levers (78 Additions)

Added across Waves 12-25 (verified in `banz_forge.py` auto-optimizer and live silicon receipts):

- **ARC Firmware & Wave MME (`fw_v1.3` / `fw_v1.4`):** `wave_mme_fp8_moe`, `wave_mme_arc_op9`, `wave_mme_arc_op9_dedup`, `wave_mme_arc_v5`, `wave_mme_arc_v5_dyn_patch`, `op9_skip_gather_f8`, `moe_mme_min_b`, `moe_mme_min_tokens`, `moe_scale_mode_explicit`.
- **Compiler, PreparedChain v2 & QMAN:** `pchain_v2_dag`, `qman_compaction`, `qman_delta_compaction`, `qman_mme_tpc_overlap`, `mme_hw_autosignal`, `mme_b2b_no_eb`, `tpc_shadow_preload_fix`, `tpc_icache_prefetch` (permanent NO-GO: QMAN stall), `auto_sram_activations`, `horiz_mme_fusion`, `horiz_gemm_fusion` (NO-GO: +0.215 ms B=1), `edma_sram_prefetch` (NO-GO).
- **Direct RoCEv2 & Multi-Card Collectives:** `shm_mapped_ar`, `overlap_ar_dequant`, `roce_inchain_doorbell`, `device_roce_doorbell`, `dual_stream_sob_probe`, `tp4_pin_threads`.
- **Serving Pipeline, CoW & Speculative Decoding:** `async_host_pipeline`, `async_step_ring`, `async_step_ring_depth`, `async_step_ring_v2`, `host_pdma_opt`, `hugepage_prefix_cache`, `b16_wall_opt`, `prefix_ckpt_min_tokens`, `async_shadow_prefix_ckpt`, `batch_prefill_allow_sys_ckpt`, `compact_slot_decode`, `stdio_batched_events`, `mixed_prefill_decode`, `mixed_prefill_decode_df2`, `perslot_spec_ctrl`, `dflash2_block_size`, `dflash2_block_size_auto`, `batched_dflash2_serve`, `df2_draft_fp8`, `df2_oncard_topk64`, `spec_megachain_k1`, `lazy_cow_spec`, `o1_conv1d_cow`, `prompt_lookup_fastpath`, `prefill_seg_cache`.
- **On-Device Sampler & Penalties:** `device_topk_sample`, `device_penalty_mask`, `inchain_topk64`, `topk64_fast` (NO-GO on Qwen4 B=32 parity).
- **Model-Specific Super-Kernels (Qwen4 / GLM-5.3 / MLA / DSA / GDN / KDA):** `splitkv_int4_24tpc`, `kv_idx_box1`, `qsa_sparse_idx`, `gdn_mega_24tpc`, `sram_resident_gdn_state` (NO-GO: 60 MiB > 48 MiB SRAM), `mega_post_f8`, `router_topk_fast`, `hc_pre_mix_t1_fp8` (NO-GO), `hc_silu_f8`, `dense_fp8_mme`, `dense_fp8_kda`, `kda_mega`, `kda_wy_full_hilo`, `wy_full_hilo`, `mla_batch16_t1`, `cache_shared_bf16`, `mhc_24tpc`, `mhc_sink_norm_parallel`, `hc_fn_splitk_bgemm`, `dsa_ecb_ptr_swap`, `dsa_selective_kv_deq`, `dsa_union_gather_f8`, `dsa_prefill_single_plan`.

