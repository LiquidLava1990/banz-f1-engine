#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 Same-Day New-Model Forge CLI (`tools/banz_forge.py`).

Zero-dependency (Python stdlib-only) forge tool for onboarding any new HuggingFace
LLM/VLM checkpoint onto the Intel Gaudi 2 Banz F1 Engine in minutes:

  1. `inspect <hf_model_dir> [--out <spec.json>] [--ssh user@host]`
       Reads `config.json` + `model.safetensors.index.json` (local or over SSH),
       auto-detects architecture family (glm5_next, deepseek_v3/v4, qwen, gemma,
       minimax, llama, Engram host tables, Block-Diffusion), maps layers to Banz F1's
       12 composable primitives (conforming to `models/schema.json`), auto-embeds
       architecture-driven Wave-8 `levers` + `runner_levers`, emits a valid
       `ModelSpec` JSON, and prints a `78`-source (`75` Wave-6 + `3` Wave-7/8) Kernel Gap Diff.

  2. `mme-plan <spec.json> [--tp 1,2,4,8] [--p7 | --exact-18-buckets] [--out <mme_shapes.json>]`
       Enumerates EVERY unique Gaudi 2 MME GEMM shape
       `(M in default 7 | exact-18 | p7 34 buckets 1..4096, K, N, dtype, trans_a=0, trans_b=1)`
       needed across TP1/2/4/8 (QKV, O, Recurrent, Dense FFN, MoE gate/up/down,
       Shared FFN, LM Head + 32K shortlist LM Head) for <2s CPU-only `.bzf1` baking.

  3. `lever-plan <spec.json> [--tp 1|2|4|8] [--emit-wrapper <path>] [--out <plan.json>] [--json]`
       Generates the pure architecture-driven (ZERO hardcoded model names) Wave-8
       Gaudi 2 lever profile: canonical 76-lever safe `levers` (`strict_production()`),
       `tp1_runner_levers`, `tp4_runner_levers`, proven NO-GO locks, runner-scoped locks,
       permanent policy locks, `78`-source ELF kernel map, `p7` MME cache hint, schema-v1
       `auto_profile_lookup` snippet, and a ready-to-run POSIX `deploy/<model>_runner_wrap.sh`.

  4. `turbo-plan <spec.json> [--tp 4] [--hf-dir <dir>] [--ssh user@host]`
       Generates the 3-Tier Turbo Test Plan:
         - Tier 1: 2-layer synthetic speed-of-light harness (representative layer
                   indices, estimated HBM footprint, N_layers / 2 extrapolation)
         - Tier 2: 5-second real-weight parity on layers 0..1 (exact safetensors
                   shard filenames from `model.safetensors.index.json`)
         - Tier 3: Resident-weight hot-reload checklist for sub-second iteration.

  5. `oracle <hf_model_dir> [--sample-fp8-blocks 512] [--json] [--out <oracle.json>]`
       Fast Day-1 auto-diagnostics on local HF safetensors checkpoints:
         - Auto-detects `+1` GemmaRMSNorm (mean near 0) vs plain RMSNorm (mean near 1)
         - Scans sample `F8_E4M3` [128,128] blocks for OCP `exp==15` ([256..448]) bytes
         - Quantifies leftover BF16 dense GEMM weight bytes (GiB & % of active bytes)
         - Lists `gap=0` fusable weight pairs, `conv1d` layouts, and exact pack flags.

  6. `--self-test`
       Runs comprehensive offline unit verification across all model families,
       shipped specs, schema validation, `78`-source Kernel Gap Diff, `p7` MME planner,
       architecture-driven `lever-plan`, Turbo planner, and `oracle` auto-diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import functools
import importlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
forge_layouts = importlib.import_module("banz_forge_layouts")  # own module beside this file; BANZ_FORGE_LAYOUTS=0 is V1

# Default repository paths (resolved relative to this script)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = REPO_ROOT / "models" / "schema.json"
DEFAULT_KERNELS_DIR = REPO_ROOT / "kernels" / "src"

_SSH_REMOTE_RE = re.compile(r"^([A-Za-z0-9._-]+@[A-Za-z0-9._-]+):(/.*)$")
_LAYER_IDX_RE = re.compile(r"layers\.(\d+)\.")
_LING_FAMILY_RE = re.compile(r"(?:^|[\s_.-])(?:ling|bailing)(?:$|[\s_0-9.-]|for|moe|flash)")
_LAYERS_NUM_RE = re.compile(r"\.layers\.\d+\.")
_BLOCKS_NUM_RE = re.compile(r"\.blocks\.\d+\.")
_EXPERTS_NUM_RE = re.compile(r"\.experts\.\d+\.")
_NON_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]+")
_IN_PROJ_RE = re.compile(r"(?:^|\.)in_proj_[a-z0-9_]+(?:\.|$)")
_OUT_QKV_PROJ_RE = re.compile(r"(?:^|\.)(?:out_proj|q_proj|k_proj|v_proj|o_proj)(?:\.|$)")
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9]+")
_NON_SAFE_VAL_RE = re.compile(r"[^A-Za-z0-9._-]+")
_NON_UPPER_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_LOWER_IDENT_RE = re.compile(r"[a-z0-9_]+")

MME_BATCH_ROWS: Tuple[int, ...] = (1, 8, 16, 32, 64, 128, 512)
# Exact 18 zero-padding M buckets (11 decode rows + 7 prefill ridge chunks, verified on Qwen4 TP1).
MME_BATCH_ROWS_EXACT_18: Tuple[int, ...] = (
    1, 2, 3, 4, 6, 8, 9, 10, 12, 16, 32,
    64, 128, 256, 512, 1024, 1536, 2048,
)
# Pass-7 (`p7`) 34 zero-padding M buckets (1..4096): unit decode/verify rows 1..10,
# full B=1..16 x K=8 speculative verify multiples (8..128), and prefill chunks up to 4096.
MME_BATCH_ROWS_P7: Tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16,
    20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128,
    192, 256, 384, 512, 768, 1024, 1536, 2048, 4096,
)
SHORTLIST_VOCAB_SIZE: int = 32768
CANONICAL_KV_BLOCK_TOKENS: int = 128
# 185 mapped kernels on disk, 4 diagnostic companions and 36 runner variants in kernels/src, plus 7 standalone kernels.
ELF_CATALOG_TOTAL: int = 225
ELF_CATALOG_TOTAL_W16: int = 85
ELF_CATALOG_TOTAL_W20: int = 98
ELF_CATALOG_TOTAL_W23: int = 232
DEFAULT_TPC_KERNELS_DIR = REPO_ROOT / "tpc_kernels"

# Standalone Direct-SCAL TPC-C kernels in tpc_kernels/.
WAVE16_TPC_KERNELS: Dict[str, Tuple[str, str]] = {
    "topk64_fast": ("banz_topk64_fast_bf16.c", "Optional fast top-64 selection"),
    "device_topk64": (
        "banz_topk64_bf16.c",
        "24-TPC two-phase on-device Top-64 BF16 logit extractor (384 B/row D2H, ELF #81)",
    ),
    "wave_mme_patch_ecb": (
        "banz_patch_mme_ecb.c",
        "24-TPC on-card MME ECB dynamic expert base-address & NULL_DESC patcher (ELF #82)",
    ),
    "device_apply_penalties": (
        "banz_apply_penalties_bf16.c",
        "24-TPC on-card BF16 repetition/frequency/presence penalty masking before Top-64 (ELF #83)",
    ),
    "wave_mme_moe_gu_scale_swiglu": (
        "banz_moe_gu_scale_swiglu_f8_bf16.c",
        "24-TPC LUT-free fused MoE gate+up dequant scale + SwiGLU + dynamic FP8 quant for fw_v1.2a op9 (ELF #84)",
    ),
    "wave_mme_moe_dn_scale_scatter": (
        "banz_moe_dn_scale_scatter_bf16.c",
        "24-TPC LUT-free fused MoE down-proj BF16 dequant scale + weighted scatter-add for fw_v1.2a op9 (ELF #85)",
    ),
    "runtime_steer_project": (
        "banz_steer_project_bf16.c",
        "24-TPC LUT-free runtime vector steering project-out/add with preserve_norm & hysteresis (banz-patch-1, ELF #92)",
    ),
}

# Read-only schema-v1 enum compatibility allowlist (avoids breaking validation before
# `models/schema.json` adds post-Pass-5 enums in Wave 8).
SCHEMA_ENUM_COMPAT: Dict[str, Set[str]] = {
    "$.dimensions.attention.sparse_indexer.kind": {"qsa_3tensor_index_qk_proj"},
}

# Required and Wave 1..10 specialized kernel mapping for each Banz F1 op/primitive.
# Maps logical op name -> (exact on-disk kernel filename in `kernels/src/`, description).
# Note: 75 mapped on-disk `.c` files + 4 `NOGO_COMPANION_KERNELS` = 79/79 `.c` sources
# (`75` Wave-6 promoted ELFs + `3` Wave-7/8 + `1` Wave-10 staged `.c` kernels).
OP_TO_KERNEL: Dict[str, Tuple[str, str]] = {
    # --- Core 25 baseline ops (preserved intact) ---
    "embedding_lookup": ("embedding_lookup_bf16.c", "Token ID -> BF16 hidden lookup"),
    "rms_norm": ("rms_norm_bf16.c", "RMSNorm / GemmaRMSNorm"),
    "residual_add_rms_norm": ("residual_add_rms_norm_bf16.c", "Fused residual add + RMSNorm"),
    "swiglu_or_geglu": ("swiglu_bf16.c", "Fused SiLU / SwiGLU / SwiGLUOAI / GeGLU"),
    "rope": ("rope_tail_bf16.c", "Rotary positional embedding"),
    "attn_decode_paged": ("mla_dsa_attn_decode_bf16.c", "Paged MLA/DSA/GQA/BlockDiff decode attention"),
    "attn_decode_sink": ("mla_dsa_attn_decode_sink_bf16.c",
                         "attn_decode_paged plus the per-head attention sink (dimensions.attention.attn_sink)"),
    "fp8_fake_quant_b32": ("fp8_fake_quant_b32_bf16.c",
                           "FP8 E4M3 fake quant, block 32, ue8m0 scales (model.py act_quant; o_act_quant)"),
    "attn_online_finalize": ("attn_online_finalize_bf16.c", "Online softmax finalize -> BF16"),
    "attn_output_gate": ("sigmoid_mul_bf16.c", "Per-head sigmoid attention output gate (GQA/QSA)"),
    "int4_kv_quant": ("banz_int4_kv_quant_bf16.c", "Symmetric INT4 paged KV quantization"),
    "int4_kv_dequant": ("banz_int4_kv_dequant_bf16.c", "Hardware 4->8 INT4 paged KV dequant"),
    "dsa_indexer_score": ("indexer_score_bf16.c", "DSA lightning / block-max sparse indexer"),
    "dsa_kpool_topk": ("dsa_kpool_topk_bf16.c", "DSA K-pool compressed top-K sparse token selector"),
    "causal_conv1d": ("causal_conv1d_bf16.c", "Short depthwise causal Conv1d for KDA/GDN/Mamba"),
    "recurrent_kda": ("kda_recurrent.c", "Kernelized Delta Attention recurrence"),
    "recurrent_gdn": ("gdn_recurrent.c", "Gated DeltaNet recurrence (GDN_IS_KDA=0 TU; shared body in gdn_recurrent_body.h)"),
    "recurrent_mamba": ("mamba_ssd_recurrent.c", "Mamba selective SSM recurrence"),
    "recurrent_lightning": ("banz_lightning_attn_bf16.c", "Lightning static-slope linear attention recurrence (Mode 0 decode, Mode 1 chunked prefill; W11 #80)"),
    "moe_router_topk": ("moe_router_topk_bf16.c", "Pure-VPU MoE Top-K router + weights + histogram"),
    "fp8_dequant_quant": ("fp8_dequant_bf16.c", "FP8 E4M3 block/channel dequant + dynamic row quant"),
    "mxfp4_weight_unpack": ("banz_mxfp4_weight_unpack_sram.c", "MXFP4 E2M1 -> BF16/FP8 SRAM weight unpack"),
    "mhc_sinkhorn": ("mhc_sinkhorn_f32.c", "mHC Sinkhorn-Knopp doubly-stochastic mixing"),
    "mhc_collapse": ("mhc_collapse_bf16.c", "4-stream mHC collapse residual projection"),
    "engram_gate_fuse": ("engram_gate_fuse_bf16.c", "Host-PDMA Engram residual gate fuse"),
    "diffusion_unmask": ("diffusion_unmask_step.c", "Block-Diffusion parallel confidence unmask/remask"),
    "vocab_bitmask": ("apply_vocab_bitmask.c", "Structured grammar vocab bitmask"),
    "argmax_finish": ("argmax_finish_i32.c", "On-card argmax final reduction"),
    # --- Promoted Wave 1..6 specialized attention & KV kernels ---
    "mme_prefill_flash_attn": ("banz_mme_prefill_flash_bf16.c", "Causal tiled MME FlashAttention prefill (exact BF16)"),
    "mme_prefill_flash_sink": ("banz_mme_prefill_flash_sink_bf16.c",
                               "mme_prefill_flash_attn merge_finalize (mode 3) plus the attention sink"),
    "mme_attn_tile": ("banz_mme_attn_tile_bf16.c", "Card-5 tiled SRAM INT4-unpack + MME long-context attention"),
    "mme_dsa_softmax": ("banz_mme_dsa_softmax_bf16.c", "Bitmask-sparse Mode-2 online softmax for MME DSA prefill (Wave 5)"),
    "splitkv_int4_attn": ("banz_splitkv_int4_attn_bf16.c", "Inline INT4 Split-KV decode attention"),
    "slim_decode_splitkv": ("banz_decode_slim_splitkv_bf16.c", "<24 KiB slim Split-KV ELF for short contexts (ctx < 2048)"),
    "int4_kv_quant_idx": ("banz_int4_kv_quant_idx_bf16.c", "Indexed paged INT4 KV quantizer (single launch, segs=1)"),
    "int4_kv_dequant_idx": ("banz_int4_kv_dequant_idx_bf16.c", "Indexed paged INT4 KV dequantizer (raw=0 barriers)"),
    "kv_fwht_rotate": ("turboquant_fwht_bf16.c", "TurboQuant FWHT-128 orthogonal Q/O/KV rotation"),
    "kv_pure3bit": ("banz_kv_pure3bit_bf16.c", "Pure 3.125-bit/elem paged KV quant/dequant (opt-in)"),
    "cascade_prefix_attn": ("cascade_prefix_attn_bf16.c", "Shared-prefix cascade attention combine (opt-in)"),
    "rope_neox_head": ("rope_neox_head_bf16.c", "NeoX / partial-rotary per-head RoPE"),
    "megafused_norm_rope_f8": ("banz_megafused_norm_rope_f8.c", "Megafused RMSNorm + RoPE + FP8_143 quant"),
    "layer_norm": ("layer_norm_bf16.c", "LayerNorm for sparse indexer Q/K normalization"),
    "dsa_kpool_softmax": ("dsa_kpool_softmax_bf16.c", "Learned softmax for DSA K-pool compression"),
    # --- Promoted Wave 1..6 recurrent (KDA / GDN) kernels ---
    "slim_decode_kda": ("banz_decode_slim_kda_bf16.c", "<27 KiB slim decode KDA/GDN recurrence ELF (split_v2 b_stride==1u)"),
    "kda_mega": ("banz_glm53_kda_mega_bf16.c", "Fused convolution, KDA state update and output normalization"),
    "gdn_mega_24tpc": ("banz_qwen4_gdn_mega_24tpc_bf16.c", "GDN decode across 24 TPCs"),
    "router_topk_fast": ("banz_moe_router_topk_fast_bf16.c", "Register top-8 expert routing"),
    "hc_silu_f8": ("banz_qwen4_hc_silu_f8_bf16.c", "HC scale, SiLU and FP8 quantization"),
    "mega_post_f8": ("banz_qwen4_mega_post_f8_bf16.c", "HC post-mix, normalization and FP8 output"),
    "wy_prefill_ops": ("banz_wy_prefill_ops_bf16.c", "Parallel WY chunked prefill ops for GDN/KDA"),
    "wy_prefill_ops_hilo": ("banz_wy_prefill_ops_hilo_bf16.c", "FP32 hi+lo split-accumulator WY prefill ops (#75, Wave 6/7)"),
    "kda_prefill_causal": ("kda_prefill_causal_bf16.c", "Causal parallel WY KDA prefill kernel"),
    "gdn_diag_inv16": ("gdn_diag_inv16_bf16.c", "16x16 strict lower-triangular WY diagonal block inverse (GDN)"),
    "gdn_decode_mega": ("banz_qwen4_gdn_mega_bf16.c", "5-in-1 GDN decode megakernel (gated B==1 || B>=16)"),
    "mhc_kda_fused": ("glm53_mhc_kda_fused_bf16.c", "Fused RMSNorm(128)*sigmoid(g2) + mHC KDA decode kernel"),
    # --- Promoted Wave 1..6 MoE & SwiGLU FP8 kernels ---
    "prmoe_f8mac_fast": ("banz_prmoe_f8mac_fast.c", "Native v_f8_mac_acc32_b per-route FP8 MoE GEMV (1.43-1.78x)"),
    "prmoe_expert_major": ("banz_prmoe_expert_major_f8_bf16.c", "Expert-major native FP8xFP8 MoE GEMV with SLM stable counting sort, T=64..128 (Wave 10 #79)"),
    "prmoe_gu_swiglu_fp8": ("banz_prmoe_f8mac_gu_swiglu_fp8.c", "Fused gate+up FP8 MoE GEMV + SwiGLU + dynamic FP8_143 quant (Wave 5 R2)"),
    "slim_decode_swiglu": ("banz_decode_slim_swiglu_f8.c", "<24 KiB slim SwiGLU + FP8 quant ELF for decode L1 I-cache"),
    "swiglu_f8quant": ("banz_swiglu_f8quant_bf16.c", "Fused SwiGLU + dynamic FP8_143 quant (fallback path)"),
    "moe_mme_ops": ("banz_moe_mme_ops_bf16.c", "Grouped MME MoE prefill/decode scale & scatter ops"),
    "per_route_moe_legacy": ("per_route_moe_fp8_bf16.c", "Reference per-route FP8/BF16 MoE kernel"),
    "prmoe_g2f8_fast": ("qwen4_prmoe_g2f8_fast.c", "Gaudi 2 FP8 fast MoE variant"),
    # --- Promoted Wave 1..6 mHC / HC residual & PLE kernels ---
    "mhc_ms": ("mhc_ms_bf16.c", "Multi-TPC mHC mean-square reduction"),
    "mhc_ms_post": ("mhc_ms_post_bf16.c", "Mode-3 6-tensor fused mHC post-mix + mean-square"),
    "fused_norm_hc_f8": ("banz_fused_norm_hc_f8.c", "Fused RMSNorm + mHC + FP8_143 quant"),
    "mhc_sink_norm_f8": ("banz_glm53_mhc_sink_norm_f8.c", "Wave-7 fused mHC Sinkhorn + 4-stream collapse + RMSNorm -> FP8_143 (-90 bars)"),
    "hc_ops": ("qwen4_hc_ops_bf16.c", "Low-rank 4-stream HC mix ops"),
    "hc_post_norm_fused": ("qwen4_hc_post_norm_fused_bf16.c", "Fused 4-stream HC post-mix + RMSNorm (-79 barriers)"),
    "hc_pre_fused": ("qwen4_hc_pre_fused_bf16.c", "Fused MoE epilogue / GDN norm-sig / QSA norm-RoPE (modes 0/1/2)"),
    "hc_pre_mix_t8": ("banz_qwen4_hc_pre_mix_t8_bf16.c", "Wave-8 weight-stationary multi-token fused HC pre-mix (-162 bars)"),
    "ple_gate": ("qwen4_ple_gate_bf16.c", "Host-DDR PLE conditional memory gate projection"),
    "ple_conv1d_d3": ("qwen4_ple_conv1d_d3_bf16.c", "Host-DDR PLE causal Conv1d (d=3) with speculative rollback"),
    # --- Promoted Wave 1..6 speculative drafter & verify kernels ---
    "df2_draft_fused": ("banz_df2_draft_fused_bf16.c", "Fused DFlash2 draft norm/silu/gate/proj kernel (#74, Wave 6)"),
    "df2_topk_merge_sel": ("banz_df2_topk_merge_sel_bf16.c", "Wave-8 on-device DFlash2 split-shard top-K merge + bilinear selector"),
    "dflash2_conv": ("dflash2_conv_bf16.c", "DFlash2 drafter context conv"),
    "dflash2_selector": ("dflash2_selector_bf16.c", "DFlash2 drafter target hidden selector"),
    "dspine2_ops": ("dspine2_ops_bf16.c", "DSpine2 drafter ops"),
    "mtp_verify_advance": ("mtp_verify_advance_bf16.c", "On-card speculative MTP/DFlash2 verify & position advance"),
    # --- Promoted Wave 1..6 collective & sampler kernels ---
    "roce_reduce_bf16": ("banz_roce_reduce_bf16.c", "Deterministic fixed-order FP32 RNE RoCEv2 AllReduce kernel"),
    "fp32_sum4_ordered": ("banz_fp32_sum4_ordered.c", "Exact rank-order 4-rank FP32 sum kernel (no reassociation)"),
    "batched_sampler_penalty": ("batched_sampler_penalty_bf16.c", "Batched repetition/presence penalty sampler kernel"),
    "vocab_seen_bitset": ("vocab_seen_bitset_update.c", "Batched vocab seen bitset updater"),
    # --- Wave 23 LUT-free TPC-C super-kernels (ELFs #86..#91 in `kernels/src/`) ---
    "moe_dedup_pack_f8": ("banz_moe_dedup_pack_f8_bf16.c", "Unified Qwen4/GLM-5.3 on-device op9 MoE dedup packer & scatter (ELF #86)"),
    "qwen4_splitkv_int4_24tpc": ("banz_qwen4_splitkv_int4_bf16.c", "24-TPC full-GQA-8 direct INT4 split-KV attention for 128K/262K (ELF #87)"),
    "glm53_mhc_24tpc": ("banz_glm53_mhc_24tpc_bf16.c", "24-TPC spread mHC post + k_fnh algebraic 1-reduce fusion (ELF #88)"),
    "qwen4_hc_pre_mix_t1_fp8": ("banz_qwen4_hc_pre_mix_t1_fp8.c", "24-TPC FP8-MAC fused Qwen4 HC pre-mix for T=1 decode (ELF #89)"),
    "qwen4_qsa_sparse_idx": ("banz_qwen4_qsa_sparse_idx_bf16.c", "On-device 4-mode Qwen4 QSA sparse indexer up to 1M context (ELF #90)"),
    "glm53_dsa_union_gather_f8": ("banz_glm53_dsa_union_gather_f8.c", "GLM-5.3 sparse DSA O(L*4096) union-gather + FP8/BF16 KV pack (ELF #91)"),
    "dsa_decode_prep_bf16": ("dsa_decode_prep_bf16.c", "Wave-30 zero-host-sync sparse DSA decode FP32->BF16 RNE + tile limits + pool-to-token index prep (ELF #113)"),
    # --- Wave 25 / Track 2 Hidden-MoE specialized MoE/EP kernels (14 ELFs in `kernels/src/`) ---
    "ep_roce_pack_combine": ("banz_ep_roce_pack_combine.c", "Expert-Parallel RoCEv2 pack & combine kernel (Track 2)"),
    "expert_column_repair": ("banz_expert_column_repair.c", "MoE expert column repair helper"),
    "expert_column_select": ("banz_expert_column_select.c", "MoE expert column select helper"),
    "expert_gate_epilogue": ("banz_expert_gate_epilogue.c", "MoE expert gate epilogue kernel"),
    "expert_gate_gather": ("banz_expert_gate_gather.c", "MoE expert gate gather kernel"),
    "expert_gate_gather_one": ("banz_expert_gate_gather_one.c", "MoE single-token expert gate gather kernel"),
    "expert_gate_mask_repair": ("banz_expert_gate_mask_repair.c", "MoE expert gate mask repair kernel"),
    "expert_gate_repair": ("banz_expert_gate_repair.c", "MoE expert gate repair kernel"),
    "expert_gate_select": ("banz_expert_gate_select.c", "MoE expert gate select kernel"),
    "expert_mix_merge": ("banz_expert_mix_merge.c", "MoE expert mix merge kernel"),
    "expert_mix_select": ("banz_expert_mix_select.c", "MoE expert mix select kernel"),
    "expert_pack": ("banz_expert_pack.c", "MoE expert activation pack kernel"),
    "expert_pair_one": ("banz_expert_pair_one.c", "MoE single-token expert pair kernel"),
    "native_scatter": ("banz_native_scatter.c", "24-TPC native scatter kernel"),
    # --- Experimental sub-FP8 weight unpack kernels (policy-locked OFF by default) ---
    "int4_weight_unpack": ("banz_int4_weight_unpack_sram.c", "Experimental INT4 SRAM weight unpack (policy-off default)"),
    "fp6_weight_unpack": ("banz_fp6_unpack_bf16.c", "Experimental FP6 E3M2 / INT6 weight unpack (policy-off default)"),
    "fp4_to_fp8_unpack": ("fp4_to_fp8_unpack_sram.c", "Experimental FP4 -> FP8_143 SRAM weight unpack (policy-off default)"),
    # --- DeepSeek V4.1 1214 kernels (B11, step 4 and P1), exact to model.py; lowered for the 1214 except the engram
    # gate, the argmax partials, the sparse dispatch, the routed GEMV and the FP4 expand oracle ---
    "dsv4_swiglu_q32": ("banz_dsv4_swiglu_q32_bf16.c",
                        "SwiGLU with the route weight before w2 and its per-32 ue8m0 FP8 input grid"),
    "dsv4_hc_norm_q32": ("banz_dsv4_hc_norm_q32_bf16.c",
                         "mHC pre mix plus RMSNorm rounded once, and the per-32 ue8m0 FP8 input of the next linear"),
    "dsv4_router": ("banz_dsv4_router_f32.c", "FP32 router top-k with a bias per row class (text or image)"),
    "dsv4_engram_gate": ("banz_dsv4_engram_gate_bf16.c", "Engram gate over the 4 hc streams after wkv"),
    "dsv4_moe_combine": ("banz_dsv4_moe_combine_f32.c", "FP32 MoE combine, the shared expert added after the all-reduce"),
    "dsv4_argmax_part": ("banz_dsv4_argmax_part_f32.c", "FP32 argmax partials over this rank's vocab shard"),
    "dsv4_hc_mixes": ("banz_dsv4_hc_mixes_f32.c", "FP32 mHC mixes and mean square of the 4 hc streams (hc_fn stays FP32)"),
    "dsv4_kv_gather": ("banz_dsv4_kv_gather_bf16.c", "Gather paged BF16 KV and ring-window rows into contiguous SRAM tile for MME FlashAttention"),
    "dsv4_kv_prep_fused": ("banz_dsv4_kv_prep_fused_bf16.c", "Fused KV norm+RoPE+quant (Mode 0) and inverse-RoPE+quant (Mode 1) in-chain TPC kernel"),
    "dsv4_mhc_pre_fused": ("banz_dsv4_mhc_pre_fused_bf16.c", "Fused 3-in-1 mHC pre-layer mixes+Sinkhorn+RMSNorm/Q32 in-chain TPC kernel"),
    "dsv4_shared_mid_f8": ("banz_dsv4_shared_mid_f8.c", "Fused shared-expert post-MME rescale + SwiGLU/Q32 + FP8_143 row quant (-80 launches/step)"),
    "mxfp4_swizzle_inplace": ("banz_mxfp4_swizzle_inplace_u8.c", "In-place OCP MXFP4 linear to split-halves (mode 0x100) nibble swizzle at boot"),
    "dsv4_moe_slots": ("banz_dsv4_moe_slots_f32.c", "Dense local expert route weights and combine slot rows of one EP rank"),
    "dsv4_fp8b32_expand": ("banz_dsv4_fp8b32_expand_bf16.c",
                           "FP8 E4M3 weight tile times its E8M0 32 x 32 scales, expanded exactly to BF16 in SRAM for an MME"),
    "dsv4_moe_dispatch": ("banz_dsv4_moe_dispatch_i32.c", "Token sorted sparse top-k dispatch rows of one EP rank"),
    "dsv4_compact_route": ("banz_dsv4_compact_route_i32.c", "On-device 16-TPC CompactMoE routing for DeepSeek-V4.1 prefill chunks"),
    "dsv4_fp4_rgemv": ("banz_dsv4_fp4_rgemv_bf16.c", "Decode FP4 E2M1 routed expert GEMV over the dispatch rows"),
    "dsv4_fp4b32_expand": ("banz_dsv4_fp4b32_expand_bf16.c",
                           "FP4 E2M1 expert tile times its E8M0 scales, expanded exactly to BF16 (test oracle only)"),
    "dsv4_fp4_fake_quant": ("banz_dsv4_fp4_fake_quant_bf16.c",
                            "FP4 E2M1 block fake quant of BF16 rows: E8M0 per 32 (indexer), E4M3 per 16 (compressed KV)"),
    "dsv41_csa_pool": ("banz_dsv41_csa_pool_f32.c",
                       "Compressor pool: FP32 softmax of a group's scores over its kv rows, B12's tail rows per slot"),
    "dsv41_kv_write": ("banz_dsv41_kv_write_bf16.c",
                       "KV write: BF16 rows bit for bit into the window ring or completed groups' compressed rows"),
    "dsv41_idx_score": ("banz_dsv41_idx_score_bf16.c",
                        "Indexer K1: per rank relu(q.k) scores of FP4 index keys, weighted head sum, BF16 slots"),
    "dsv41_idx_select": ("banz_dsv41_idx_select_bf16.c",
                         "Indexer K2: CUDA order top-k threshold by radix passes, bitmaps of the picked slots"),
    "dsv41_idx_emit": ("banz_dsv41_idx_emit_i32.c",
                       "Indexer K3: the picks in position order into the mode 3 list or the candidate blocks"),
    "dsv41_idx_q_to_f8": ("banz_dsv41_idx_q_to_f8.c",
                          "Indexer FP8_143 MME prep kernel: Mode 0 Q quant + w_eff and Mode 1 paged K gather/quant"),
    "dsv41_idx_mme_reduce": ("banz_dsv41_idx_mme_reduce_f32.c",
                             "Indexer FP8_143 MME epilogue: ReLU * k_scale * w_eff head reduction + causal mask"),
    "dsv41_idx_k_gather_bf16": ("banz_dsv41_idx_k_gather_bf16.c",
                                "Indexer exact BF16 MME paged K gather and prefix-uniform candidate check"),
    "dsv41_idx_mme_reduce_bf16": ("banz_dsv41_idx_mme_reduce_bf16.c",
                                  "Indexer exact BF16 MME epilogue: ReLU * w_eff head reduction + causal mask"),
    "dsv4_compact_b8_route": ("banz_dsv4_compact_b8_route_i32.c",
                              "On-device CompactMoE route bucketing and slot_row mapping"),
    "dsv4_compact_b8_moe_f8": ("banz_dsv4_compact_b8_moe_f8.c",
                               "On-device CompactMoE 4D-strided FP4 unpack, 24-TPC SwiGLU, and direct scatter"),
    "dsv4_mxfp4_repack_a2": ("banz_dsv4_mxfp4_repack_a2.c",
                             "24-TPC in-place MXFP4 A2 weight repacker"),
    "dsv4_mxfp4_unpack_sram_f8_a2": ("banz_dsv4_mxfp4_unpack_sram_f8_a2.c",
                                     "A2-layout MXFP4 to per-channel FP8_143 SRAM unpacker"),
    "dsv4_mxfp4_deq_ep4_fast_f8": ("banz_dsv4_mxfp4_deq_ep4_fast_f8.c",
                                   "5-VPU-op linear MXFP4 to FP8_143 EP4 ping-pong SRAM unpacker"),
    "dsv4_mxfp4_unpack_sram_f8_fast": ("banz_dsv4_mxfp4_unpack_sram_f8_fast.c",
                                       "5-VPU-op linear MXFP4 to per-channel FP8_143 CompactMoE SRAM unpacker"),
    "dsv4_mxfp4_deq_ep4_fast_swz_f8": ("banz_dsv4_mxfp4_deq_ep4_fast_swz_f8.c",
                                       "6.5-VPU-op SWZ-0x100 hardware FP8 MXFP4 EP4 ping-pong SRAM unpacker"),
    "dsv4_mxfp4_unpack_sram_f8_fast_swz": ("banz_dsv4_mxfp4_unpack_sram_f8_fast_swz.c",
                                           "6.5-VPU-op SWZ-0x100 hardware FP8 MXFP4 CompactMoE SRAM unpacker"),
    "dsv4_mxfp4_vmoe_a2_m0": ("banz_dsv4_mxfp4_vmoe_a2_m0.c",
                              "Split A2 VMoE Mode 0 (gate+up+SwiGLU)"),
    "dsv4_mxfp4_vmoe_a2_m1": ("banz_dsv4_mxfp4_vmoe_a2_m1.c",
                              "Split A2 VMoE Mode 1 (down+weighted accumulate)"),
    "dsv4_slice_shared_tp4": ("banz_dsv4_slice_shared_tp4.c",
                              "TP4-sharded shared expert activation slicer"),
    "qwen4_df2_conv_res_norm_f8": ("banz_qwen4_df2_conv_res_norm_f8_bf16.c",
                                   "DFlash2 fused residual RMSNorm and FP8 quantization"),
    "qwen4_df2_split_topk": ("banz_qwen4_df2_split_topk_bf16.c",
                             "DFlash2 2D-grid fused split top-k draft kernel"),
    "qwen4_df2_topk16": ("banz_qwen4_df2_topk16_bf16.c",
                         "DFlash2 zero-spill Top-16 draft selection kernel"),
    "qwen4_embed_rep4_norm": ("banz_qwen4_embed_rep4_norm_bf16.c",
                              "Qwen4 fused embedding replicate-4 and RMSNorm"),
    "qwen4_gdn_tile4_cow_w2": ("banz_qwen4_gdn_tile4_cow_w2.c",
                               "Qwen4 hoisted Tile4 CoW GDN recurrent state update"),
    "qwen4_hc_gmean_f8sc": ("banz_qwen4_hc_gmean_f8sc_bf16.c",
                            "Qwen4 fused hyper-connection group mean and FP8 scale"),
    "qwen4_hc_mean_tap": ("banz_qwen4_hc_mean_tap_bf16.c",
                          "Qwen4 fused hyper-connection mean with DFlash2 tap copy"),
    "qwen4_moe_prep": ("banz_qwen4_moe_prep_bf16.c",
                       "Qwen4 fused MoE route prep and dedup"),
    "qwen4_op9_epilogue": ("banz_qwen4_op9_epilogue_bf16.c",
                           "Qwen4 Wave-3 fused op9 post-MoE scale, shared-gate add, HC post, and next norm"),
    "qwen4_ple_fuse": ("banz_qwen4_ple_fuse_bf16.c",
                       "Qwen4 fused per-layer embedding helper"),
    "qwen4_qsa_prep_kv": ("banz_qwen4_qsa_prep_kv_bf16.c",
                          "Qwen4 fused QSA Q/K/V RoPE and INT4 KV prep"),
    "qwen4_spec_accept": ("banz_qwen4_spec_accept_i32.c",
                          "Qwen4 pinned on-device speculative accept, CoW slot select, and DF2 metadata writer"),
    "qwen4_splitkv_int4_gated": ("banz_qwen4_splitkv_int4_gated_bf16.c",
                                 "Qwen4 fused 1-pass gated INT4 split-KV attention"),
    "dsv4_moe_active_plan": ("banz_dsv4_moe_active_plan_i32.c",
                             "On-device zero-host-sync MoE active-expert compactor for decode batches"),
    "dsv4_mxfp4_vmoe": ("banz_dsv4_mxfp4_vmoe_bf16.c",
                        "24-TPC low-batch SWZ-0x100 MXFP4 Vector-MoE kernel (fused gate/up/SwiGLU + down accum)"),
    "dsv4_mxfp4_vmoe_f8": ("banz_dsv4_mxfp4_vmoe_f8.c",
                           "24-TPC lean (<32 KiB) native FP8_143 SWZ-0x100 MXFP4 Vector-MoE kernel"),
    "dsv4_mxfp4_unpack_sram_f8_pc": ("banz_dsv4_mxfp4_unpack_sram_f8_pc.c",
                                     "Tight PoT per-channel FP8_143 MXFP4 SRAM unpacker (11.5 MiB tile, 865-TFLOPS MME)"),
    "dsv4_mxfp8_to_f8_pc": ("banz_dsv4_mxfp8_to_f8_pc.c",
                            "Boot-time 24-TPC MXFP8 block-32 to tight PoT per-channel FP8_143 dense converter"),
    "dsv4_bf16_to_f8_row": ("banz_dsv4_bf16_to_f8_row.c",
                            "24-TPC per-row BF16 to FP8_143 dynamic quantizer + post-MME row/col rescale"),
    "dsv4_dec_attn_glue": ("banz_dsv4_dec_attn_glue_bf16.c",
                           "Fused decode attention glue: qkv_a rescale + Q/KV RMSNorm + RoPE + window KV write & Q_b rescale+RoPE"),
    "dsv4_dec_dq_pcie_send": ("banz_dsv4_dec_dq_pcie_send_bf16.c",
                              "Fused decode FP8 dequant + PCIe Fast-AR send (Mode 0) and 4-head SRAM MLA Softmax + inv_l (Mode 1)"),
    "dsv4_dec_hc_fused": ("banz_dsv4_dec_hc_fused_fp8.c",
                          "Fused decode mHC post-scatter + next-pre collapse + RMSNorm + FP8_143 quant + row_scale"),
    "dsv4_dec_hc_stage_q32": ("banz_dsv4_dec_hc_stage_q32_bf16.c",
                              "Fused decode mHC post-scatter + MS + pre-collapse + RMSNorm + Q32 + FP8_143"),
    "dsv4_dec_dq_sinkhorn": ("banz_dsv4_dec_dq_sinkhorn_bf16.c",
                             "Fused decode o_b FP8 dequant send + 4-stream mHC Sinkhorn"),
    "dsv4_ep4_reduce_sinkhorn": ("banz_dsv4_ep4_reduce_sinkhorn_f8.c",
                                 "Fused EP4 MoE down reduce + shared epilogue + 4-stream mHC Sinkhorn"),
    "dsv4_ep4_router_pack_qman": ("banz_dsv4_ep4_router_pack_qman.c",
                                  "Fused 24-TPC DeepSeek-V4.1 router top-k + EP4 SRAM MoE pack + HBM QMAN patcher"),
    "dsv4_dd_kv_keylist": ("banz_dsv4_dd_kv_keylist.c",
                           "DeepSeek-V4.1 direct-decode KV keylist builder"),
    "dsv4_ep4_sram_pack_qman": ("banz_dsv4_ep4_sram_pack_qman.c",
                                "DeepSeek-V4.1 EP4 SRAM MoE pack + HBM QMAN patcher"),
    "dsv4_mxfp4_deq_ep4_batched_f8": ("banz_dsv4_mxfp4_deq_ep4_batched_f8.c",
                                      "DeepSeek-V4.1 EP4 batched MXFP4 to FP8_143 SRAM dequantizer"),
    "dsv4_ep4_sram_swiglu_f8": ("banz_dsv4_ep4_sram_swiglu_f8.c",
                                "DeepSeek-V4.1 EP4 SRAM SwiGLU + FP8_143 activation quantizer"),
    "dsv4_ep4_mxfp4_mme_reduce_f8": ("banz_dsv4_ep4_mxfp4_mme_reduce_f8.c",
                                     "DeepSeek-V4.1 EP4 MXFP4 MME weighted scatter-reduce"),
    "dsv4_tp4_sram_pack_qman": ("banz_dsv4_tp4_sram_pack_qman.c",
                                "DeepSeek-V4.1 TP4 SRAM MoE pack + HBM QMAN patcher"),
    "dsv4_mxfp4_deq_tp4_batched_f8": ("banz_dsv4_mxfp4_deq_tp4_batched_f8.c",
                                      "DeepSeek-V4.1 TP4 batched MXFP4 to FP8_143 SRAM dequantizer"),
    "dsv4_sram_swiglu_f8": ("banz_dsv4_sram_swiglu_f8.c",
                            "DeepSeek-V4.1 TP4 SRAM SwiGLU + FP8_143 activation quantizer"),
    "dsv4_mxfp4_mme_reduce_f8": ("banz_dsv4_mxfp4_mme_reduce_f8.c",
                                 "DeepSeek-V4.1 TP4 MXFP4 MME weighted scatter-reduce"),
    "dsv4_moe_combine_tp4_f32": ("banz_dsv4_moe_combine_tp4_f32.c",
                                 "DeepSeek-V4.1 TP4 FP32 MoE combine kernel"),
    "dsv4_dec_mla_pv_oq": ("banz_dsv4_dec_mla_pv_oq_bf16.c",
                           "Fused decode MLA P*V online merge + inv_l + inverse RoPE + 2-group FP8_143 quant"),
    "dsv4_dec_rmw_2op": ("banz_dsv4_dec_rmw_2op_f8.c",
                         "Single-ISA 45 MiB SRAM 3-OP RMW-MoE decode kernel: SWZ-0x100 FP4 unpack + SwiGLU/Scatter + PCIe epilogue"),
    "dsv4_dec_route_rmw": ("banz_dsv4_dec_route_rmw_i32.c",
                           "Single-TPC decode MoE active-expert compactor with direct PCIe host_n_used mailbox publish"),
    "ondev_spec_verify": ("banz_ondev_spec_verify_i32.c",
                          "Single-TPC on-device speculative verification & lock-free PCIe completion ring publish"),
}

# Shipped diagnostic/NO-GO companion `.c` sources retained in `kernels/src/` for regression
# reproduction (`75` mapped on-disk `.c` + `4` companion `.c` = `79/79` sources).
NOGO_COMPANION_KERNELS: Dict[str, str] = {
    "banz_mme_attn_tile_fast_f8.c": "c5_fast_f8_interior=off (experimental fast-FP8 interior tile; superseded by exact BF16/FP8)",
    "banz_mme_prefill_flash_sm1p_bf16.c": "mme_prefill_flash_sm1p=off (single-pass softmax companion; exact 2-pass BF16 FA is prod)",
    "banz_prmoe_f8mac_dedup_t8.c": "prmoe_f8mac_dedup_t8=off (proven -5.16%..-10.35% regression at T=8/16)",
    "banz_prmoe_f8mac_reg2_t8.c": "prmoe_f8mac_reg2_t8 / prmoe_reg2_t8=off (proven -3.59%..-10.1% regression across B=8/16)",
}

# Runner-only builds of a mapped op kernel: same op and answers, a faster build one runner loads by name.
# File -> (parent kernel file in OP_TO_KERNEL, description). Not an op of their own, so specs never require them.
RUNNER_VARIANT_KERNELS: Dict[str, Tuple[str, str]] = {
    "mla_dsa_attn_decode_sink_fp4.c": (
        "mla_dsa_attn_decode_sink_bf16.c",
        "DeepSeek V4.1 decode attention over FP4 KV pages; banz_dsv41_runner with BANZ_DSV41_KV_QUANT=1",
    ),
    "banz_dsv41_kv_write_fp4.c": (
        "banz_dsv41_kv_write_bf16.c",
        "DeepSeek V4.1 KV write into FP4 pages; banz_dsv41_runner with BANZ_DSV41_KV_QUANT=1",
    ),
    "banz_dsv4_kv_gather_fp4.c": (
        "banz_dsv4_kv_gather_bf16.c",
        "DeepSeek V4.1 prefill KV gather from FP4 pages; banz_dsv41_runner with BANZ_DSV41_KV_QUANT=1",
    ),
    "banz_dsv41_idx_score_fp4.c": (
        "banz_dsv41_idx_score_bf16.c",
        "DeepSeek V4.1 index scores over FP4 pages; banz_dsv41_runner with BANZ_DSV41_KV_QUANT=1",
    ),
    "banz_dsv41_idx_k_gather_fp4.c": (
        "banz_dsv41_idx_k_gather_bf16.c",
        "DeepSeek V4.1 index key gather from FP4 pages; banz_dsv41_runner with BANZ_DSV41_KV_QUANT=1",
    ),
    "banz_splitkv_int4_attn_glm_bf16.c": (
        "banz_splitkv_int4_attn_bf16.c",
        "GLM-only split-KV INT4 attention build (D=512, shared latent K==V, 4 token turbo run); "
        "banz_glm53_runner loads it when BANZ_GLM_SKV_TURBO is on",
    ),
    "banz_mme_flash_stage_i4_bf16.c": (
        "banz_mme_prefill_flash_bf16.c",
        "Fast paged swizzled INT4 to BF16 K/V stage (D=512) for the tiled prefill attention; banz_glm53_runner only",
    ),
    "qwen4_conv1d_pf_bf16_v5.c": (
        "causal_conv1d_bf16.c",
        "Fast zero-spill parallel-in-T BF16 causal Conv1d prefill kernel with 7 VLM ring slots; banz_qwen4_runner only",
    ),
    "qwen4_hc_post_norm_fast.c": (
        "qwen4_hc_post_norm_fused_bf16.c",
        "Fast 4x-unrolled VLM-cached fused 4-stream HC post-mix + RMSNorm kernel (0-ULP bit-exact); banz_qwen4_runner only",
    ),
    "qwen4_gdn_norm_sig_fast.c": (
        "rms_norm_bf16.c",
        "Zero-spill 0-ULP bit-exact fused GDN RMSNorm + sigmoid_mul prefill kernel; banz_qwen4_runner only",
    ),
    "qwen4_hc_mean_fast_v1b.c": (
        "qwen4_hc_ops_bf16.c",
        "Zero-spill 0-ULP bit-exact unrolled Qwen4 HC gated mean4 kernel (mode=1); banz_qwen4_runner only",
    ),
    "qwen4_sh_add_fast.c": (
        "qwen4_hc_ops_bf16.c",
        "VLM-cached 0-ULP bit-exact Qwen4 shared_gate_add_bf16 kernel (mode=5); banz_qwen4_runner only",
    ),
    "qwen4_wy_gdn_fast_v2.c": (
        "banz_wy_prefill_ops_bf16.c",
        "Vectorized 0-ULP bit-exact GDN C=64 Mode0/Mode1 WY prefill kernel; banz_qwen4_runner only",
    ),
    "qwen4_wy_v4.c": (
        "banz_wy_prefill_ops_bf16.c",
        "Q4.4 0-ULP bit-exact 2-tok Mode0 + 4-row Mode1 GDN C=64 WY prefill kernel (-17.7 ms/4K); banz_qwen4_runner only",
    ),
    "qwen4_wy_unpack_fast.c": (
        "qwen4_hc_ops_bf16.c",
        "Q4.4 0-ULP bit-exact single-launch fused WY Q/K/V+a/b unpack kernel (-7.8 ms/4K); banz_qwen4_runner only",
    ),
    "qwen4_hc_mean_fast_v1c.c": (
        "qwen4_hc_ops_bf16.c",
        "Q4.5 0-ULP bit-exact HC gated mean4 kernel with zero-redundancy exact sigmoid (-3.7 ms/4K); banz_qwen4_runner only",
    ),
    "qwen4_gdn_norm_sig_fast_v2.c": (
        "rms_norm_bf16.c",
        "Q4.5 0-ULP bit-exact fused GDN RMSNorm + exact sigmoid_mul kernel (-0.4 ms/4K); banz_qwen4_runner only",
    ),
    "qwen4_moe_fast_ops_v3.c": (
        "banz_moe_mme_ops_bf16.c",
        "Q4.5 0-ULP bit-exact SwiGLU + 8x-pipelined scatter-add MoE kernel; banz_qwen4_runner only",
    ),
    "qwen4_conv1d_pf_bf16_v9.c": (
        "causal_conv1d_bf16.c",
        "Q4.19 0-ULP exact parallel Conv1d prefill kernel (T=3659 68.6->29.2 ms, T=1432 25.9->8.0 ms); banz_qwen4_runner only",
    ),
    "qwen4_flash_v3_h5.c": (
        "banz_mme_prefill_flash_bf16.c",
        "Q4.19 0-ULP compile-time deg-5 Horner Qwen4 FlashAttention prefill kernel (PIPE8 INT4 paged); banz_qwen4_runner only",
    ),
    "qwen4_gdn_norm_sig_fast_v3ex.c": (
        "rms_norm_bf16.c",
        "Q4.23b 0-ULP fused GDN RMSNorm + exact sigmoid_mul with pre-broadcast g_gns_inv[8] (g_norm 13.5->12.8 ms/4K); banz_qwen4_runner only",
    ),
    "qwen4_hc_mean_v1e_lateh.c": (
        "qwen4_hc_ops_bf16.c",
        "Q4.24 0-ULP zero-spill HC gated mean4 kernel with late h0/h1 loads after exact sigmoid; banz_qwen4_runner only",
    ),
    "qwen4_moe_fast_ops_v6.c": (
        "banz_moe_mme_ops_bf16.c",
        "Q4.21b 0-ULP 512B-burst scatter-add (SC_COLS=2) + clean SwiGLU MoE kernel (scat 29.2->23.3 ms/L=160); banz_qwen4_runner only",
    ),
    "qwen4_moe_gat_fast.c": (
        "banz_moe_mme_ops_bf16.c",
        "Q4.22 0-ULP 2048B-burst gather + 4x-unrolled count MoE kernel (gat 32.7->20.8 ms/L=160, 1.57x); banz_qwen4_runner only",
    ),
    "qwen4_ssm_copy_fast.c": (
        "banz_wy_prefill_ops_bf16.c",
        "Q4.15 0-ULP zero-spill WY SSM unpad copy kernel (unpad 5.2->3.8 ms/L=120); banz_qwen4_runner only",
    ),
    "qwen4_wy_m45_fast.c": (
        "banz_wy_prefill_ops_bf16.c",
        "Q4.14 0-ULP fast WY Mode 4/5/6 GDN prefill kernel (run 242.2->220.8 ms/L=120); banz_qwen4_runner only",
    ),
    "qwen4_wy_unpack_v2.c": (
        "qwen4_hc_ops_bf16.c",
        "Q4.10 0-ULP fused WY unpack v2 kernel; banz_qwen4_runner only",
    ),
    "qwen4_wy_v5b_cdg.c": (
        "banz_wy_prefill_ops_bf16.c",
        "Q4.23b 0-ULP compile-time dg WY C=64 GDN prefill kernel (g_wy 77.7->76.0 ms/4K, run 186.7->181.5 ms/L=120); banz_qwen4_runner only",
    ),
    "qwen4_flash_v3_h7_m3p.c": (
        "banz_mme_prefill_flash_bf16.c",
        "Q4.26/Q4.32 0-ULP 4-vec Mode-3 rst_acc/fin_bf/direct1 FlashAttention prefill kernel (q_fa 140.4->133.1 ms/4K); banz_qwen4_runner only",
    ),
    "qwen4_wy_v5e.c": (
        "banz_wy_prefill_ops_bf16.c",
        "Q4.27 0-ULP Mode-0 GQA=2 pair sharing + Mode-1 quad-exp/KG16/KG4 WY C=64 kernel (g_wy 75.8->71.7 ms/4K); banz_qwen4_runner only",
    ),
    "qwen4_wy_v5g_prep_reg.c": (
        "banz_wy_prefill_ops_bf16.c",
        "Q4.33/Q4.39 0-ULP GQA=2 fused raw_a/raw_b prep + register-hoisted WY C=64 kernel (g_wy 71.7->69.8 ms/4K); banz_qwen4_runner only",
    ),
    "qwen4_flash_v3_h8_p6.c": (
        "banz_mme_prefill_flash_bf16.c",
        "Q4.36 0-ULP branchless clamped ci[0] FlashAttention prefill kernel (q_fa 126.8->123.6 ms/4K, bad_jmp=0); banz_qwen4_runner only",
    ),
    "qwen4_hc_act_quad.c": (
        "qwen4_hc_ops_bf16.c",
        "Q4.29 0-ULP zero-spill 2-tile/2-row QUAD exact sigmoid HC silu_scale kernel (silu 5.9->~1.5 ms/4K); banz_qwen4_runner only",
    ),
    "qwen4_hc_post_norm_v2.c": (
        "qwen4_hc_post_norm_fused_bf16.c",
        "Q4.29 0-ULP single-bcast gamma-VLM fused 4-stream HC post-mix + RMSNorm kernel; banz_qwen4_runner only",
    ),
    "qwen4_sh_add_v2.c": (
        "qwen4_hc_ops_bf16.c",
        "Q4.29 0-ULP FP32 VLM w_gate Qwen4 shared_gate_add_bf16 kernel; banz_qwen4_runner only",
    ),
    "qwen4_moe_gat_fast_p2.c": (
        "banz_moe_mme_ops_bf16.c",
        "Q4.30/Q4.32 0-ULP 2-row pipelined L2-cached (no SW_L0CS) 2048B-burst MoE gather kernel; banz_qwen4_runner only",
    ),
}

# Queued standalone `.c` kernels: EMPTY since `gdn_recurrent.c` and `sigmoid_mul_bf16.c`
# are both compiled and shipped in `kernels/src/` (79 `.c` sources on disk: 75 Wave-6 + 3 Wave-7/8 + 1 Wave-10).
PENDING_KERNEL_PREREQS: Dict[str, Tuple[str, str]] = {}

# Canonical 76-lever registry keys (`engine/src/speed_levers.cpp` == `server/src/speed_levers.rs`).
CANONICAL_LEVERS_76: FrozenSet[str] = frozenset({
    "adaptive_curve_k", "adaptive_spec_depth", "async_cached_ccb", "b2b_no_fence",
    "barrier_collapse", "batched_drafter_oncard", "batched_dsa_indexer_mme",
    "cascade_prefix_attn", "chained_step_ecb", "decode_compact_elfs", "dense_fp8_143",
    "depth2_enqueue_ahead", "dflash2_early_tap_overlap", "diag_k_scale_eq",
    "direct_scaleup_nic", "drafter_mode", "dynamic_edma_wd_ctxt", "ecb_cmd_sfg",
    "edma5_sram_prefetch", "enforce_4bit_kv_policy", "expert_parallel_moe",
    "fast_ar_shm", "fp6_weight_unpack", "fused_hc_post_norm", "fused_hc_pre_mix",
    "fwht_k_fp8_mme", "gdn_diag_inv16", "high_priority_stream", "hugepages_dma",
    "inner_layer_fusion", "kda_prefill_causal", "kv_mode", "lean_numa1_pin",
    "lm_head_fp8_143", "load_odirect", "mme_dual_out_03ff", "mme_grouped_moe_decode",
    "mme_grouped_moe_prefill", "mme_longctx_attn", "mme_prefill_flash_attn",
    "mme_prefill_flash_fp8", "mme_rmw_bf16_add", "nanoflow_mixed_step",
    "native_mtp_draft", "ocp_fp8_div2", "parallel_load_crc", "pdma_4mib_double_buf",
    "pdma_tx_bf16_add", "ple_conv_spec_rollback", "ple_host_pdma_overlap",
    "prefix_prefill_skip", "preserve_thinking", "prmoe_expert_dedup", "prmoe_f8mac",
    "prmoe_fp8_act", "prmoe_grp8_decode", "prmoe_swz_f8", "prompt_lookup_spec",
    "qo_side_fwht", "qwen4_swz_f8",
    "raw_fence_spin", "reasoning_effort", "resident_hot_swap", "skip_load_crc",
    "slim_decode_splitkv_short", "slim_decode_swiglu_elf", "split_half_mme_ar",
    "splitkv_int4_inline", "sram_arena_persist", "sram_hot_expert_pin",
    "sram_lm_head_shortlist", "static_qman_5edma", "sub4_weight_unpack",
    "tdp_600w_lock", "thinking_always_on", "tpc_two_boxes", "two_lane_directwave",
    "warm_tpc_icache",
})

# Wave-16/18/20 experimental levers (default OFF until silicon-verified; gated by --allow-experimental).
# Note: `device_penalty_mask` (Qwen4) and `dsa_ecb_ptr_swap` (GLM-5.3 / DSA) were silicon-promoted Safe in Wave 18.
# `wave_mme_arc_op9` opts into internal-cleared custom MME ARC fw_v1.2a ABI v4 single-CCB unbroken op9 + ELFs #84/#85.
WAVE16_EXPERIMENTAL_LEVERS: FrozenSet[str] = frozenset({
    "edma_sram_prefetch",
    "wave_mme_arc_op9",
    "wave_mme_fp8_moe",
})

# Canonical 12 levers tagged `LeverSafety::Experimental` in `speed_levers.{cpp,rs}` + 4 Wave-16 experimental levers
# (Wave 9 promoted `prefix_prefill_skip`, `direct_scaleup_nic`, `mme_prefill_flash_attn` -> Safe).
CANONICAL_EXPERIMENTAL_LEVERS: FrozenSet[str] = frozenset({
    "chained_step_ecb", "diag_k_scale_eq", "edma5_sram_prefetch",
    "expert_parallel_moe", "fp6_weight_unpack", "fwht_k_fp8_mme",
    "mme_prefill_flash_fp8", "native_mtp_draft",
    "prmoe_expert_dedup", "sram_hot_expert_pin",
    "sub4_weight_unpack", "two_lane_directwave",
}) | WAVE16_EXPERIMENTAL_LEVERS

# Keys present in Qwen4 `set_kv` that unconditionally `return false` ([internal #41b N-5]).
ALWAYS_REJECTED_QWEN4_LEVERS: FrozenSet[str] = frozenset({
    "flash_exp2_poly", "mme_attn_fast_f8",
})

# Exact per-runner accepted `--lever` key sets (canonical 76 via delegation + direct `set_kv`/`parse_kv`,
# excluding keys that unconditionally return false). Cross-checked verbatim against C++ in pytest!
ACCEPTED_LEVERS_QWEN4_TP1: FrozenSet[str] = CANONICAL_LEVERS_76 | frozenset({
    "async_shadow_prefix_ckpt", "async_step_ring_v2", "auto_sram_activations", "b16_wall_opt",
    # Batch limits and mixed ring ownership are process environment settings.
    "batch_prefill_allow_sys_ckpt", "batched_dflash2_serve", "compact_slot_decode", "dense_fp8_mme",
    "df2_draft_fp8", "gdn_mega_24tpc", "hc_pre_mix_t1_fp8", "hc_silu_f8", "host_pdma_opt",
    "inchain_topk64", "lazy_cow_spec", "mega_post_f8", "mixed_prefill_decode", "mme_b2b_no_eb",
    "mme_hw_autosignal", "moe_mme_min_b", "o1_conv1d_cow", "pchain_v2_dag", "prefill_seg_cache",
    "prefix_ckpt_min_tokens", "prompt_lookup_fastpath", "qman_compaction", "qman_delta_compaction",
    "qsa_sparse_idx", "router_topk_fast", "spec_megachain_k1", "splitkv_int4_24tpc",
    "stdio_batched_events", "topk64_fast", "tpc_shadow_preload_fix", "wave_mme_arc_op9_dedup",
    "wave_mme_arc_v5", "wave_mme_arc_v5_dyn_patch",
    "horiz_gemm_fusion", "kv_idx_box1", "sram_resident_gdn_state", "tpc_icache_prefetch",
    "async_host_pipeline", "async_step_ring", "async_step_ring_depth",
    "batch_prefill_serve", "c5_causal_ver_suf", "c5_fast_f8_interior", "c5_shared_m64_verify",
    "c5_tok_major_vec_sc", "cached_ccb", "depth2_enqueue", "device_penalty_mask", "device_topk_sample",
    "df2_draft_fused_kernel",
    "df2_draft_fused_norm", "df2_early_ov_fused", "df2_fast_draft",
    "df2_topk_merge_oncard", "dflash2_block_size", "dflash2_tap", "down_split", "edma_sram_prefetch", "enable_epoch_snapshot",
    "fast_fp8_dequant", "force_mme_moe_oracle", "fp8_hw", "fused_gdn_norm_sig",
    "fused_moe_epilogue", "fused_qsa_norm_rope", "fused_swiglu_f8", "fwht_kv",
    "gdn_slim_split_v2", "gpu_sampler", "hc_pre_mix_t8", "hugepage_prefix_cache", "incr_kv_deq",
    "index_share_for_mtp_iteration", "int4_kv_swizzled", "kv_deq_idx",
    "kv_qpatch_coalesce", "kv_quant_idx", "lm_head_fp8", "mme_moe_scale_mode",
    "mme_prefill_flash_resident", "mme_prefill_flash_sm1p", "moe_ecb_template_patch",
    "moe_scale_mode", "mtp_conf_threshold", "mtp_draft_k", "no_soset_churn",
    "pchain_autosig", "pchain_dep_waits", "pchain_max_bars", "pchain_preload",
    "pchain_timeout_ms", "perslot_spec_ctrl", "ple_overlap", "prefill_chunk", "prefill_chunk_2048",
    "prefill_fa_bf16_shadow", "prefill_fused_ops", "prefill_interleave_slice",
    "prefill_pool_trim", "prepared_chain", "prmoe_f8mac",
    "prmoe_f8mac_dedup_t8", "prmoe_f8mac_grp", "prmoe_f8mac_reg2_t8",
    "prmoe_gu_swiglu_fp8", "prmoe_ksplit", "pure3bit", "qman_mme_tpc_overlap", "qwen4_gdn_mega",
    "qwen4_gdn_mega_v8", "qwen4_gdn_mega_v8_v2", "roce_deterministic", "skip_crc",
    "slim_splitkv_short", "slim_swiglu", "spec_sampled_verify", "sram_hot_pin",
    "sram_scratch", "swz_f8", "system_prefix_checkpoint", "verify_sched_overlap",
    "warm_icache", "wave_mme_arc_op9", "wave_mme_fp8_moe", "wy_chunk_size", "wy_min_t", "wy_prefill",
    # v1.10 serving levers (tools/banz_qwen4_runner.cpp EngineLevers::set_kv)
    "chain_slab_mib", "df2_yield_to_prefix", "fair_mixed_steps", "mixed_piggyback_tokens",
    "prefill_shortest_first", "wy_pool_headroom_mib",
})

ACCEPTED_LEVERS_QWEN4_TP: FrozenSet[str] = CANONICAL_LEVERS_76 | frozenset({
    "c5_tok_major_vec_sc", "cached_ccb", "cascade_attn_fp8", "cascade_prefix_len",
    "down_split", "enable_epoch_snapshot", "fast_fp8_dequant", "fp8_hw",
    "fused_gdn_norm_sig", "fused_qsa_norm_rope", "fwht_kv", "gdn_slim_split_v2",
    "gpu_sampler", "index_share_for_mtp_iteration", "int4_kv_swizzled", "lm_head_fp8",
    "mme_attn_fp8", "mme_attn_min_kv", "mme_attn_tile", "mme_moe_scale_mode",
    "moe_ecb_template_patch", "moe_scale_mode", "mtp_conf_threshold", "mtp_draft_k",
    "prefill_chunk", "prepared_chain", "prmoe_f8mac", "prmoe_ksplit", "pure3bit",
    "qo_fwht", "roce_deterministic", "roce_min_bytes", "skip_crc",
    "slim_splitkv_short", "slim_swiglu", "split_half_ar", "split_half_ar_min_bytes",
    "splitkv_force_splits", "splitkv_int4", "splitkv_l0_cache", "sram_hot_pin",
    "sram_scratch", "swz_f8", "unify_dflash2_skv_splits", "warm_icache",
    "mme_b2b_no_eb", "mme_hw_autosignal", "qman_compaction", "qman_delta_compaction",
    "tpc_icache_prefetch", "tpc_shadow_preload_fix",
    "wy_chunk_size", "wy_min_t", "wy_prefill",
})

ACCEPTED_LEVERS_GLM53: FrozenSet[str] = CANONICAL_LEVERS_76 | frozenset({
    "auto_sram_activations", "cache_shared_bf16", "dense_fp8_kda", "df2_draft_fp8", "df2_oncard_topk64",
    "dsa_prefill_single_plan", "dsa_selective_kv_deq", "dsa_union_gather_f8", "hc_fn_splitk_bgemm",
    "horiz_mme_fusion", "inchain_topk64", "kda_mega", "kda_wy_full_hilo", "lazy_cow_spec", "mhc_24tpc",
    "mhc_sink_norm_parallel", "mla_batch16_t1", "mme_hw_autosignal", "o1_conv1d_cow",
    "op9_skip_gather_f8", "overlap_ar_dequant", "pchain_v2_dag", "prompt_lookup_fastpath",
    "qman_compaction", "qman_delta_compaction", "roce_inchain_doorbell", "router_topk_fast",
    "spec_megachain_k1", "topk64_fast", "tp4_pin_threads", "tpc_shadow_preload_fix",
    "wave_mme_arc_op9_dedup", "wave_mme_arc_v5", "wave_mme_arc_v5_dyn_patch", "wy_full_hilo",
    "mme_b2b_no_eb", "shm_mapped_ar", "tpc_icache_prefetch",
    "ar_deq_overlap", "async_host_pipeline", "batch16_qabs_oabs_mme", "batch_mla_absorb",
    "batch_prefill_serve", "cache_drafter_batch", "cache_roce_det_launch",
    "cached_ccb", "clear_thinking", "cross_layer_mme_tpc_overlap", "det_roce_ar",
    "device_penalty_mask", "device_roce_doorbell",
    "device_route_sort", "device_route_sort_dn", "device_topk_sample", "df2_draft_fused_kernel",
    "dsa_cache_macro", "dsa_dbl_buf", "dsa_ecb_ptr_swap", "dsa_mme_prefill", "dsa_mme_skip_empty",
    "dsa_sram_bf16_attn", "dsa_sram_indexer", "dual_stream_sob_probe", "enable_epoch_snapshot",
    "epoch_snapshot", "fast_conv_commit", "fast_fp8_deq_mode1", "flash_exp2_mode",
    "fold_moe_sh_gu_deq", "fused_kda_onorm", "fused_kvq_scatter",
    "fused_mhc_post_ms", "fused_mla_tr", "fused_swiglu_f8", "fwht_kv",
    "gen_dsa_sparse", "glm_down_24box", "glm_down_24box_verify", "h2d_coalesce",
    "hugepage_prefix_cache",
    "index_share_for_mtp", "index_share_for_mtp_iteration", "index_share_verify",
    "kda_slim_split_v2", "kda_vlm_fast", "kda_wy_delta_hilo", "kda_wy_f32_aux",
    "kda_wy_f32_io", "kda_wy_hilo_fp32",
    "kda_wy_shared_tmpl", "kv_seq_shard", "lm_head_fp8", "lossy_oracle_verified",
    "mhc_ms_multi_tpc", "mhc_sink_norm_f8", "mixed_prefill_decode", "mixed_prefill_decode_df2",
    "mla_attn_box1", "mme_moe_scale_mode",
    "moe_ecb_template_patch", "moe_mla_overlap", "moe_mme_min_tokens", "moe_verify_pin_tpc",
    "mtp_conf_threshold", "mtp_draft_k", "oncard_verify_max_batch",
    "pchain_dep_waits", "perslot_spec_ctrl", "prefill_interleave_slice", "prefill_seg_cache",
    "prepared_chain", "prmoe_1box", "prmoe_expert_major", "prmoe_f8mac", "prmoe_f8mac_grp",
    "prmoe_gu_swiglu_fp8", "prmoe_reg2_t8", "qman_mme_tpc_overlap", "roce_min_bytes",
    "roce_skip_redundant_votes", "roce_zero_copy_post",
    "sampled_spec_verify", "skip_crc", "slim_splitkv_short", "slim_swiglu",
    "split_half_ar", "split_half_min_bytes", "sram_hot_act", "sram_scratch",
    "system_prefix_checkpoint", "uniform_tail_verify", "warm_icache", "wave_mme_arc_op9", "wave_mme_fp8_moe", "wy_chunk",
    "wy_chunk_size", "wy_prewarm",
})

# The spec-driven runner takes the canonical registry levers (`--lever k=v`, `--allow-experimental`),
# plus the Wave-16 safe/experimental keys accepted by `apply_wave16_kv` in `tools/banz_unified_runner.cpp`.
ACCEPTED_LEVERS_UNIFIED: FrozenSet[str] = CANONICAL_LEVERS_76 | CANONICAL_EXPERIMENTAL_LEVERS | frozenset({
    "device_topk_sample",
    "device_penalty_mask",
    "dsa_ecb_ptr_swap",
})

# Audited Day-1 DeepSeek V4.1 / MLA+Engram serving environment levers.
# Entries with `opt_in_only=True` default to "0" and are ready to enable with `opt_in_value` ("1").
DAY1_DSV41_ENV_LEVERS: Dict[str, Dict[str, Any]] = {
    "BANZ_DSV41_CONC_PREFILL_BUDGET": {
        "default": "512", "opt_in_only": False,
        "description": "Anti-stall concurrent prefill slice budget (tokens) when decode slots are active",
    },
    "BANZ_DSV41_SUFFIX_DRAFT": {
        "default": "1", "opt_in_only": False,
        "description": "Zero-weight suffix/prompt-lookup speculative drafting",
    },
    "BANZ_DSV41_GOODPUT_K": {
        "default": "1", "opt_in_only": False,
        "description": "Dynamic goodput-optimal speculative draft depth K selector",
    },
    "BANZ_DSV41_NEXTN": {
        "default": "auto", "opt_in_only": False,
        "description": "Auto-enable on-card DSpark/MTP NextN drafter stages when pack supports them",
    },
    "BANZ_DSV41_MTP_MAX_SLOTS": {
        "default": "24", "opt_in_only": False,
        "description": "Maximum concurrent MTP speculative decode slots (raised from 8 to 24)",
    },
    "BANZ_DSV41_MTP_TREE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable single-user confidence-guided speculative tree drafting inside b=8 (depth-0/depth-1 branching)",
    },
    "BANZ_DSV41_MTP_TREE_SPLIT_P": {
        "default": "0.65", "opt_in_only": True, "opt_in_value": "0.65",
        "description": "Top-1 softmax probability threshold below which single-user MTP branches into a speculative tree (requires p2 >= 0.15)",
    },
    "BANZ_DSV41_MTP_CONF_GATE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable multi-slot (B>=4) confidence-gated adaptive draft depth and bucket slack redistribution inside b=48/64/96",
    },
    "BANZ_DSV41_MTP_CONF_MIN_P": {
        "default": "0.12", "opt_in_only": True, "opt_in_value": "0.12",
        "description": "Cumulative draft probability early-stop threshold for confidence-gated multi-slot MTP drafting (min k=1)",
    },
    "BANZ_DSV41_BUCKETS": {
        "default": "1,8,24,32,48,64,96,128,512,2048", "opt_in_only": False,
        "description": "Compiled MME/step batch buckets (includes b=96 for high-concurrency decode/verify)",
    },
    "BANZ_DSV41_MME_IDX": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Opt-in ready MME-accelerated sparse indexer scoring path",
    },
    "BANZ_DSV41_FP8_MME": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Opt-in ready FP8 E4M3 MME GEMM path",
    },
    "BANZ_DSV41_VMOE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "silicon_status": "opt_in_pending_silicon_proof",
        "hbm_delta_gib": 0.0,
        "speed_impact": "On-device C=1..8 Vector-MoE avoiding low-concurrency MME tile underfill",
        "description": "Opt-in on-device C=1..8 Vector-MoE dispatch/execution path (default OFF until silicon-proven)",
    },
    "BANZ_DSV41_DENSE_FP8": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "silicon_status": "opt_in_pending_silicon_proof",
        "hbm_delta_gib": -2.74,
        "speed_impact": "Boot-time tight PoT FP8_143 dense weights freeing ~2.74 GiB HBM/rank and cutting dense read BW ~2x",
        "description": "Opt-in boot-time tight PoT FP8_143 dense projection weights freeing 2.74 GiB HBM/rank (default OFF until silicon-proven)",
    },
    "BANZ_DSV41_DENSE_FP8_INPLACE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "silicon_status": "opt_in_pending_silicon_proof",
        "hbm_delta_gib": -3.82,
        "speed_impact": "In-place boot-time tight PoT FP8_143 dense weights freeing up to 3.82 GiB HBM/rank with zero staging copy",
        "description": "Opt-in in-place boot-time tight PoT FP8_143 dense weights freeing up to 3.82 GiB HBM/rank (default OFF until silicon-proven)",
    },
    "BANZ_DSV41_ROCE_KSOB": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "silicon_status": "opt_in_pending_silicon_proof",
        "hbm_delta_gib": 0.0,
        "speed_impact": "In-chain hardware kSob RoCEv2 AllReduce removing host sync barriers from TP/EP collectives",
        "description": "Opt-in in-chain hardware kSob RoCEv2 AllReduce (default OFF until silicon-proven)",
    },
    "BANZ_DSV41_DENSE_FP8_INLINE_MIN_ROWS": {
        "default": "64", "opt_in_only": True, "opt_in_value": "64",
        "description": "Minimum batch rows to inline-expand Dense FP8 into StepExecutor chains (keeps decode chains lean with zero slab spill)",
    },
    "BANZ_DSV41_HC_MIXES_INLINE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Inline-expand Hyper-Connection Mixes MME ops directly into StepExecutor chains for prefill buckets",
    },
    "BANZ_DSV41_HC_MIXES_INLINE_MIN_ROWS": {
        "default": "64", "opt_in_only": True, "opt_in_value": "64",
        "description": "Minimum batch rows to inline-expand Hyper-Connection Mixes MME ops into StepExecutor chains",
    },
    "BANZ_DSV41_MME_ATTN_PINGPONG": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Dual-bank 20 MiB SRAM ping-pong MME attention fusing QK/softmax/PV/merge across adjacent KV tiles",
    },
    "BANZ_DSV41_MME_ATTN_FUSE_CHUNKS": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse consecutive attention Q-chunks into a single cached PreparedChain per layer",
    },
    "BANZ_DSV41_MME_ATTN_MAX_FUSED_TILES": {
        "default": "256", "opt_in_only": True, "opt_in_value": "256",
        "description": "Maximum KV tiles per fused multi-chunk attention PreparedChain",
    },
    "BANZ_DSV41_MME_ATTN_FP8": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Opt-in native FP8_143 MME attention QK^T and PV for 2x prefill MME throughput",
    },
    "BANZ_DSV41_MME_ATTN_FP8_PV": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable FP8_143 MME for attention PV matmul when BANZ_DSV41_MME_ATTN_FP8=1",
    },
    "BANZ_DSV41_MME_IDX_B2B": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable MME back-to-back barrier elision across indexer S-tiles and R-tiles",
    },
    "BANZ_DSV41_MME_IDX_FUSE_WPROJ": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse indexer weight projection MME directly into the cached indexer score chain",
    },
    "BANZ_DSV41_MME_IDX_FUSE_EMIT": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse post-AllReduce indexer select and emit ops into one cached async PreparedChain",
    },
    "BANZ_STEP_ZERO_DRAIN_REPLACE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Eliminate host wait drains around async replace_fn hooks in StepExecutor using FIFO stream ordering",
    },
    "BANZ_DSV41_ROCE_KSOB_MIN_BYTES": {
        "default": "4096", "opt_in_only": True, "opt_in_value": "4096",
        "description": "Minimum AllReduce payload bytes for in-chain HW kSob RoCEv2 (enables b=1 10-20 KiB HW AllReduce)",
    },
    "BANZ_DSV41_PREFILL_AR_BF16": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Opt-in BF16 wire compression for prefill FP32 ffn_allreduce (halves RoCE bytes per 2K chunk)",
    },
    "BANZ_DSV41_PREFILL_AR_BF16_MIN_ROWS": {
        "default": "256", "opt_in_only": True, "opt_in_value": "256",
        "description": "Minimum batch rows for BF16 prefill ffn_allreduce wire compression",
    },
    "BANZ_DSV41_COMPACT_MOE_TIGHT_M": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Dynamic per-expert {16,32,64,128,256} Tight-M bucketing skipping 0-count experts and cutting ~2.7x padded MoE rows",
    },
    "BANZ_DSV41_TIGHT_M_BATCH_RESCALE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Batch Tight-M post-MME rescales via 24-TPC Mode-2 (cuts 5,840 rescale ops down to 80 per 40-layer step)",
    },
    "BANZ_DSV41_COMPACT_MOE_LAZY_FIXED_CHAIN": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Defer fixed-bucket CompactMoE PreparedChain allocation when Tight-M is active (saves 65-80 MiB chain_slab per bucket)",
    },
    "BANZ_TEMP_ECB_MIB": {
        "default": "16", "opt_in_only": True, "opt_in_value": "16",
        "description": "Host-shared temporary chain ECB ring size in MiB (16 slots x 1 MiB eliminates 512 KiB spills)",
    },
    "BANZ_TEMP_ECB_HOST_DIRECT": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Execute dynamic temp chains directly from host_shared ECB ring without synchronous H2D PDMA staging",
    },
    "BANZ_STEP_FAMILY_ROWS": {
        "default": "", "opt_in_only": True, "opt_in_value": "8,96,2048",
        "description": "Comma-separated bucket row counts to capture per-op-family hardware X-ray timings on rank 0",
    },
    "BANZ_DSV41_COMPACT_MOE_TRUE_OVERLAP": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Use dedicated per-SRAM-slot explicit SOB slots for true 4-slot Quad-SRAM TPC unpack / Dual-MME overlap in Tight-M CompactMoE",
    },
    "BANZ_DSV41_ROCE_KSOB_SINGLE_LINK_BYTES": {
        "default": "262144", "opt_in_only": True, "opt_in_value": "262144",
        "description": "Payload threshold below which in-chain kSob RoCEv2 AllReduce stays on 1 link per peer instead of 3-link fan-out",
    },
    "BANZ_DSV41_VMOE_FLAT_M0": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Cost-weighted flattened 1D (ae, nt) Mode 0 partition across 24 TPCs in MXFP4 VMOE",
    },
    "BANZ_DSV41_SKIP_PREFILL_LM_HEAD": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Skip final_norm and lm_head on non-final prefill chunks and slim lm_head to requested rows on large prefill buckets",
    },
    "BANZ_DSV41_DENSE_FP8_MTP": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable native FP8_143 dense weights on DSpark MtpDraft (L40..L42) and MtpCommit (L40.mtp_main_proj + mla_qkv_a_proj)",
    },
    "BANZ_DSV41_PROF_MTP": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Print per-step and summary MtpDraft/MtpCommit latency breakdown ([PROF_MTP]) to stderr",
    },
    "BANZ_DSV41_MTP_DRAFT_MAX_SLOTS": {
        "default": "0", "opt_in_only": True, "opt_in_value": "24",
        "description": "Optional cap on concurrent sequences packed per batched MtpDraft launch (0 = max 24 slots / 120 rows)",
    },
    "BANZ_TEMP_ECB_FAST_COMPILE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Use Zero-Shadow Broadcast direct-to-ring temp ECB emission and overlap H2D PDMA with CPU chain compile",
    },
    "BANZ_DSV41_VMOE_M1_SPLIT_REM": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Token-sliced remainder N-tile partitioning across 24 TPCs in MXFP4 VMOE Mode 1 to eliminate tail imbalance",
    },
    "BANZ_DSV41_COMPACT_MOE_FUSED_MID": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse CompactMoE post-Up-MME rescale, clamped SwiGLU, UE8M0 Q32, and FP8_143 row quantization into one TPC pass",
    },
    "BANZ_DSV41_COMPACT_MOE_FUSED_GATHER_F8": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse CompactMoE Phase-1 token gather and BF16-to-FP8_143 row quantization into one single-read VLM pass",
    },
    "BANZ_DSV41_MME_ATTN_KS3": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable 3-bank K/S QK-ahead BF16 ping-pong pipeline in MME FlashAttention to hide softmax latency",
    },
    "BANZ_DSV41_MME_ATTN_B2B": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable explicit MME HW auto-signal and B2B execution-barrier elision in MME FlashAttention chains",
    },
    "BANZ_DSV41_MME_ATTN_TEMP_FIRST": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Use 2-hit adaptive temp-chain promotion with overlapped scratch H2D PDMA on first-seen MME attention signatures",
    },
    "BANZ_DSV41_MME_ATTN_DENSE_COMP_FAST": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Skip synchronous mask D2H on dense compressed-KV layers when contiguous prefix layout is proven exact",
    },
    "BANZ_DSV41_MME_IDX_EXPLICIT_SOB": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Use explicit 24-SOB dual-bank MME-TPC overlap and early K-tile prefetch in FP8 MME indexer",
    },
    "BANZ_DSV41_MME_ATTN_MIN_ROWS": {
        "default": "256", "opt_in_only": True, "opt_in_value": "64",
        "description": "Minimum launch row bucket to dispatch BF16 MME FlashAttention instead of TPC decode attention",
    },
    "BANZ_DSV41_MME_ATTN_BQ": {
        "default": "0", "opt_in_only": True, "opt_in_value": "32",
        "description": "Global query chunk size override (0=auto, 16, 32, or 64) for MME FlashAttention",
    },
    "BANZ_DSV41_MME_ATTN_SMALL_BQ": {
        "default": "0", "opt_in_only": True, "opt_in_value": "16",
        "description": "Query chunk size override (0=auto 16, 16, 32, or 64) for MME FlashAttention on rows < 256 buckets",
    },
    "BANZ_DSV41_MME_ATTN_TEMP_FAST": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable zero-shadow fast broadcast compilation on MME FlashAttention temp-chain launches",
    },
    "BANZ_DSV41_MME_ATTN_PIPE_D2H": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Pipeline 4-slice async D2H mask transfers with parallel tile packing in MME FlashAttention",
    },
    "BANZ_DSV41_HOT_EXPERT_FP8_MIB": {
        "default": "0", "opt_in_only": True, "opt_in_value": "4096",
        "description": "Per-card HBM budget in MiB for caching top hot routed experts pre-unpacked in native FP8_143",
    },
    "BANZ_DSV41_HOT_EXPERT_FP8_WARMUP": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Warmup steps before populating hot-expert native FP8_143 HBM cache (0 = static boot prefill)",
    },
    "BANZ_DSV41_VMOE_HOT_RESERVE_GIB": {
        "default": "1.5", "opt_in_only": True, "opt_in_value": "1.5",
        "description": "Backbone HBM reserve in GiB kept free when auto-sizing VmoeCache HotFp8Bank (clamped 0.5..32.0)",
    },
    "BANZ_DSV41_VMOE_HOT_SKEW_ALLOC": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable flat global slot pool with skew-weighted variable k_L (1..8) per-layer hot FP8 expert allocation",
    },
    "BANZ_DSV41_VMOE_HOT_DELTA_SWAP": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Preserve surviving hot FP8 expert slots in-place during adapt and unpack only newly promoted delta entries",
    },
    "BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Replace blocking host wait_chain in async kSob RoCEv2 with in-CCB hardware pre-signal TPC ECB fence",
    },
    "BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT_MAX_BYTES": {
        "default": "262144", "opt_in_only": True, "opt_in_value": "262144",
        "description": "Max payload bytes for hardware pre-signal no_host_wait in async kSob RoCEv2 (0 disables)",
    },
    "BANZ_DSV41_ROCE_KSOB_SPLIT_FFN": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Split async kSob ffn_allreduce (0=off, 1=vmoe buckets only, 2=all buckets)",
    },
    "BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_MIN_ROWS": {
        "default": "64", "opt_in_only": True, "opt_in_value": "64",
        "description": "Min bucket rows for BANZ_DSV41_ROCE_KSOB_SPLIT_FFN=2 on non-VMoE buckets (64 keeps b=48 at 1 phase, splits b=64/96/2048)",
    },
    "BANZ_DSV41_ROCE_KSOB_RS_AG": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable in-chain HW kSob 2-phase ReduceScatter+AllGather (2x less wire, 4x less TPC reduce, RX-only Phase 1)",
    },
    "BANZ_DSV41_ROCE_KSOB_RS_AG_MIN_BYTES": {
        "default": "524288", "opt_in_only": True, "opt_in_value": "524288",
        "description": "Minimum payload bytes for in-chain HW kSob 2-phase RS+AG (default 512 KiB)",
    },
    "BANZ_DSV41_ROCE_KSOB_MAX_BYTES": {
        "default": "67108864", "opt_in_only": True, "opt_in_value": "67108864",
        "description": "Max payload bytes for multi-chunk pipelined in-chain HW kSob (default 64 MiB, covers b=2048 prefill)",
    },
    "BANZ_DSV41_ROCE_KSOB_WARM_ICACHE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Keep TPC L1 I-cache warm across kSob AllReduce launches after 1-time cold prime per dtype",
    },
    "BANZ_DSV41_ROCE_KSOB_RS_AG_DST_CACHE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Lock-free 2ns dst_va cache for in-chain kSob RS+AG (kills 88x/step 4-rank CPU spin barrier, -11 ms b=96)",
    },
    "BANZ_DSV41_ROCE_KSOB_TX_STAGE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "In-chain TPC pre_sig + 5-EDMA TX staging for RX-only zero-tx_sync DirectFullMesh on <=512 KiB (-6 ms on b=8)",
    },
    "BANZ_DSV41_ROCE_KSOB_TX_STAGE_MAX_BYTES": {
        "default": "524288", "opt_in_only": True, "opt_in_value": "524288",
        "description": "Max payload bytes for in-chain 5-EDMA TX staging (default 512 KiB; 0 disables)",
    },
    "BANZ_DSV41_MTP_COMPACT_MOE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable isolated CompactMoE and VMOE dispatch on MTP draft graphs",
    },
    "BANZ_DSV41_KV_PREP_FUSED": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse mla_kv_norm+rope+quant and attn_o_rope_inverse+quant into single in-chain TPC kernels (-120 launches/step)",
    },
    "BANZ_DSV41_SHARED_MID_FUSED": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse shared-expert up rescale + SwiGLU/Q32 + down FP8 row quant into 1 TPC kernel (-80 launches & -80 barriers/step)",
    },
    "BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Emit FP8_143+row_scale directly from attn_oa_act_quant, mla_q_norm, and mhc_pre_attn_collapse (-128 launches & -3.44 GiB HBM/step)",
    },
    "BANZ_DSV41_DENSE_FP8_FUSE_QB_ROPE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse mla_q_b_proj post-MME rescale into rope_tail_bf16 (-40 launches, -40 barriers, -1.28 GiB HBM on b=2048)",
    },
    "BANZ_DSV41_DENSE_FP8_ATTN_OA": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Opt-in in-place FP8_143 attn_o_a_proj BGEMM (0 MiB net HBM) + kv_prep_fused Mode 3 direct FP8 input (default 0 preserves lossless BF16 MTP acceptance)",
    },
    "BANZ_DSV41_DENSE_FP8_FUSE_SHDOWN_COMBINE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse dsv4_shared_down post-MME rescale into moe_combine_shared modes 33/49 (-40 launches, -40 barriers, -800 MiB on b=2048)",
    },
    "BANZ_DSV41_PREWARM_BUCKETS": {
        "default": "6,8,24,48,64,96", "opt_in_only": True, "opt_in_value": "6,8,24,48,64,96",
        "description": "Decode buckets (<=96) dummy-stepped at boot in prewarm() before KV reset to kill first-request 2.2s cold compile stalls",
    },
    "BANZ_DSV41_MME_IDX_KSOB_AR": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Route BF16 idx_allreduce through in-chain HW kSob RoCEv2 and unlock score_async+fuse_wproj overlap with mla_q_b_proj",
    },
    "BANZ_DSV41_MME_IDX_CAND_PROBE_GPU": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Run 24-TPC on-device cand prefix-uniformity probe on L20 (6 KiB read vs 16 MiB D2H copy + CPU memcmp)",
    },
    "BANZ_DSV41_MME_ATTN_PROG_WAVE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Geometric progressive wave splitting (16->40->96->224) for 1-shot temp_first MME attention chains to hide H2D/ECB compile behind GPU",
    },
    "BANZ_DSV41_MME_ATTN_PREFILL_BQ": {
        "default": "128", "opt_in_only": True, "opt_in_value": "128",
        "description": "Prefill Q-chunk block size for MME FlashAttention on rows>=1024 (128=M=2048 halving tiles & cutting ~6.2 GiB random K-gathers in 38.1 MiB SRAM, 64=legacy)",
    },
    "BANZ_DSV41_COMPACT_MOE_PHASE_SPLIT": {
        "default": "2", "opt_in_only": True, "opt_in_value": "2",
        "description": "Phase-Split async pipelining in CompactMoE (2=2-stage kickoff cutting 40 GPU drains/step [default], 1=3-stage, 0=off)",
    },
    "BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT": {
        "default": "12", "opt_in_only": True, "opt_in_value": "12",
        "description": "Minimum hot-expert coverage percentage (0..100) before CompactMoE Tight-M splits hot-HBM vs cold-SRAM loops (12% keeps MTP 37.5% ON and avoids low-hit backbone overhead)",
    },
    "BANZ_DSV41_COMPACT_MOE_FUSED_UNPACK_W13": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse cold expert w1+w3 MXFP4->FP8 SRAM unpack into one 24-TPC mode 3 launch (-1,080 launches/step on b=96, -2,040 on b=2048)",
    },
    "BANZ_DSV41_COMPACT_MOE_ARC_WAVE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Persistent Template ECB Wave-Loop (24.1x faster host MoE patch on stock SCAL) + ARC v17 ABI v5 auto-upgrade when present",
    },
    "BANZ_DSV41_COMPACT_MOE_ONCHIP_PATCH": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable on-chip TPC banz_patch_mme_ecb pass for CompactMoE template ECB patching (0=host AVX-512/AVX2 streaming)",
    },
    "BANZ_DSV41_COMPACT_MOE_SMALL_M8": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable M=4 small-expert Tight-M sub-bucket, M_exp<=8 cap, and k_up=2/4 zero-gap kickoff on rows<=96 (-25% packed rows on b=96)",
    },
    "BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable per-layer hot-expert FP8 HBM bypass in CompactMoE without global k/n_local gate (supports skew-weighted variable k_L)",
    },
    "BANZ_DSV41_HC_MIXES_OVERLAP": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Plan-cached zero-host-cost concurrent MME hc_mixes_bf16 + TPC mhc_ms_bf16 overlap",
    },
    "BANZ_DSV41_HC_MIXES_FUSE_SINKHORN": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse mhc_sinkhorn_f32 into banz_dsv4_hc_norm_q32_bf16 (flags |= 16), eliminating 80 Sinkhorn TPC launches & GPU barriers/step across all buckets",
    },
    "BANZ_DSV41_HC_MIXES_FUSE_MS_POST": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Upgrade immediate mhc_ms_post_bf16 producers (rows >= 1) to mode=3 (P6-15 fused ms_out), eliminating 77/80 mhc_ms_bf16 launches & 6.4 GiB HBM re-reads",
    },
    "BANZ_DSV41_HC_MIXES_SUPER_POST_NORM": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Experimental Post-to-Next-Pre Super-Kernel (keep 0: reads next-sublayer pre before dynamic hc_mixes+Sinkhorn updates it; use FUSE_MS_POST=1 instead)",
    },
    "BANZ_DSV41_HC_MIXES_SUPER_MIN_ROWS": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Minimum row bucket for Post-to-Next-Pre Super-Kernel activation (range 1..4096)",
    },
    "BANZ_DSV41_HC_MIXES_SUPER_FUSE_Q_SINK": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Fuse absorbed mhc_pre_attn_collapse Sinkhorn into mla_q_norm (flags |= 16) when Super-Kernel is active",
    },
    "BANZ_DSV41_ROCE_FUSED_REDUCE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Direct-RX Fused RoCE AllReduce: skip 5-EDMA TX_STAGE and standalone pl_reduce by reducing peer RX slots directly inside mhc_ms_post_bf16 and banz_dsv4_moe_combine_f32",
    },
    "BANZ_DSV41_ROCE_FUSED_REDUCE_MAX_BYTES": {
        "default": "524288", "opt_in_only": True, "opt_in_value": "524288",
        "description": "Payload byte ceiling for Direct-RX Fused RoCE AllReduce (default 524288 = 512 KiB)",
    },
    "BANZ_DSV41_KSOB_FFN_AR_BF16": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "In-chain BF16 wire transport for FP32 ffn_allreduce inside kSob RoCE across b=1..2048 (halves wire bytes, 1-link on b=6, zero sync casts on b=2048)",
    },
    "BANZ_DSV41_COMPACT_MOE_PAIR_UNPACK": {
        "default": "auto", "opt_in_only": True, "opt_in_value": "auto",
        "description": "2-expert dual-slot batched MXFP4->FP8 SRAM unpack + 4-GEMM B2B MME burst in CompactMoE (auto=ON for rows<=128, halves cold unpack launches)",
    },
    "BANZ_DSV41_COMPACT_MOE_RMW3OP": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Single-loop 3-OP SRAM pipelined MoE (keeps gu & act in SRAM, overlaps w2 MME with next-expert unpack_w13 on b=6..96)",
    },
    "BANZ_DSV41_COMPACT_MOE_DECODE_WAVE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable Persistent Template ECB Wave-Loop (Path A) on small-batch decode (rows<=128) to cut CompactMoE host ECB compile from ~5 ms to <1.5 ms",
    },
    "BANZ_DSV41_FAST_SHM_AR_MAX_BYTES": {
        "default": "0", "opt_in_only": True, "opt_in_value": "131072",
        "description": "Byte ceiling for Lock-Free AVX-512 PCIe-SHM Fast AllReduce on small decode buckets (e.g. 131072 puts b<=6 on ~18 us PCIe-SHM instead of RoCE)",
    },
    "BANZ_DSV41_DENSE_FP8_FFN_DUAL_F8": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Dual-emit FP8_143 + FP32 row_scale to trailing T12 inside mhc_pre_ffn_collapse alongside BF16 out_q (-40 shared_up quant launches/step)",
    },
    "BANZ_PREFIX_TOK_CACHE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Bounded bit-exact LRU Prompt Prefix Tokenization Cache in Rust server (-12 ms on warm 8K, -7 ms/turn on multi-turn for DeepSeek & Qwen4)",
    },
    "BANZ_DSV41_MTP_HIGH_BATCH_BLOCK": {
        "default": "3", "opt_in_only": True, "opt_in_value": "2",
        "description": "Auto-mode MTP draft depth for high-batch decode slots >= BANZ_DSV41_MTP_HIGH_BATCH_MIN_SLOTS (2 puts B=24 into exact b=72 + MtpDraft 48)",
    },
    "BANZ_DSV41_MTP_HIGH_BATCH_MIN_SLOTS": {
        "default": "17", "opt_in_only": True, "opt_in_value": "17",
        "description": "Minimum active decode slots at which BANZ_DSV41_MTP_HIGH_BATCH_BLOCK applies in Auto mode",
    },
    "BANZ_DSV41_MME_ATTN_DONOR_ECB_PATCH": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Compiled Donor Static ECB binary VA patcher for BF16 MME FlashAttention reader layers (67x faster reader dispatch, -35 to -50 ms on 8K prefill)",
    },
    "BANZ_DSV41_CP4_PREFILL": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable 4-way Context-Parallel (CP4) long-prompt prefill on TP4 (splits 8K+ prompts 2K/card in FP8, <3.8 GiB/card, 0 attention AllReduces)",
    },
    "BANZ_DSV41_CP4_MIN_TOKENS": {
        "default": "4096", "opt_in_only": True, "opt_in_value": "4096",
        "description": "Minimum contiguous uncached single-slot prefill tokens to trigger CP4 prefill (range 256..131072)",
    },
    "BANZ_DSV41_CP4_SLICE_ROWS": {
        "default": "512", "opt_in_only": True, "opt_in_value": "512",
        "description": "Per-rank CP4 prefill attention/FFN slice height R (allowed 128, 256, 512, 1024)",
    },
    "BANZ_DSV41_CP4_OVERLAP_UNPACK": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Overlap CP4 weight gather/unpack with compute on TP4 prefill",
    },
    "BANZ_DSV41_CP4_TRACE_LAYER": {
        "default": "-1", "opt_in_only": True, "opt_in_value": "-1",
        "description": "Diagnostic layer index for CP4 prefill per-op trace logging (-1 disables)",
    },
    "BANZ_DSV41_CP4_TRACE_SPLIT": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Split CP4 traced layer indexer sub-steps into synchronous chains for diagnostics",
    },
    "BANZ_DSV41_FANOUT_SPIN_US": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Microsecond spin window before sleeping in multi-rank decode fanout barrier",
    },
    "BANZ_DSV41_VISION": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable DeepSeek-V4.1-Flash 32L CPU AVX-512 Vision encoder sidecar (0 MiB HBM)",
    },
    "BANZ_DSV41_VISION_CPUS": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Optional CPU thread cap for DeepSeek-V4.1-Flash Vision encoder (0 = auto)",
    },
    "BANZ_DSV41_VISION_DIR": {
        "default": "", "opt_in_only": True,
        "description": "Override path to DeepSeek-V4.1-Flash Vision pack directory for tests and runner",
    },
    "BANZ_DSV41_VISION_FULL": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Run full 32-layer real-pack Vision validation in test_dsv41_vision",
    },
    "BANZ_DSV41_DIRECT_DECODE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable unbroken-chain Direct-SCAL decode engine on TP4 (Host-ECB patching, 45 MiB SRAM RMW-MoE, PCIe Fast-AR / RoCE kSob)",
    },
    "BANZ_DSV41_DIRECT_DECODE_MAX_ROWS": {
        "default": "96", "opt_in_only": True, "opt_in_value": "96",
        "description": "Maximum padded decode batch bucket for BANZ_DSV41_DIRECT_DECODE (allowed 6, 8, 24, 48, 64, 72, 96)",
    },
    "BANZ_DSV41_DIRECT_DECODE_AR_DRAIN": {
        "default": "", "opt_in_only": True,
        "description": "All-reduce drain policy for direct decode. Leave unset for the runner default.",
    },
    "BANZ_DSV41_DIRECT_DECODE_HOOK_STAGE": {
        "default": "", "opt_in_only": True,
        "description": "Direct decode hook stage. Leave unset for the runner default.",
    },
    "BANZ_DSV41_DIRECT_DECODE_PCIE_IO": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Opt-in direct TPC PCIe map_host I/O for DirectDecodeEngine (default 0 keeps all TPC I/O on HBM with RoCE and PDMA D2H)",
    },
    "BANZ_ONDEV_SPEC_LOOP": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable on-device speculative verification TPC kernel & lock-free 4-slot PCIe completion ring (DeepSeek + Qwen4)",
    },
    "BANZ_QWEN4_DIRECT_DECODE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable unbroken-chain Direct-SCAL decode engine for Qwen4-35B-A3B (zero host breaks, <=47 MiB SRAM, Host-ECB patching)",
    },
    "BANZ_QWEN4_DD_PROF": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Report decode and verify host timing to stderr",
    },
    "BANZ_QWEN4_DD_ASYNC_D2": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable depth-2 double-buffered async Host-ECB submission in Qwen4 Direct Decode",
    },
    "BANZ_QWEN4_DD_DEDUP_MOE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable expert-major deduplicated MoE down path for T>=16 in Qwen4 Direct Decode",
    },
    "BANZ_QWEN4_DD_PREMIX_T8": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Opt-in tiled mHC pre-mix kernel for T>=2 in Qwen4 Direct Decode",
    },
    "BANZ_VISION": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable on-card ViT vision tower and M-RoPE multimodal prefill",
    },
    "BANZ_VISION_ROWS": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Override M-RoPE position table row budget when BANZ_VISION=1",
    },
    "BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS": {
        "default": "32", "opt_in_only": True, "opt_in_value": "32",
        "description": "Maximum padded decode batch bucket for BANZ_QWEN4_DIRECT_DECODE (allowed 1, 2, 4, 5, 6, 8, 16, 24, 32)",
    },
    "BANZ_DSV41_VMOE_HOT_FP8_ADAPT_INTERVAL": {
        "default": "64", "opt_in_only": True, "opt_in_value": "64",
        "description": "Step interval for VMOE hot FP8 bank incremental adaptation (0=disable)",
    },
    "BANZ_DSV41_VMOE_HOT_FP8_MAX_SWAP": {
        "default": "16", "opt_in_only": True, "opt_in_value": "16",
        "description": "Maximum hot FP8 bank slots swapped per incremental adapt cycle (< 1.8 ms cap; 0=unlimited)",
    },
    "BANZ_CHAIN_SLAB_MIB": {
        "default": "0", "opt_in_only": True, "opt_in_value": "400",
        "description": "Override HBM chain slab reservation in MiB (0=caller default 200 MiB; e.g. 400 MiB prevents b=96 host ECB spills)",
    },
    "BANZ_DSV41_SUFFIX_MIN_DRAFTS": {
        "default": "4", "opt_in_only": True, "opt_in_value": "4",
        "description": "Minimum matched continuation tokens before SuffixDrafter overrides neural DSpark MTP",
    },
    "BANZ_DSV41_SUFFIX_MIN_EXPECTED": {
        "default": "3.2", "opt_in_only": True, "opt_in_value": "3.2",
        "description": "Minimum expected accepted tokens before SuffixDrafter overrides neural DSpark MTP",
    },
    "BANZ_DSV41_SUFFIX_PER_CHAT": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Isolate SuffixDrafter trie and 4-grams strictly per chat_id (wiped on forget_chat so prose chats never cross-pollute)",
    },
    "BANZ_DSV41_MTP_TREE_MAX_ROWS": {
        "default": "6", "opt_in_only": True, "opt_in_value": "6",
        "description": "Maximum total verify rows for BANZ_DSV41_MTP_TREE=1 (6=in-bucket b=6 3+2/1+2+2 tree; 8=opt-in b=8 4+3 tree)",
    },
    "BANZ_DSV41_MME_ATTN_DEEP_KS": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable 3-KS + 2-P + 1-O (43.1 MiB <= 44 MiB SRAM) QK-ahead pipelined MME FlashAttention on bq=128 prefill chunks",
    },
    "BANZ_DSV41_VMOE_INLINE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Opt-in inline-expand VMOE into StepExecutor PreparedChain (default 0 to preserve O(1) skip_spans)",
    },
    "BANZ_DSV41_VMOE_FP8_MAC": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "256-wide native FP8_143 MAC Vector-MoE kernel with 16-row packed scales & dot2x2 reuse (verified faster & coherent on b=8)",
    },
    "BANZ_DSV41_VMOE_HOT_FP8_MIB": {
        "default": "auto", "opt_in_only": True, "opt_in_value": "auto",
        "description": "Shared pre-unpacked native linear FP8_143 hot-expert HBM cache budget for VMOE + CompactMoE (default auto with 4 GiB HBM reserve, 0=disabled)",
    },
    "BANZ_DSV41_VMOE_SHARED_OVERLAP": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Overlap Shared Expert MME concurrently with TPC VMOE (1=shared_up behind VMOE + shared_down behind RoCE, 2=both behind VMOE)",
    },
    "BANZ_DSV41_FAST_LOGITS_PIPE": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Double-buffered chunked async PDMA + runtime AVX-512F 2-pass top-K logits readback (-6 ms on B=24)",
    },
    "BANZ_DSV41_FAST_LOGITS_CHUNK_ROWS": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Chunk row count for double-buffered async PDMA logits readback (0=auto >=1.5 MiB / 13 rows)",
    },
    "BANZ_DSV41_EPLB_REBALANCE_INTERVAL": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Steps between EPLB expert rebalances (0=one-shot after warmup for zero periodic 460 ms stalls)",
    },
    "BANZ_DSV41_EPLB_WARMUP_STEPS": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Minimum completed steps before initial one-shot EPLB replica install",
    },
    "BANZ_DSV41_COMPACT_MOE_KICKOFF_E": {
        "default": "auto", "opt_in_only": True, "opt_in_value": "auto",
        "description": "2-stage kickoff async pipelining in CompactMoE (auto=16-expert kickoff + overlapped tail compile, 0=monolithic)",
    },
    "BANZ_DSV41_MHC_PRE_FUSED": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Opt-in fused 3-in-1 mHC pre-layer kernel (keep 0: non-coherent TPC L1D partial stores on dim0=T)",
    },
    "BANZ_DSV41_MHC_PRE_FUSED_MIN_ROWS": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Minimum row bucket for fused 3-in-1 mhc_pre TPC kernel",
    },
    "BANZ_DSV41_MHC_PRE_FUSED_MAX_ROWS": {
        "default": "128", "opt_in_only": True, "opt_in_value": "128",
        "description": "Maximum row bucket for fused 3-in-1 mhc_pre TPC kernel (larger buckets use MME hc_mixes)",
    },
    "BANZ_DSV41_MME_ATTN_DEEP_BQ": {
        "default": "auto", "opt_in_only": True, "opt_in_value": "auto",
        "description": "Dynamic query chunk size (auto=64 KS4 when base_bq>64, 0=disabled, 16/32/64/128) for deep-context MME FlashAttention prefill chunks",
    },
    "BANZ_DSV41_MME_ATTN_DEEP_BQ128": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Retain bq=128 on deep KV chunks under 2-bank 38.1 MiB SRAM to halve MME FlashAttention tiles and launch overhead",
    },
    "BANZ_DSV41_MME_ATTN_REUSE_DONOR_ECB": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Reuse donor layer MME FlashAttention op templates and slot plans with in-place VA patching across 32 reader layers",
    },
    "BANZ_DSV41_MME_ATTN_ASYNC_LAUNCH": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Background async reader pre-patching and lowered 1 MiB / 4-qc sharded pipe_d2h overlap for MME FlashAttention",
    },
    "BANZ_DSV41_SWARM_PREFIX_SHARE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable zero-copy reference-counted shared physical KV prefix blocks with Copy-on-Write partial tail across concurrent slots",
    },
    "BANZ_DSV41_CASCADE_PREFIX_ATTN": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable Cascade Shared-Prefix MME Attention (1x shared prefix KV HBM read + suffix pass + exact LSE merge)",
    },
    "BANZ_DSV41_CASCADE_MIN_SLOTS": {
        "default": "4", "opt_in_only": True, "opt_in_value": "4",
        "description": "Minimum concurrent slots sharing a prefix block run to trigger Cascade Shared-Prefix Attention (range 2..256)",
    },
    "BANZ_DSV41_CASCADE_MIN_TOKENS": {
        "default": "128", "opt_in_only": True, "opt_in_value": "128",
        "description": "Minimum shared prefix tokens to trigger Cascade Shared-Prefix Attention (range 64..65536)",
    },
    "BANZ_DSV41_MME_ATTN_DEEP_KV_MIN": {
        "default": "3072", "opt_in_only": True, "opt_in_value": "3072",
        "description": "Minimum max_kv_len threshold to engage deep-context query chunk sizing in MME FlashAttention",
    },
    "BANZ_DSV41_MME_ATTN_SMALL_COARSE_BK": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Quantize small-bucket (<256 rows) MME FlashAttention tail bk tiers to {512, 1024} for cached chain hits",
    },
    "BANZ_DSV41_MME_ATTN_PROMOTE_HITS": {
        "default": "2", "opt_in_only": True, "opt_in_value": "2",
        "description": "Number of temp-fast hits before promoting a dynamic MME FlashAttention group to cached PreparedChain",
    },
    "BANZ_DSV41_MME_ATTN_DENSE_CAND": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable verified dense compressed KV fast-path broadcast on candidate-pruned attention layers",
    },
    "BANZ_DSV41_MME_ATTN_KS4": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable 4-bank KS4 paired-wave BF16 mme_attn schedule (-49.7% TPC cold I-cache flushes, 100% MME B2B)",
    },
    "BANZ_DSV41_MME_ATTN_SHARD_BUILD": {
        "default": "1", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable 4-rank cooperative sharded mask_va D2H and zero-copy tile build on sparse source layers",
    },
    "BANZ_DSV41_MME_ATTN_ICACHE_PREF": {
        "default": "0", "opt_in_only": True, "opt_in_value": "0",
        "description": "Opt-in enable_tpc_icache_prefetch on mme_attn chains",
    },
    "BANZ_ENGRAM_RESIDENCY": {
        "default": "off", "opt_in_only": True, "opt_in_value": "keeper",
        "description": "Persistent host-RAM Engram table residency policy (off, prewarm, mlock, keeper)",
    },
    "BANZ_ENGRAM_RESERVE_GIB": {
        "default": "32", "opt_in_only": True, "opt_in_value": "32",
        "description": "Minimum host MemAvailable GiB reserved before capping 2 MiB chunked Engram mlock()",
    },
    "BANZ_SHORT_TAIL_BATCH_PREFILL": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable short-tail warm-prefix batched prefill coalescing across concurrent requests",
    },
    "BANZ_SHORT_TAIL_MAX_TOKENS": {
        "default": "256", "opt_in_only": True, "opt_in_value": "256",
        "description": "Maximum uncached suffix token length eligible for short-tail warm-prefix batch prefill",
    },
    "BANZ_SHORT_TAIL_COALESCE_US": {
        "default": "500", "opt_in_only": True, "opt_in_value": "500",
        "description": "Coalescing window in microseconds for short-tail warm-prefix batch prefill",
    },
    "BANZ_DSV41_DIRECT_MTP": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable unbroken-chain 1-layer Direct-SCAL MTP drafter on TP4 (Host-ECB patching, BF16 MLA)",
    },
    "BANZ_DSV41_DIRECT_MTP_MAX_ROWS": {
        "default": "24", "opt_in_only": True, "opt_in_value": "24",
        "description": "Maximum padded row bucket eligible for BANZ_DSV41_DIRECT_MTP (clamped 1..24)",
    },
    "BANZ_DSV41_CP4_DIRECT_CHAIN": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable unbroken-chain Direct-SCAL per-layer executor inside CP4 prefill (strict BF16 MME, <=47 MiB SRAM)",
    },
    "BANZ_DSV41_TP4_MOE": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable TP4 intermediate-sharded MoE (384x576) for low-latency small-batch decode",
    },
    "BANZ_DSV41_TP4_MOE_MAX_ROWS": {
        "default": "8", "opt_in_only": True, "opt_in_value": "8",
        "description": "Maximum decode row count eligible for BANZ_DSV41_TP4_MOE before handing back to EP4 (clamped 1..16)",
    },
    "BANZ_UNIFIED_KV_POOL": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "DeepSeek V4.1: chat slots share one pool of 128 token KV pages instead of a full context slice each",
    },
    "BANZ_DSV41_KV_POOL_TOKENS": {
        "default": "", "opt_in_only": True, "opt_in_value": "1310720",
        "description": "Tokens in the BANZ_UNIFIED_KV_POOL page pool (unset: max_seqs x kv_tokens); at least one full context",
    },
    "BANZ_DSV41_KV_QUANT": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "DeepSeek V4.1: store compressed KV as the model's own FP4 codes, 890 bytes a token instead of 3,200",
    },
    "BANZ_DSV41_HOST_KV_GIB": {
        "default": "0", "opt_in_only": True, "opt_in_value": "64",
        "description": "DeepSeek V4.1: GiB of pinned host RAM that keep evicted chats' KV pages (0 off, at most 64)",
    },
    "BANZ_UNIFIED_KV_TAIL_BORROW": {
        "default": "0", "opt_in_only": True, "opt_in_value": "1",
        "description": "Enable dynamic contiguous high-frame tail-borrowing from BANZ_UNIFIED_KV_POOL for transient prefill/CP4 workspaces",
    },
}

# Day-1 serving environment defaults for NVMe L2 zero-conversion prefix cache and suffix lookup drafting.
DAY1_SERVING_ENV_DEFAULTS: Dict[str, str] = {
    "BANZ_PREFIX_L2_NVME_DIR": "",
    "BANZ_PREFIX_L2_NVME_GIB": "0",
    "BANZ_SUFFIX_LOOKUP_SPEC": "1",
}

# Verified live Q4.45 (04f9231) Qwen4 serving environment defaults.
# Keep BANZ_QWEN4_PREFILL_SLICE=4096 (512 regressed Qwen4 pf_ttft 2.86s -> 5.83s)
# and BANZ_BATCHED_DFLASH2_MAX_B=2 (MAX_B=8 gated until mid-decode verify churn is fixed).
DAY1_QWEN4_ENV_DEFAULTS: Dict[str, str] = {
    "BANZ_QWEN4_PREFILL_SLICE": "4096",
    "BANZ_SUFFIX_DRAFT": "1",
    "BANZ_BDF2_ADAPT_ENABLE": "1",
    "BANZ_BDF2_MAX_KV": "4096",
    "BANZ_BATCHED_DFLASH2_MAX_B": "2",
}

RUNNER_BIN_DIR = "/mnt/fastmodels/banz-f1/build/bin"
UNIFIED_RUNNER_NAME = "banz_unified_runner"
# Dedicated runners compile their model's dims in, so each one routes only the model it was built for:
# (binary, reference spec in models/, needs the MLA or KDA family, lowest TP, highest TP).
DEDICATED_RUNNERS: Tuple[Tuple[str, str, bool, int, int], ...] = (
    ("banz_glm53_runner", "glm53_flash.json", True, 1, 8),
    ("banz_qwen4_runner", "qwen4_35b_a3b.json", False, 1, 1),
    ("banz_qwen4_tp_runner", "qwen4_35b_a3b.json", False, 2, 8),
)

# Silicon-measured NO-GO / keep-OFF levers locked OFF across every forged profile and wrapper.
PROVEN_NOGO_LEVERS: Dict[str, Dict[str, Any]] = {
    "dynamic_edma_wd_ctxt": {
        "value": False, "scope": "canonical", "tier": "hw_fault_gated",
        "receipt": "SILICON_GATES_PASS3_RECEIPT.md (Gate C-WD)",
        "reason": "Triggers EDMA0..2_CORE HBW Read RRESP / Write BRESP hardware faults on Gaudi 2; no bypass.",
    },
    "qwen4_swz_f8": {
        "value": False, "scope": "canonical", "tier": "hw_fault_gated",
        "receipt": "W9_COMPILER_DESIGN_PACK.md (W9-09)",
        "reason": "Legacy Qwen4 SWZ256 MoE layout is NO-GO and permanently locked off; use prmoe_f8mac=on.",
    },
    "static_qman_5edma": {
        "value": False, "scope": "canonical", "tier": "nogo",
        "receipt": "Pass-3/4/6 live",
        "reason": "-22% live throughput regression; explicitly disabled in production specs.",
    },
    "df2_draft_fused_norm": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "W5_QWEN4_CARD4_SILICON_RECEIPT.md (Cut #3)",
        "reason": "-10.53% e2e (361.97 -> 323.86 t/s), draft 2.02x slower (2.204 -> 4.445 ms); use df2_draft_fused_kernel=on.",
    },
    "prmoe_f8mac_grp": {
        "value": False, "scope": "runner_shared", "tier": "nogo",
        "receipt": "W5_QWEN4_CARD4_SILICON_RECEIPT.md & internal Audit #2A P1-1",
        "reason": "+0.05..+0.09 ms slower + failed self-consistency (fd=186) on Qwen4; unattached/slower on GLM.",
    },
    "prmoe_grp8_decode": {
        "value": False, "scope": "canonical", "tier": "nogo",
        "receipt": "W5_QWEN4_CARD4_SILICON_RECEIPT.md & internal Audit #2A P1-1",
        "reason": "Canonical mirror of prmoe_f8mac_grp; keep OFF until grouped flags=0x20 kernel passes gate.",
    },
    "prmoe_f8mac_reg2_t8": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "W4_QWEN4_CARD4_SILICON_RECEIPT.md",
        "reason": "Slower at every batch: -8.13% sb1_16, -10.1% B=8, -3.59% B=16 vs banz_prmoe_f8mac_fast.o.",
    },
    "prmoe_f8mac_dedup_t8": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "P23_R4_QWEN4_CARD4_FINALE_RECEIPT.md",
        "reason": "-5.16%..-10.35% (+1.49..+2.08 ms) slower at T=8/16 due to VLM weight-cache traffic.",
    },
    "prmoe_reg2_t8": {
        "value": False, "scope": "runner_glm", "tier": "nogo",
        "receipt": "W4_GLM53_NODEB_SILICON_RECEIPT.md",
        "reason": "Slower everywhere: -4.9% B=8 (+1.80 ms), -4.6% B=16 (+2.61 ms), -1.4% C=16 spec.",
    },
    "kda_slim_split_v2": {
        "value": False, "scope": "runner_glm", "tier": "nogo",
        "receipt": "W4_GLM53_NODEB_SILICON_RECEIPT.md",
        "reason": "Slower everywhere on KDA: B=1 -1.2%, q=1 +3.0%, q=8 +4.9%, C=1 spec -1.4%.",
    },
    "c5_fast_f8_interior": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "P23_R4_QWEN4_CARD4_FINALE_RECEIPT.md",
        "reason": "Experimental fast-FP8 interior tile (banz_mme_attn_tile_fast_f8.o); no gain over exact tile.",
    },
    "mme_attn_fast_f8": {
        "value": False, "scope": "runner_q_shared", "tier": "nogo",
        "receipt": "OPUS_VET_P7_QWEN4.md",
        "reason": "Rejected fail-closed in runner set_kv.",
    },
    "mme_prefill_flash_sm1p": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "deploy/qwen4_nodea_runner_wrap.sh",
        "reason": "Single-pass Mode-2 softmax companion; exact 2-pass BF16 FlashAttn + shadow is prod default.",
    },
    "fused_hc_pre_mix": {
        "value": False, "scope": "canonical", "tier": "nogo",
        "receipt": "P23_R4_QWEN4_CARD4_FINALE_RECEIPT.md",
        "reason": "Causes T==1 TPC vs T>=2 MME 1-ULP tie flips breaking 0-diff B=1 <-> T=8 <-> B=16 parity.",
    },
    "qwen4_gdn_mega_v8": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "W4_QWEN4_CARD4_SILICON_RECEIPT.md",
        "reason": "-1.92% (+0.372 ms) slower on DF2 T=8 verify; keep qwen4_gdn_mega gated to B==1 || B>=16.",
    },
    "qwen4_gdn_mega_v8_v2": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "W4_QWEN4_CARD4_SILICON_RECEIPT.md",
        "reason": "-2.94% (+0.580 ms) slower on DF2 T=8 verify.",
    },
    "BANZ_GLM53_DEVICE_SAMPLER": {
        "value": "0", "scope": "env_only", "tier": "nogo",
        "receipt": "W5/W6_GLM53_NODEB_SILICON_RECEIPT.md",
        "reason": "-4.0% steady C=16 T=1.0 (301.7 -> 289.7 t/s) and +12.0 ms/verify step vs host 4-way sampler.",
    },
    "dsa_mme_skip_empty": {
        "value": False, "scope": "runner_glm", "tier": "nogo",
        "receipt": "W6_GLM53_NODEB_SILICON_RECEIPT.md",
        "reason": "0.0% empty tiles across 4K..35.9K real prompts; +4.1% (+1,914 ms) host scan overhead at 35.9K.",
    },
    "kda_wy_shared_tmpl": {
        "value": False, "scope": "runner_glm", "tier": "locked",
        "receipt": "W4/W6_GLM53_NODEB_SILICON_RECEIPT.md",
        "reason": "Unguarded single-BF16 WY drops needle digits (FABLE-74821 vs 749281); refused without kda_wy_hilo_fp32=on.",
    },
    "kda_wy_hilo_fp32": {
        "value": False, "scope": "runner_glm", "tier": "hold",
        "receipt": "W6_GLM53_NODEB_SILICON_RECEIPT.md",
        "reason": "Fixes digit drop (5/5 exact, -31.4% compute_ms) but 1.76-1.88x slower wall while shared_tmpl=off.",
    },
    "swz_f8": {
        "value": False, "scope": "runner_q_shared", "tier": "nogo",
        "receipt": "OPUS_VET_P7_PERF_INQUISITOR.md (P0-2)",
        "reason": "Corrupts decode when prepared_chain=off (cos=0.721); loses 98.0 vs 109.1 t/s even when on.",
    },
    "mme_prefill_flash_fp8": {
        "value": False, "scope": "canonical", "tier": "nogo",
        "receipt": "P5_LIVE_GLM53_TP4_RECEIPT.md",
        "reason": "1.83x slower on GLM and 2.4x slower on Qwen4 vs exact BF16 MME FlashAttention.",
    },
    "sub4_weight_unpack": {
        "value": "off", "scope": "canonical", "tier": "policy_lock",
        "receipt": "OPUS_VET_P5_HUB_AND_REG.md (P1-1)",
        "reason": "Permanent full-FP8 weight policy lock (experimental; requires explicit opt-in).",
    },
    "fp6_weight_unpack": {
        "value": "off", "scope": "canonical", "tier": "policy_lock",
        "receipt": "OPUS_VET_P5_HUB_AND_REG.md (P1-1)",
        "reason": "Permanent full-FP8 weight policy lock (experimental; requires explicit opt-in).",
    },
    "mhc_sink_norm_f8": {
        "value": False, "scope": "runner_glm", "tier": "nogo",
        "receipt": "W8_GLM53_NODEB_SILICON_RECEIPT.md (Part A)",
        "reason": "0 diffs, but -3.1%..-6.7% slower across every deterministic test (TPC compute outweighs 90 barriers).",
    },
    "kda_wy_f32_io": {
        "value": False, "scope": "runner_glm", "tier": "hold",
        "receipt": "W8_GLM53_NODEB_SILICON_RECEIPT.md (Part C)",
        "reason": "4/4 HTTP needles exact (+16.4% 11.9K), but CLI 23.1K unsplit tail missed <|user|> question; HOLD.",
    },
    "hc_pre_mix_t8": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "W8_QWEN4_CARD4_SILICON_RECEIPT.md (Part A)",
        "reason": "+2.67% at T==1, but -15%..-24% slower at T>=8 (+3.67 ms T=8, +8.01 ms T=16) and shifts fnv64 vs MME.",
    },
    "df2_topk_merge_oncard": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "W8_QWEN4_CARD4_SILICON_RECEIPT.md (Part B)",
        "reason": "0-ULP exact (1,536/1,536), but +0.123..+0.131 ms/draft slower (+4.9%..+6.0%) on single-TPC serial scan.",
    },
    "prefill_fused_ops": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "W7_QWEN4_CARD4_SILICON_RECEIPT.md (Part A)",
        "reason": "0 diffs (31/31 @ 64K, 29/29 @ 128K), but -0.74%..-3.00% slower across cold and warm 64K & 128K.",
    },
    "prefill_pool_trim": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "W9_QWEN4_CARD4_SILICON_RECEIPT.md (Part 2A, W9-05)",
        "reason": "8/8 exact passkey 472916, but did not shrink repeat-prefill gap (64K +2.675->+2.865s, 128K +8.995->+9.090s) and regressed long-ctx decode -8.55%..-24.19%.",
    },
    "ar_deq_overlap": {
        "value": False, "scope": "runner_glm", "tier": "nogo",
        "receipt": "W9_GLM53_NODEB_SILICON_RECEIPT.md (W9-07)",
        "reason": "Exact & 1,000-step soak clean, but added +42 outer bars at C=16 q=8 (5,788->5,830) and stacked HTTP W78 regressed -3.1%..-7.8%.",
    },
    "roce_skip_redundant_votes": {
        "value": False, "scope": "runner_glm", "tier": "hold",
        "receipt": "W9_GLM53_NODEB_SILICON_RECEIPT.md (W9-08)",
        "reason": "Clean isolated CLI win (ar_90 -3.7%, 11.9K -140ms, spb16 +1.0%, 0 ROCE warns), kept OFF in Wave-9 rollout pending isolated 1-arm HTTP proof (only tested stacked with W9-07).",
    },
    "moe_verify_pin_tpc": {
        "value": False, "scope": "runner_glm", "tier": "nogo",
        "receipt": "W9_GLM53_NODEB_SILICON_RECEIPT.md (W9-09)",
        "reason": "Hard KEEP OFF: catastrophic C=16 T=128 cliff (step 174.73->272.90ms, moe_42l 125.13->199.75ms, ar_90 6.24->29.77ms, spb16 390.11->213.44 agg t/s = -45.3%).",
    },
    "topk64_fast": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "E2E_LEVER_LEDGER.md (R179) / GW_MYTH_QWEN4_FAST_TOPK",
        "reason": "Breaks B=32 bit-exact parity (last0=8 vs 4205) with 0.00 ms speedup (32.70 ms); keep OFF.",
    },
    "sram_resident_gdn_state": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "E2E_LEVER_LEDGER.md (R182) / Card-5 live silicon 2026-12-13",
        "reason": "30L FP32 GDN state (60 MiB) exceeds 48 MiB SRAM; fits only 4/30 layers (8 MiB), evicting hot weights/activations and slowing B=1 (6.986 -> 6.993 ms hot, 7.039 -> 7.102 ms wall) and B=16 (19.805 -> 19.826 ms).",
    },
    "horiz_gemm_fusion": {
        "value": False, "scope": "runner_q1", "tier": "nogo",
        "receipt": "E2E_LEVER_LEDGER.md (R182) / Card-5 live silicon 2026-12-13",
        "reason": "Saves 50 B=1 MME ops (15345 -> 13795) but breaks MME_B2B_NO_EB + Wide4x1 overlap, regressing B=1 by +0.215 ms (6.986 -> 7.202 ms, 142.08 -> 137.91 tok/s).",
    },
}

# Runner-scoped NO-GO locks: levers promoted ON for one runner architecture and hard-locked OFF on another.
# Note: system_prefix_checkpoint was promoted ON for banz_qwen4_runner in Wave 9 after closing the fast_mme UAF
# (W9_QWEN4_CARD4_SILICON_RECEIPT.md: 51.76x faster brand-new 22K session 6.30s -> 121.8ms, 16/16 stress, 5/5 HTTP).
RUNNER_SCOPED_NOGO_LEVERS: Dict[str, Dict[str, Any]] = {
    "pchain_dep_waits": {
        "promoted_on_runners": ["banz_qwen4_runner"],
        "locked_off_runners": ["banz_glm53_runner"],
        "value_when_locked": False,
        "tier": "perf_scoped",
        "receipt": "P23_R4_QWEN4_CARD4_FINALE_RECEIPT.md & W9_GLM53_NODEB_SILICON_RECEIPT.md (W9-06)",
        "reason": (
            "PROMOTED ON for GQA/GDN (banz_qwen4_runner: -25.2% MON_ARM packets); KEEP OFF on MLA/KDA "
            "(banz_glm53_runner W9-06: elided 0 op_waits and only 1-2 mon_arms while adding +42 ibars, "
            "slowing CLI code -4.8%, spb16 -3.9%, and HTTP fib/post-11K)."
        ),
    },
}


# ---------------------------------------------------------------------------
# Local + Remote SSH File I/O Helpers
# ---------------------------------------------------------------------------

def parse_remote_spec(path_str: str, ssh_host: Optional[str] = None) -> Tuple[Optional[str], str]:
    """Parse `ssh://user@host/path`, `user@host:/path`, or `--ssh user@host` + `/path`."""
    if ssh_host:
        return ssh_host, path_str
    if path_str.startswith("ssh://"):
        rest = path_str[len("ssh://"):]
        slash = rest.find("/")
        if slash <= 0:
            raise ValueError(f"Invalid ssh:// URI: {path_str}")
        return rest[:slash], rest[slash:]
    # Detect `user@host:/abs/path` (avoid Windows drive letters like C:\...)
    m = _SSH_REMOTE_RE.match(path_str)
    if m:
        return m.group(1), m.group(2)
    return None, path_str


def read_text_file(base_dir: str, rel_name: str, ssh_host: Optional[str] = None) -> Optional[str]:
    """Read a UTF-8 text file locally or over SSH (read-only). Returns None if missing."""
    if ssh_host:
        if not re.fullmatch(r"[A-Za-z0-9._@:-]+", ssh_host):
            raise ValueError(f"Invalid ssh_host token: {ssh_host!r}")
        remote_path = base_dir.rstrip("/") + "/" + rel_name
        quoted = "'" + remote_path.replace("'", "'\\''") + "'"
        cmd = ["ssh", "-o", "BatchMode=yes", "--", ssh_host, f"test -f {quoted} && cat {quoted}"]
        proc = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not proc.stdout:
            return None
        return proc.stdout
    local_path = Path(base_dir) / rel_name
    if not local_path.is_file():
        return None
    return local_path.read_text(encoding="utf-8")


def read_json_file(base_dir: str, rel_name: str, ssh_host: Optional[str] = None) -> Optional[Dict[str, Any]]:
    raw = read_text_file(base_dir, rel_name, ssh_host=ssh_host)
    if raw is None:
        return None
    return json.loads(raw)


def list_dir_entries(base_dir: str, ssh_host: Optional[str] = None) -> List[str]:
    if ssh_host:
        quoted = "'" + base_dir.replace("'", "'\\''") + "'"
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", ssh_host, f"ls -1 {quoted} 2>/dev/null || true"],
            capture_output=True, text=True, timeout=30,
        )
        return [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    p = Path(base_dir)
    if not p.is_dir():
        return []
    return sorted(x.name for x in p.iterdir())


# ---------------------------------------------------------------------------
# HuggingFace Architecture Auto-Detection & Spec Generation
# ---------------------------------------------------------------------------

def _normalize_eos(val: Any) -> Optional[List[int]]:
    if val is None:
        return None
    if isinstance(val, int):
        return [val]
    if isinstance(val, list):
        return [int(x) for x in val if isinstance(x, int)]
    return None


def _detect_quantization(root_cfg: Dict[str, Any], text_cfg: Dict[str, Any], weight_keys: Sequence[str]) -> Tuple[str, str]:
    """Return (hf_quantization_summary, expert_weight_dtype)."""
    qcfg = root_cfg.get("quantization_config") or text_cfg.get("quantization_config") or {}
    qmethod = str(qcfg.get("quant_method", "")).lower()
    fmt = str(qcfg.get("fmt", "")).lower()
    fp8_flavor = str(qcfg.get("fp8_dtype_flavor", "")).lower()
    provider = str(qcfg.get("provider", "")).lower()
    blk = qcfg.get("weight_block_size")

    if "fp4" in qmethod or "mxfp4" in qmethod or "nvfp4" in qmethod or "e2m1" in fmt:
        return ("fp4_e2m1_experts_fp8_dense", "FP4_E2M1")
    if qmethod == "compressed-tensors":
        if "e4m3fnuz" in fp8_flavor:
            tag = "compressed_tensors_fp8_e4m3fnuz_experts"
            if provider:
                tag += f"_{provider.replace('-', '')}"
            return (tag, "F8_E4M3FNUZ")
        return ("compressed_tensors_fp8_e4m3", "F8_E4M3")
    if qmethod == "fp8" or "e4m3" in fmt:
        blk_tag = f"_block{blk[0]}" if isinstance(blk, list) and len(blk) >= 1 else ""
        not_conv = qcfg.get("modules_to_not_convert") or []
        to_conv = qcfg.get("modules_to_convert") or []
        dense_excluded = False
        if isinstance(not_conv, list) and not_conv:
            dense_tokens = (
                "self_attn", "linear_attn", "q_proj", "k_proj", "v_proj", "o_proj",
                "in_proj_qkv", "out_proj", "shared_expert",
            )
            dense_excluded = any(
                any(tok in str(m).lower() for tok in dense_tokens)
                for m in not_conv[:200]
            )
        if dense_excluded:
            ple_fp8 = isinstance(to_conv, list) and any(
                "ple_embedding" in str(m).lower() or "ngram_embedding" in str(m).lower()
                for m in to_conv
            )
            suffix = "_fp8_host_ddr_ple" if ple_fp8 else ""
            return (f"fp8_e4m3_experts{blk_tag}_bf16_dense{suffix}", "F8_E4M3")
        act_tag = "_dynamic_act" if str(qcfg.get("activation_scheme", "")).lower() == "dynamic" else ""
        return (f"fp8_e4m3{blk_tag}{act_tag}", "F8_E4M3")
    # Fallback heuristic from weight map keys
    has_scale_inv = any("scale_inv" in k or "weight_scale" in k for k in weight_keys[:5000])
    if has_scale_inv:
        return ("fp8_e4m3_inferred", "F8_E4M3")
    return ("bf16", "BF16")


def _extract_model_identity_strings(root_cfg: Dict[str, Any], text_cfg: Dict[str, Any]) -> Tuple[str, str]:
    """Return lowercased `(model_type, architectures_joined)` from root/text HF configs."""
    model_type = str(text_cfg.get("model_type") or root_cfg.get("model_type") or "").lower()
    archs = " ".join(str(a).lower() for a in (root_cfg.get("architectures") or text_cfg.get("architectures") or []))
    return (model_type, archs)


def _resolve_engram_layers(
    ecfg: Dict[str, Any],
    root_cfg: Dict[str, Any],
    text_cfg: Dict[str, Any],
    all_host_keys: Sequence[str],
    *,
    ple_layer_ids_1idx: Sequence[Any],
) -> List[int]:
    """Resolve 0-indexed Engram/PLE layers from config, weight keys, or 1-indexed PLE IDs."""
    layers = ecfg.get("layers") or text_cfg.get("engram_layers") or root_cfg.get("engram_layers") or []
    if not layers and all_host_keys:
        found_layers: Set[int] = set()
        for k in all_host_keys:
            m = _LAYER_IDX_RE.search(k)
            if m:
                found_layers.add(int(m.group(1)))
        layers = sorted(found_layers)
    if not layers and isinstance(ple_layer_ids_1idx, list) and ple_layer_ids_1idx:
        # HF Qwen4 `ple_layer_ids` is 1-indexed (e.g. `[2]` -> 0-indexed layer `[1]`).
        layers = sorted(max(0, int(x) - 1) for x in ple_layer_ids_1idx)
    if not layers:
        n_layers = int(text_cfg.get("num_hidden_layers", 32))
        layers = [1, max(2, n_layers // 3)] if n_layers >= 4 else [0]
    return [int(x) for x in layers]


def _build_ple_engram_entry(
    ecfg: Dict[str, Any],
    qcfg: Dict[str, Any],
    text_cfg: Dict[str, Any],
    layers: List[int],
    *,
    ple_keys: Sequence[str],
    ple_layer_ids_1idx: Sequence[Any],
) -> Dict[str, Any]:
    """Construct host-RAM conditional memory descriptor for Qwen4-style PLE tables."""
    to_conv = qcfg.get("modules_to_convert") or []
    ple_is_fp8 = (
        str(ecfg.get("storage_dtype", "")).upper() == "F8_E4M3"
        or (isinstance(to_conv, list) and any("ngram_embedding" in str(x).lower() for x in to_conv))
    )
    head_dim = int(ecfg.get("head_dim", text_cfg.get("ple_head_dim", 128)))
    storage_dtype = str(ecfg.get("storage_dtype", "F8_E4M3" if ple_is_fp8 else "BF16"))
    packed_row_bytes = int(ecfg.get("packed_row_bytes", head_dim if storage_dtype == "F8_E4M3" else head_dim * 2))
    shard_cnt = sum(1 for k in ple_keys if ".shard_" in k)
    out_ple: Dict[str, Any] = {
        "enabled": True,
        "layers": layers,
        "max_ngram": int(ecfg.get("max_ngram", text_cfg.get("ple_max_ngram", 3))),
        "num_heads": int(ecfg.get("num_heads", text_cfg.get("ple_num_heads", 8))),
        "head_dim": head_dim,
        "hash_cols": int(ecfg.get("hash_cols", text_cfg.get("ple_hash_cols", 16))),
        "ple_embed_dim": int(ecfg.get("ple_embed_dim", text_cfg.get("hidden_size", 2048))),
        "storage_dtype": storage_dtype,
        "packed_row_bytes": packed_row_bytes,
        "host_table_file": str(ecfg.get("host_table_file", "engram_host_table.bin")),
        "host_tensor_patterns": list(ecfg.get("host_tensor_patterns", ["ple.ple_embedding.", "ngram_embedding."])),
        "prefetch_overlap_layers": int(ecfg.get("prefetch_overlap_layers", 1)),
        "pdma_stream": "direct_scal_pdma_h2d",
        "fuse_kernel": "engram_gate_fuse_bf16",
    }
    if ple_layer_ids_1idx:
        out_ple["hf_ple_layer_ids_1indexed"] = [int(x) for x in ple_layer_ids_1idx]
    if shard_cnt > 0:
        out_ple["split_ngram_parts"] = shard_cnt
    return out_ple


def _detect_engram(root_cfg: Dict[str, Any], text_cfg: Dict[str, Any], weight_keys: Sequence[str]) -> Dict[str, Any]:
    """Detect Engram / Qwen4 PLE host-RAM conditional memory tables from config or safetensors index."""
    ecfg = text_cfg.get("engram_config") or root_cfg.get("engram_config") or text_cfg.get("ple_config") or {}
    qcfg = root_cfg.get("quantization_config") or text_cfg.get("quantization_config") or {}
    model_type, archs = _extract_model_identity_strings(root_cfg, text_cfg)

    ple_layer_ids_1idx = text_cfg.get("ple_layer_ids") or root_cfg.get("ple_layer_ids") or []
    ple_keys = [
        k for k in weight_keys
        if any(pat in k.lower() for pat in ("ple.ple_embedding", "ngram_embedding"))
    ]
    engram_keys = [
        k for k in weight_keys
        if any(pat in k.lower() for pat in ("engram.tables", "engram_table", "engram.embed", "engram_memory"))
    ]
    all_host_keys = ple_keys + engram_keys
    is_ple = bool(ple_keys) or bool(ple_layer_ids_1idx) or bool(text_cfg.get("ple_config"))
    enabled = (
        bool(ecfg.get("enabled", False))
        or bool(ecfg)
        or is_ple
        or ("engram" in model_type)
        or ("engram" in archs)
        or bool(all_host_keys)
    )
    if not enabled:
        return {"enabled": False}

    layers = _resolve_engram_layers(
        ecfg, root_cfg, text_cfg, all_host_keys, ple_layer_ids_1idx=ple_layer_ids_1idx
    )
    if is_ple:
        return _build_ple_engram_entry(
            ecfg, qcfg, text_cfg, layers, ple_keys=ple_keys, ple_layer_ids_1idx=ple_layer_ids_1idx
        )

    head_dim = int(ecfg.get("head_dim", 256))
    storage_dtype = str(ecfg.get("storage_dtype", "F8_E4M3_E8M0" if "deepseek" in model_type else "BF16"))
    packed_row_bytes = int(ecfg.get("packed_row_bytes", 264 if storage_dtype == "F8_E4M3_E8M0" else head_dim * 2))
    return {
        "enabled": True,
        "layers": layers,
        "max_ngram": int(ecfg.get("max_ngram", 4)),
        "num_heads": int(ecfg.get("num_heads", 8)),
        "head_dim": head_dim,
        "hash_cols": int(ecfg.get("hash_cols", 24)),
        "storage_dtype": storage_dtype,
        "packed_row_bytes": packed_row_bytes,
        "host_table_file": str(ecfg.get("host_table_file", "engram_host_table.bin")),
        "host_tensor_patterns": list(ecfg.get("host_tensor_patterns", ["engram.tables.", "engram_table", "engram.embed"])),
        "prefetch_overlap_layers": int(ecfg.get("prefetch_overlap_layers", 1)),
        "pdma_stream": "direct_scal_pdma_h2d",
        "fuse_kernel": "engram_gate_fuse_bf16",
    }


def _detect_block_diffusion(root_cfg: Dict[str, Any], text_cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Detect Block-Diffusion masked language model configuration."""
    bcfg = text_cfg.get("block_diffusion_config") or root_cfg.get("block_diffusion_config") or {}
    model_type, archs = _extract_model_identity_strings(root_cfg, text_cfg)
    has_diff_tag = "diffusion" in model_type or "diffusion" in archs or "maskedlm" in archs
    if not (bcfg or has_diff_tag or text_cfg.get("diffusion_block_size") is not None):
        return None

    vocab_size = int(text_cfg.get("vocab_size", 32000))
    block_size = int(bcfg.get("block_size") or text_cfg.get("diffusion_block_size") or 32)
    mask_token_id = int(bcfg.get("mask_token_id") or text_cfg.get("mask_token_id") or (vocab_size - 1))
    return {
        "block_size": block_size,
        "mask_token_id": mask_token_id,
        "max_denoise_steps_per_block": int(bcfg.get("max_denoise_steps_per_block", max(8, block_size // 2))),
        "confidence_threshold": float(bcfg.get("confidence_threshold", 0.90)),
        "remask_threshold": float(bcfg.get("remask_threshold", 0.35)),
        "min_unmask_per_step": int(bcfg.get("min_unmask_per_step", 1)),
        "schedule": str(bcfg.get("schedule", "cosine_confidence")),
        "unmask_kernel": "diffusion_unmask_step",
        "commit_kv_on_block_converge": bool(bcfg.get("commit_kv_on_block_converge", True)),
    }


def build_tp_topology(tp: int) -> Dict[str, Any]:
    """Build deterministic Gaudi 2 HLS-2 ring, EP all-to-all, and RoCE v2 topology descriptor."""
    if tp not in (1, 2, 4, 8):
        raise ValueError(f"Unsupported TP degree {tp}; expected one of 1, 2, 4, 8")
    ranks = list(range(tp))
    ep_groups: Dict[str, Any] = {"world": list(ranks)}
    for g in (2, 4, 8):
        if g <= tp:
            ep_groups[f"ep{g}"] = [ranks[i:i + g] for i in range(0, tp, g)]
    roce_pairs = [[i, j] for i in range(tp) for j in range(i + 1, tp)]
    topo: Dict[str, Any] = {
        "ranks": tp,
        "hbm_total_gib": tp * 96,
        "ring_order": [0, 1, 2, 3, 7, 6, 5, 4] if tp == 8 else list(ranks),
        "ep_a2a_groups": ep_groups,
        "roce_pairs": roce_pairs,
    }
    if tp == 8:
        topo["intra_socket_groups"] = [[0, 1, 2, 3], [4, 5, 6, 7]]
        topo["inter_socket_bridges"] = [[0, 4], [1, 5], [2, 6], [3, 7]]
    elif tp == 4:
        topo["intra_socket_groups"] = [[0, 1, 2, 3]]
    return topo


_ARCH_PRE_LING_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("ernie",), "ernie5_5_flash"),
    (("mimo",), "mimo_v2_flash"),
)
_ARCH_PRE_DEEPSEEK_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("step3", "step_3", "step-3"), "step3"),
    (("kimi_linear", "kimi-linear", "kimilinear"), "kimi_linear"),
)
_ARCH_POST_DEEPSEEK_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("minimax",), "minimax"),
    (("gemma4", "gemma_4", "gemma-4"), "gemma4"),
    (("gemma",), "gemma"),
    (("qwen",), "qwen"),
    (("mistral_large", "mistral-large", "mistrallarge"), "mistral_large"),
    (("ministral",), "ministral"),
    (("llama4", "llama_4", "llama-4"), "llama4"),
)


def _match_arch_token_rules(hay: str, rules: Sequence[Tuple[Tuple[str, ...], str]]) -> Optional[str]:
    for tokens, family in rules:
        if any(tok in hay for tok in tokens):
            return family
    return None


def detect_arch_family(root_cfg: Dict[str, Any], text_cfg: Dict[str, Any]) -> str:
    """Classify HuggingFace checkpoint into canonical high-level family."""
    mt_root = str(root_cfg.get("model_type", "")).lower()
    mt_text = str(text_cfg.get("model_type", "")).lower()
    mt, archs = _extract_model_identity_strings(root_cfg, text_cfg)
    hay = f"{mt_root} {mt_text} {archs}"

    if "glm5" in mt or "glm5" in mt_root or "glm5next" in archs:
        return "glm5_next"
    hit = _match_arch_token_rules(hay, _ARCH_PRE_LING_RULES)
    if hit:
        return hit
    if _LING_FAMILY_RE.search(hay):
        return "ling"
    hit = _match_arch_token_rules(hay, _ARCH_PRE_DEEPSEEK_RULES)
    if hit:
        return hit
    if "deepseek" in mt or "deepseek" in archs:
        return "deepseek_v4" if ("v4" in mt or "v4" in archs) else "deepseek_v3"
    return _match_arch_token_rules(hay, _ARCH_POST_DEEPSEEK_RULES) or "llama"


def _build_norm_config(
    text_cfg: Dict[str, Any],
    arch_family: str,
    weight_keys: Sequence[str],
) -> Tuple[Dict[str, Any], bool, bool]:
    """Derive norm block, Gemma +1 flag, and QK-norm flag from HF config."""
    is_gemma_family = arch_family in ("gemma", "gemma4")
    use_gemma_norm = bool(text_cfg.get("use_gemma_norm", False)) or is_gemma_family
    norm_type = "GemmaRMSNorm" if use_gemma_norm else "RMSNorm"
    norm_eps = float(text_cfg.get("rms_norm_eps", text_cfg.get("layer_norm_eps", 1e-6)))
    norm_placement = "pre_and_post" if is_gemma_family else "pre"
    qk_norm = bool(text_cfg.get("use_qk_norm", False)) or (arch_family in ("gemma", "gemma4", "minimax")) or any(
        ".q_norm." in k or ".k_norm." in k for k in weight_keys[:3000]
    )
    qk_norm_type = str(text_cfg.get("qk_norm_type", "per_head" if qk_norm else "none"))
    if qk_norm_type not in ("none", "per_head", "per_dim"):
        qk_norm_type = "per_head" if qk_norm else "none"
    norm_dim = {
        "type": norm_type,
        "eps": norm_eps,
        "placement": norm_placement,
        "qk_norm": qk_norm,
        "qk_norm_type": qk_norm_type,
    }
    return (norm_dim, use_gemma_norm, qk_norm)


def _classify_layer_types_recurrent(
    layer_types: Sequence[Any],
    arch_family: str,
) -> Tuple[str, List[int], List[int], List[int], List[int]]:
    """Split layer_types containing recurrent layers into schedule lists and kind."""
    has_lightning_lt = any("lightning" in str(t).lower() for t in layer_types)
    if has_lightning_lt or arch_family == "minimax":
        rec_kind = "Lightning"
    elif arch_family == "glm5_next":
        rec_kind = "KDA"
    else:
        rec_kind = "GDN"
    recurrent_layers: List[int] = []
    attention_layers: List[int] = []
    sliding_layers: List[int] = []
    sparse_attn_layers: List[int] = []
    for i, lt in enumerate(layer_types):
        s = str(lt).lower()
        if any(tok in s for tok in ("lightning", "linear", "gdn", "kda", "mamba")):
            recurrent_layers.append(i)
            rec_kind = "Mamba" if "mamba" in s else ("Lightning" if "lightning" in s else ("KDA" if "kda" in s else rec_kind))
            continue
        attention_layers.append(i)
        if "sliding" in s:
            sliding_layers.append(i)
        if "sparse" in s:
            sparse_attn_layers.append(i)
    return (rec_kind, attention_layers, recurrent_layers, sliding_layers, sparse_attn_layers)


def _build_token_mixer_schedule(
    text_cfg: Dict[str, Any],
    arch_family: str,
    num_layers: int,
) -> Dict[str, Any]:
    """Detect recurrent vs attention layer schedules from HF config."""
    lin_cfg = text_cfg.get("linear_attn_config") or {}
    layer_types = text_cfg.get("layer_types") or []
    rec_tokens = ("linear_attention", "lightning", "deltanet", "gdn", "kda", "mamba")

    if isinstance(lin_cfg.get("kda_layers"), list) and lin_cfg["kda_layers"]:
        rec_layers = [int(i) for i in lin_cfg["kda_layers"]]
        full_raw = lin_cfg.get("full_attn_layers") or [i for i in range(num_layers) if i not in rec_layers]
        return {
            "rec_enabled": True,
            "rec_kind": "KDA",
            "attention_layers": [int(i) for i in full_raw],
            "recurrent_layers": rec_layers,
            "sliding_layers": [],
            "sparse_attn_layers": [],
        }

    if any(tok in str(t).lower() for t in layer_types for tok in rec_tokens):
        rk, attn_l, rec_l, slide_l, sparse_l = _classify_layer_types_recurrent(layer_types, arch_family)
        return {
            "rec_enabled": True,
            "rec_kind": rk,
            "attention_layers": attn_l,
            "recurrent_layers": rec_l,
            "sliding_layers": slide_l,
            "sparse_attn_layers": sparse_l,
        }

    sliding_layers = [i for i, lt in enumerate(layer_types) if "sliding" in str(lt).lower()]
    sparse_layers = [i for i, lt in enumerate(layer_types) if "sparse" in str(lt).lower()]
    return {
        "rec_enabled": False,
        "rec_kind": "KDA",
        "attention_layers": list(range(num_layers)),
        "recurrent_layers": [],
        "sliding_layers": sliding_layers,
        "sparse_attn_layers": sparse_layers,
    }


def _build_sparse_indexer_cfg(
    text_cfg: Dict[str, Any],
    weight_keys: Sequence[str],
    sched: Dict[str, Any],
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
) -> Tuple[Dict[str, Any], bool]:
    """Detect sparse attention / DSA indexer configuration and update sparse_attn_layers."""
    sparse_cfg = text_cfg.get("sparse_attention_config") or {}
    has_dsa_lightning = (
        text_cfg.get("index_topk") is not None
        or text_cfg.get("index_n_heads") is not None
        or text_cfg.get("indexer_budget") is not None
        or text_cfg.get("indexer_n_heads") is not None
        or any(".indexer.index_qk_proj." in k for k in weight_keys[:3000])
    )
    if has_dsa_lightning:
        if not sched["sparse_attn_layers"]:
            sched["sparse_attn_layers"] = list(sched["attention_layers"])
        sparse_indexer: Dict[str, Any] = {
            "enabled": True,
            "kind": "dsa_lightning",
            "num_heads": int(text_cfg.get("index_n_heads") or text_cfg.get("indexer_n_heads") or 32),
            "head_dim": int(text_cfg.get("index_head_dim") or text_cfg.get("indexer_head_dim") or 128),
            "topk_tokens": int(text_cfg.get("index_topk") or text_cfg.get("indexer_budget") or 2048),
            "kpool": int(text_cfg.get("index_kpool") or text_cfg.get("indexer_kpool") or 4),
            "kpool_compress": bool(text_cfg.get("index_kpool_compress", True)),
            "kpool_always_select_tail": bool(text_cfg.get("index_kpool_always_select_tail", True)),
            "score_type": "relu_dot",
        }
        idx_n_kv = text_cfg.get("index_n_kv_heads") or text_cfg.get("indexer_n_kv_heads")
        if idx_n_kv is not None:
            sparse_indexer["num_kv_heads"] = int(idx_n_kv)
        return (sparse_indexer, True)

    if bool(sparse_cfg.get("use_sparse_attention", False)):
        freq = sparse_cfg.get("sparse_attention_freq") or []
        if isinstance(freq, list) and len(freq) == num_layers:
            sched["sparse_attn_layers"] = [i for i, v in enumerate(freq) if v]
        else:
            sched["sparse_attn_layers"] = list(sched["attention_layers"])
        return (
            {
                "enabled": True,
                "kind": "block_max_pool",
                "num_heads": int(sparse_cfg.get("sparse_num_index_heads", num_kv_heads)),
                "head_dim": int(sparse_cfg.get("sparse_index_dim", head_dim or 128)),
                "topk_blocks": int(sparse_cfg.get("sparse_topk_blocks", 16)),
                "block_size": int(sparse_cfg.get("sparse_block_size", 128)),
                "local_blocks": int(sparse_cfg.get("sparse_local_block", 1)),
                "init_blocks": int(sparse_cfg.get("sparse_init_block", 0)),
                "score_type": str(sparse_cfg.get("sparse_score_type", "max")),
            },
            False,
        )
    return ({"enabled": False}, False)


def _build_rope_config(
    text_cfg: Dict[str, Any],
    is_mla: bool,
    qk_rope_hd: int,
    head_dim: int,
    *,
    mla_use_nope: bool,
) -> Dict[str, Any]:
    """Build RoPE descriptor supporting nested rope_parameters/rope_scaling."""
    rope_params = text_cfg.get("rope_parameters") if isinstance(text_cfg.get("rope_parameters"), dict) else {}
    if not rope_params and isinstance(text_cfg.get("rope_scaling"), dict):
        rope_params = text_cfg["rope_scaling"]
    rope_enabled = not mla_use_nope
    raw_theta = text_cfg.get("rope_theta")
    rope_theta = float(raw_theta if raw_theta is not None else rope_params.get("rope_theta", 10000.0))
    raw_partial_rf = text_cfg.get("partial_rotary_factor")
    if raw_partial_rf is None:
        raw_partial_rf = rope_params.get("partial_rotary_factor")
    if is_mla:
        rotary_dim = qk_rope_hd
    else:
        partial_rf = float(raw_partial_rf if raw_partial_rf is not None else 1.0)
        raw_rdim = text_cfg.get("rotary_dim") if text_cfg.get("rotary_dim") is not None else rope_params.get("rotary_dim")
        rotary_dim = int(raw_rdim) if raw_rdim is not None else int(round((head_dim or 128) * partial_rf))
    rope_interleaved = bool(
        text_cfg.get(
            "indexer_rope_interleave",
            rope_params.get("mrope_interleaved", rope_params.get("interleaved", is_mla)),
        )
    )
    rope_dict: Dict[str, Any] = {"enabled": rope_enabled, "rotary_dim": rotary_dim, "interleaved": rope_interleaved}
    if rope_enabled:
        rope_dict["theta"] = rope_theta
        if raw_partial_rf is not None:
            rope_dict["partial_rotary_factor"] = float(raw_partial_rf)
        if isinstance(rope_params.get("mrope_section"), list):
            rope_dict["mrope_section"] = [int(x) for x in rope_params["mrope_section"]]
    return rope_dict


def _select_attn_kind(
    block_diff_cfg: Optional[Dict[str, Any]],
    is_mla: bool,
    sparse_enabled: bool,
    sliding_window: int,
    *,
    all_sliding: bool,
) -> str:
    if block_diff_cfg is not None:
        return "BlockDiffusion"
    if is_mla and sparse_enabled:
        return "MLA_DSA"
    if is_mla:
        return "MLA"
    if sparse_enabled:
        return "SparseGQA"
    if sliding_window > 0 and all_sliding:
        return "Sliding"
    return "Causal"


def _build_attention_dim(
    text_cfg: Dict[str, Any],
    arch_family: str,
    sched: Dict[str, Any],
    weight_keys: Sequence[str],
    *,
    hidden_size: int,
    num_layers: int,
    block_diff_cfg: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], bool, bool, int, int]:
    """Build attention dimensions block and return `(attn_dim, is_mla, has_dsa_lightning, num_attn_heads, head_dim)`."""
    num_attn_heads = int(text_cfg.get("num_attention_heads", 32))
    num_kv_heads = int(text_cfg.get("num_key_value_heads", num_attn_heads))
    head_dim = int(text_cfg.get("head_dim", hidden_size // max(1, num_attn_heads)))
    kv_lora_rank = int(text_cfg.get("kv_lora_rank", 0) or 0)
    qk_rope_hd = int(text_cfg.get("qk_rope_head_dim", 0) or 0)
    mla_use_nope = bool(text_cfg.get("mla_use_nope", False))
    is_mla = kv_lora_rank > 0

    sparse_indexer, has_dsa_lightning = _build_sparse_indexer_cfg(
        text_cfg, weight_keys, sched, num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    sliding_window = int(text_cfg.get("sliding_window") or text_cfg.get("sliding_window_size") or 0)
    if sliding_window > 0 and not sched["sliding_layers"] and arch_family in ("gemma", "gemma4"):
        pattern = int(text_cfg.get("sliding_window_pattern", 6))
        sched["sliding_layers"] = [i for i in sched["attention_layers"] if (i + 1) % pattern != 0]

    attn_kind = _select_attn_kind(
        block_diff_cfg,
        is_mla,
        bool(sparse_indexer.get("enabled")),
        sliding_window,
        all_sliding=(len(sched["sliding_layers"]) == len(sched["attention_layers"])),
    )
    rope_dict = _build_rope_config(text_cfg, is_mla, qk_rope_hd, head_dim, mla_use_nope=mla_use_nope)
    has_attn_gate = bool(text_cfg.get("attention_output_gate", False))
    attn_dim: Dict[str, Any] = {
        "kind": attn_kind,
        "num_attention_heads": num_attn_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "attention_bias": bool(text_cfg.get("attention_bias", False)),
        "attention_output_gate": has_attn_gate,
        "rope": rope_dict,
        "sparse_indexer": sparse_indexer,
    }
    if has_attn_gate:
        attn_dim["output_gate_type"] = str(text_cfg.get("output_gate_type", "sigmoid"))
    if is_mla:
        attn_dim.update({
            "q_lora_rank": int(text_cfg.get("q_lora_rank", 0) or 0),
            "kv_lora_rank": kv_lora_rank,
            "qk_nope_head_dim": int(text_cfg.get("qk_nope_head_dim", 0) or 0),
            "qk_rope_head_dim": qk_rope_hd,
            "v_head_dim": int(text_cfg.get("v_head_dim", 0) or 0),
            "mla_use_nope": mla_use_nope,
        })
    if sliding_window > 0:
        attn_dim["sliding_window_size"] = sliding_window
    raw_attn_cap = text_cfg.get("attn_logit_softcapping")
    if raw_attn_cap is None:
        raw_attn_cap = text_cfg.get("attn_logit_softcap")
    if raw_attn_cap is not None and float(raw_attn_cap) > 0.0:
        attn_dim["attn_logit_softcap"] = float(raw_attn_cap)
    if block_diff_cfg is not None:
        attn_dim["block_diffusion_mask"] = {
            "intra_block_bidirectional": True,
            "inter_block_causal": True,
            "block_size": block_diff_cfg["block_size"],
        }
    return (attn_dim, is_mla, has_dsa_lightning, num_attn_heads, head_dim)


def _build_recurrent_dim(
    text_cfg: Dict[str, Any],
    rec_enabled: bool,
    rec_kind: str,
    num_attn_heads: int,
    head_dim: int,
) -> Dict[str, Any]:
    """Build recurrent dimension block (supports asymmetric GDN & Lightning)."""
    if not rec_enabled:
        return {"enabled": False}
    lin_cfg = text_cfg.get("linear_attn_config") or {}
    rec_dim: Dict[str, Any] = {
        "enabled": True,
        "kind": rec_kind,
        "num_heads": int(lin_cfg.get("num_heads", text_cfg.get("linear_num_value_heads", num_attn_heads))),
        "head_dim": int(lin_cfg.get("head_dim", text_cfg.get("linear_key_head_dim", head_dim if rec_kind == "Lightning" else 128))),
    }
    if rec_kind == "Lightning":
        raw_conv = lin_cfg.get("short_conv_kernel_size", text_cfg.get("linear_conv_kernel_dim"))
        if raw_conv is not None and int(raw_conv) >= 1:
            rec_dim["short_conv_kernel_size"] = int(raw_conv)
        sched = str(lin_cfg.get("slope_schedule", text_cfg.get("lightning_slope_schedule", "alibi"))).lower()
        rec_dim["slope_schedule"] = sched if sched in ("alibi", "custom", "exponential") else "alibi"
        raw_slopes = lin_cfg.get("slopes", text_cfg.get("lightning_slopes"))
        if isinstance(raw_slopes, list) and raw_slopes:
            rec_dim["slopes"] = [float(x) for x in raw_slopes]
    else:
        rec_dim["short_conv_kernel_size"] = int(lin_cfg.get("short_conv_kernel_size", text_cfg.get("linear_conv_kernel_dim", 4)))
    rec_dim["state_dtype"] = "FP32"
    rec_dim["cow_state_slots_formula"] = "1 + max_draft_k"
    lin_kh = lin_cfg.get("num_key_heads", text_cfg.get("linear_num_key_heads"))
    if lin_kh is not None:
        rec_dim["num_key_heads"] = int(lin_kh)
    lin_vhd = lin_cfg.get("value_head_dim", text_cfg.get("linear_value_head_dim"))
    if lin_vhd is not None:
        rec_dim["value_head_dim"] = int(lin_vhd)
    if "gate_lower_bound" in lin_cfg:
        rec_dim["gate_lower_bound"] = float(lin_cfg["gate_lower_bound"])
    return rec_dim


def _partition_ffn_layers(text_cfg: Dict[str, Any], num_layers: int) -> Tuple[List[int], List[int]]:
    """Partition layer indices into `(ffn_dense_layers, ffn_moe_layers)` for MoE models."""
    mlp_types = text_cfg.get("mlp_layer_types") or []
    moe_freq = text_cfg.get("moe_layer_freq")
    first_k_dense = int(text_cfg.get("first_k_dense_replace", 0) or 0)
    if isinstance(mlp_types, list) and len(mlp_types) == num_layers:
        dense_l = [i for i, mt_i in enumerate(mlp_types) if str(mt_i).lower() == "dense"]
        moe_l = [i for i, mt_i in enumerate(mlp_types) if str(mt_i).lower() != "dense"]
        return (dense_l, moe_l)
    if isinstance(moe_freq, list) and len(moe_freq) == num_layers:
        dense_l = [i for i, flag in enumerate(moe_freq) if not flag]
        moe_l = [i for i, flag in enumerate(moe_freq) if flag]
        return (dense_l, moe_l)
    return (list(range(min(first_k_dense, num_layers))), list(range(min(first_k_dense, num_layers), num_layers)))


def _build_moe_dict(
    text_cfg: Dict[str, Any],
    arch_family: str,
    expert_wt_dtype: str,
    weight_keys: Sequence[str],
    *,
    n_routed: int,
) -> Dict[str, Any]:
    """Build MoE dimension dictionary for models with routed experts."""
    moe_inter = int(text_cfg.get("moe_intermediate_size") or text_cfg.get("intermediate_size") or 2048)
    n_shared = int(text_cfg.get("n_shared_experts", 0) or 0)
    shared_inter = int(text_cfg.get("shared_intermediate_size", moe_inter if n_shared > 0 else 0))
    default_score = "sigmoid" if arch_family in ("glm5_next", "deepseek_v3", "deepseek_v4", "minimax") else "softmax"
    scoring_func = str(text_cfg.get("scoring_func", default_score)).lower()
    if scoring_func not in ("sigmoid", "softmax") + forge_layouts.router_score_funcs():
        scoring_func = "softmax"
    use_bias = bool(
        text_cfg.get("use_routing_bias", False)
        or text_cfg.get("topk_method") == "noaux_tc"
        or any("e_score_correction_bias" in k or "routing_bias" in k for k in weight_keys[:3000])
    )
    router_dt = "FP32" if "32" in str(text_cfg.get("moe_router_dtype", "float32")) else "BF16"
    moe_dict: Dict[str, Any] = {
        "enabled": True,
        "n_routed_experts": n_routed,
        "n_shared_experts": n_shared,
        "num_experts_per_tok": int(text_cfg.get("num_experts_per_tok", 8)),
        "moe_intermediate_size": moe_inter,
        "shared_intermediate_size": shared_inter,
        "scoring_func": scoring_func,
        "norm_topk_prob": bool(text_cfg.get("norm_topk_prob", True)),
        "use_routing_bias": use_bias,
        "routed_scaling_factor": float(text_cfg.get("routed_scaling_factor", 1.0)),
        "router_dtype": router_dt,
        "expert_weight_dtype": expert_wt_dtype,
        "low_row_streaming_max": 8,
        "sram_mme_min_rows": 12,
        "forbid_extra_weight_copies_r2": True,
    }
    if text_cfg.get("topk_method"):
        moe_dict["topk_method"] = str(text_cfg["topk_method"])
    for opt_k in ("n_group", "topk_group", "moe_latent_size"):
        if text_cfg.get(opt_k) is not None:
            moe_dict[opt_k] = int(text_cfg[opt_k])
    pf_k = text_cfg.get("prefill_num_experts_per_tok")
    dc_k = text_cfg.get("decode_num_experts_per_tok")
    if pf_k is not None or dc_k is not None:
        base_topk = int(moe_dict["num_experts_per_tok"])
        moe_dict["prefill_num_experts_per_tok"] = int(pf_k) if pf_k is not None else base_topk
        moe_dict["decode_num_experts_per_tok"] = int(dc_k) if dc_k is not None else base_topk
    return moe_dict


def _build_ffn_and_moe_dim(
    text_cfg: Dict[str, Any],
    arch_family: str,
    expert_wt_dtype: str,
    weight_keys: Sequence[str],
    *,
    hidden_size: int,
    num_layers: int,
) -> Tuple[Dict[str, Any], bool, List[int], List[int]]:
    """Build FFN + MoE dimension block and layer partition."""
    n_routed = int(
        text_cfg.get("n_routed_experts")
        or text_cfg.get("num_local_experts")
        or text_cfg.get("num_experts")
        or 0
    )
    is_moe = n_routed > 0
    raw_act = str(text_cfg.get("hidden_act", text_cfg.get("hidden_activation", "silu"))).lower()
    act_map = {
        "silu": "silu",
        "swiglu": "swiglu",
        "swigluoai": "swigluoai",
        "gelu_pytorch_tanh": "gelu_pytorch_tanh",
        "gelu": "gelu_pytorch_tanh",
        "geglu": "geglu",
    }
    dense_inter = int(
        text_cfg.get("dense_intermediate_size")
        or text_cfg.get("intermediate_size")
        or (hidden_size * 3)
    )
    ffn_dim: Dict[str, Any] = {
        "dense_intermediate_size": dense_inter,
        "activation": act_map.get(raw_act, "swiglu"),
    }
    if text_cfg.get("swiglu_alpha") is not None:
        ffn_dim["swiglu_alpha"] = float(text_cfg["swiglu_alpha"])
    if text_cfg.get("swiglu_limit") is not None:
        ffn_dim["swiglu_limit"] = float(text_cfg["swiglu_limit"])

    if not is_moe:
        ffn_dim["moe"] = {"enabled": False}
        return (ffn_dim, False, list(range(num_layers)), [])
    ffn_dense_layers, ffn_moe_layers = _partition_ffn_layers(text_cfg, num_layers)
    ffn_dim["moe"] = _build_moe_dict(text_cfg, arch_family, expert_wt_dtype, weight_keys, n_routed=n_routed)
    return (ffn_dim, True, ffn_dense_layers, ffn_moe_layers)


def _build_residual_dim(text_cfg: Dict[str, Any], weight_keys: Sequence[str]) -> Tuple[Dict[str, Any], bool, bool]:
    """Detect Std vs mHC / low-rank HyperConnections residual descriptor."""
    has_hyper_conn_keys = any(
        "_hyper_connection" in k or "hyper_connection_mixer" in k for k in weight_keys[:3000]
    )
    hc_count_cfg = int(text_cfg.get("hc_count") or text_cfg.get("hc_mult") or 1)
    has_mhc = (
        bool(text_cfg.get("mhc", False))
        or hc_count_cfg > 1
        or has_hyper_conn_keys
        or any(".hc_attn_" in k or ".hc_ffn_" in k for k in weight_keys[:3000])
    )
    if not has_mhc:
        return ({"kind": "Std", "hc_mult": 1, "hc_sinkhorn_iters": 0}, False, False)
    is_lowrank_hc = ("hc_count" in text_cfg) or has_hyper_conn_keys or (text_cfg.get("hc_lowrank") is not None)
    residual_dim: Dict[str, Any] = {
        "kind": "mHC",
        "hc_mult": hc_count_cfg if hc_count_cfg > 1 else 4,
        "hc_sinkhorn_iters": int(text_cfg.get("hc_sinkhorn_iters", 0 if is_lowrank_hc else 20)),
        "hc_eps": float(text_cfg.get("hc_eps", 1e-6)),
    }
    hc_lr = text_cfg.get("hc_lowrank") or text_cfg.get("hyper_connection_lowrank") or text_cfg.get("hc_rank")
    if hc_lr is not None:
        residual_dim["hc_lowrank"] = int(hc_lr)
    return (residual_dim, True, has_hyper_conn_keys)


def _compose_token_mixers(
    sched: Dict[str, Any],
    is_mla: bool,
    block_diff_cfg: Optional[Dict[str, Any]],
) -> List[str]:
    """Compose ordered primitive token_mixer strings from layer schedule."""
    token_mixers: List[str] = []
    if sched["rec_enabled"]:
        token_mixers.append(f"Recurrent({sched['rec_kind']})")
    if block_diff_cfg is not None:
        if sched["sliding_layers"]:
            token_mixers.append("Attention(Sliding)")
        token_mixers.append("Attention(BlockDiffusion)")
        return token_mixers
    if is_mla:
        token_mixers.append("Attention(MLA)")
    elif sched["sliding_layers"] and len(sched["sliding_layers"]) == len(sched["attention_layers"]):
        token_mixers.append("Attention(Sliding)")
    elif sched["attention_layers"]:
        token_mixers.append("Attention(Causal)")
        if sched["sliding_layers"]:
            token_mixers.append("Attention(Sliding)")
    if sched["sparse_attn_layers"]:
        token_mixers.append("Attention(DSA)")
    return token_mixers


def _build_decode_loop(
    root_cfg: Dict[str, Any],
    text_cfg: Dict[str, Any],
    block_diff_cfg: Optional[Dict[str, Any]],
    *,
    is_moe: bool,
    rec_enabled: bool,
) -> Tuple[str, Dict[str, Any]]:
    """Build decode_loop primitive name and configuration block."""
    native_mtp = int(
        text_cfg.get("num_mtp_modules")
        or text_cfg.get("num_nextn_predict_layers")
        or text_cfg.get("mtp_num_hidden_layers")
        or root_cfg.get("mtp_num_hidden_layers")
        or 0
    )
    if block_diff_cfg is not None:
        return (
            "DecodeLoop(BlockDiffusion)",
            {"kind": "BlockDiffusion", "async_depth": 2, "block_diffusion": block_diff_cfg},
        )
    if native_mtp > 0 or is_moe:
        drafters = ["mtp", "dspine"] + (["dflash2"] if rec_enabled else [])
        return (
            "DecodeLoop(Speculative)",
            {
                "kind": "Speculative",
                "async_depth": 2,
                "speculation": {
                    "native_mtp_layers": native_mtp,
                    "supported_drafters": drafters,
                    "cow_state_slots_formula": "1 + max_draft_k",
                    "adaptive_k_targets": {"tp4_c8": 7, "tp8_c16": 7},
                },
            },
        )
    return ("DecodeLoop(Autoregressive)", {"kind": "Autoregressive", "async_depth": 2})


def _build_sharding_rules(flags: Dict[str, Any], engram_cfg: Dict[str, Any]) -> Dict[str, List[str]]:
    """Build TP column/row/replicated/host_ram sharding rules from architecture flags."""
    col_par = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "w13", "lm_head"]
    row_par = ["o_proj", "down_proj", "w2"]
    replicated = ["embed_tokens", "layernorm", "norm"]
    if flags["is_mla"]:
        col_par = ["q_proj", "k_proj", "v_proj", "q_b_proj", "kv_b_proj", "gate_proj", "up_proj", "w13", "lm_head"]
        replicated += ["q_a_proj", "kv_a_proj", "indexer."]
    if flags["qk_norm"]:
        replicated += ["q_norm", "k_norm"]
    if flags["has_mhc"]:
        replicated += ["hyper_connection"] if flags["has_hyper_conn_keys"] else ["hc_"]
    if flags["rec_enabled"]:
        _append_recurrent_sharding_rules(flags["rec_kind"], col_par, row_par, replicated)
    if flags["sparse_enabled"] and "indexer." not in replicated:
        replicated.append("indexer.")
    if flags["is_moe"]:
        replicated += [".mlp.gate.weight", ".mlp.gate.bias", ".mlp.gate.e_score_correction_bias", "routing_bias"]
    host_only = list(engram_cfg.get("host_tensor_patterns", [])) if engram_cfg.get("enabled") else []
    return {
        "column_parallel": col_par,
        "row_parallel": row_par,
        "replicated": replicated,
        "host_ram_only": host_only,
    }


def _append_recurrent_sharding_rules(
    rec_kind: str,
    col_par: List[str],
    row_par: List[str],
    replicated: List[str],
) -> None:
    if rec_kind == "KDA":
        # P0-10: KDA per-head tensors shard along axis 0 alongside q/k/v_proj.
        col_par += ["b_proj", "f_b_proj", "g_b_proj", "q_conv1d", "k_conv1d", "v_conv1d", "A_log", "dt_bias"]
        replicated += ["f_a_proj", "g_a_proj", "o_norm"]
    elif rec_kind == "GDN":
        col_par += ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"]
        if "out_proj" not in row_par:
            row_par.append("out_proj")
        replicated += ["A_log", "dt_bias", "conv1d"]
    elif rec_kind == "Lightning":
        replicated += ["slope_rate"]
    else:
        replicated += ["A_log", "dt_bias", "conv1d"]


def _build_family_tag(flags: Dict[str, Any]) -> str:
    """Assemble descriptive snake_case family tag from architectural traits."""
    parts: List[str] = []
    if flags["rec_enabled"]:
        parts.append(f"hybrid_{flags['rec_kind'].lower()}")
    if flags["has_block_diff"]:
        parts.append("block_diffusion")
    parts.append("mla" if flags["is_mla"] else ("sparse_gqa" if flags["sparse_enabled"] else "gqa"))
    for cond, label in (
        (flags["has_dsa_lightning"], "dsa"),
        (flags["has_mhc"], "mhc"),
        (flags["engram_enabled"], "engram"),
    ):
        if cond:
            parts.append(label)
    parts.append("moe" if flags["is_moe"] else "dense")
    if flags["use_gemma_norm"]:
        parts.append("gemma_norm")
    return "_".join(parts)


def _build_arch_block(
    root_cfg: Dict[str, Any],
    text_cfg: Dict[str, Any],
    hidden_size: int,
    num_layers: int,
    vocab_size: int,
) -> Dict[str, Any]:
    """Build top-level `architecture` block including EOS, pad, and logit softcap."""
    max_pos = int(text_cfg.get("max_position_embeddings", 32768))
    tie_emb = bool(text_cfg.get("tie_word_embeddings", root_cfg.get("tie_word_embeddings", False)))
    arch_block: Dict[str, Any] = {
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab_size,
        "max_position_embeddings": max(512, max_pos),
        "tie_word_embeddings": tie_emb,
    }
    eos_ids = _normalize_eos(text_cfg.get("eos_token_id") or root_cfg.get("eos_token_id"))
    if eos_ids:
        arch_block["eos_token_ids"] = eos_ids
    pad_id = text_cfg.get("pad_token_id") if text_cfg.get("pad_token_id") is not None else root_cfg.get("pad_token_id")
    if isinstance(pad_id, int):
        arch_block["pad_token_id"] = pad_id
    raw_final_cap = text_cfg.get("final_logit_softcapping")
    if raw_final_cap is None:
        raw_final_cap = text_cfg.get("final_logit_softcap")
    if raw_final_cap is not None and float(raw_final_cap) > 0.0:
        arch_block["final_logit_softcap"] = float(raw_final_cap)
    return arch_block


def _attach_spec_levers(
    spec: Dict[str, Any],
    supported_tp: Sequence[int],
    default_tp: int,
    *,
    is_mla: bool,
    is_kda_spec: bool,
) -> None:
    """Auto-embed architecture-driven levers and TP runner bags into `spec`."""
    rec_profile = recommend_lever_profile(spec, tp=default_tp)
    spec["levers"] = dict(rec_profile["levers"])
    if (not is_mla) and (not is_kda_spec) and (1 in supported_tp) and any(t >= 2 for t in supported_tp):
        # Keep shared `runner_levers` accepted by BOTH TP1 and multi-card TP runners; put TP1-only
        # promoted flags in `tp1_runner_levers` so `banz_qwen4_tp_runner` never rejects unknown keys.
        shared_acc = ACCEPTED_LEVERS_QWEN4_TP1 & ACCEPTED_LEVERS_QWEN4_TP
        spec["runner_levers"] = _filter_runner_levers(rec_profile["runner_levers"], shared_acc)
        spec["tp1_runner_levers"] = dict(rec_profile["tp1_runner_levers"])
    else:
        spec["runner_levers"] = dict(rec_profile["runner_levers"])
        if 1 in supported_tp and not (is_mla or is_kda_spec):
            spec["tp1_runner_levers"] = dict(rec_profile["tp1_runner_levers"])


def build_model_spec(
    hf_dir: str,
    root_cfg: Dict[str, Any],
    weight_index: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Build a schema.json-conformant Banz F1 ModelSpec from HF config + optional safetensors index."""
    text_cfg = root_cfg.get("text_config") if isinstance(root_cfg.get("text_config"), dict) else root_cfg
    weight_keys = list(((weight_index or {}).get("weight_map") or {}).keys())

    arch_family = detect_arch_family(root_cfg, text_cfg)
    has_vision = isinstance(root_cfg.get("vision_config"), dict)
    quant_summary, expert_wt_dtype = forge_layouts.expert_dtype_overlay(
        root_cfg, text_cfg, _detect_quantization(root_cfg, text_cfg, weight_keys)
    )
    engram_cfg = _detect_engram(root_cfg, text_cfg, weight_keys)
    block_diff_cfg = _detect_block_diffusion(root_cfg, text_cfg)

    hidden_size = int(text_cfg.get("hidden_size", 4096))
    num_layers = int(text_cfg.get("num_hidden_layers", 32))
    vocab_size = int(text_cfg.get("vocab_size", 32000))
    max_pos = int(text_cfg.get("max_position_embeddings", 32768))

    base_name = os.path.basename(hf_dir.rstrip("/\\")) if hf_dir.rstrip("/\\") else arch_family
    model_id = re.sub(r"[^a-z0-9._-]+", "-", base_name.lower()).strip("-") or arch_family

    norm_dim, use_gemma_norm, qk_norm = _build_norm_config(text_cfg, arch_family, weight_keys)
    sched = _build_token_mixer_schedule(text_cfg, arch_family, num_layers)
    attn_dim, is_mla, has_dsa_lightning, num_attn_heads, head_dim = _build_attention_dim(
        text_cfg, arch_family, sched, weight_keys,
        hidden_size=hidden_size, num_layers=num_layers, block_diff_cfg=block_diff_cfg,
    )
    rec_dim = _build_recurrent_dim(text_cfg, sched["rec_enabled"], sched["rec_kind"], num_attn_heads, head_dim)
    ffn_dim, is_moe, ffn_dense_layers, ffn_moe_layers = _build_ffn_and_moe_dim(
        text_cfg, arch_family, expert_wt_dtype, weight_keys, hidden_size=hidden_size, num_layers=num_layers,
    )
    residual_dim, has_mhc, has_hyper_conn_keys = _build_residual_dim(text_cfg, weight_keys)
    decode_prim, decode_loop = _build_decode_loop(
        root_cfg, text_cfg, block_diff_cfg, is_moe=is_moe, rec_enabled=sched["rec_enabled"]
    )

    est_bytes = _estimate_model_weight_bytes_from_dims(
        hidden_size,
        vocab_size,
        {"attention": attn_dim, "recurrent": rec_dim, "ffn": ffn_dim},
        (len(sched["attention_layers"]), len(sched["recurrent_layers"]), len(ffn_dense_layers), len(ffn_moe_layers)),
        weight_index=weight_index,
    )
    text_est_gib = (est_bytes / (1024.0 ** 3)) * (0.94 if has_vision and weight_index else 1.0)
    supported_tp = [tp for tp in (1, 2, 4, 8) if (text_est_gib / tp) <= 82.0] or [8]
    default_tp = supported_tp[0] if supported_tp[0] >= 4 else (4 if 4 in supported_tp and text_est_gib > 48 else supported_tp[0])

    flags = {
        "is_mla": is_mla,
        "qk_norm": qk_norm,
        "has_mhc": has_mhc,
        "has_hyper_conn_keys": has_hyper_conn_keys,
        "rec_enabled": sched["rec_enabled"],
        "rec_kind": sched["rec_kind"],
        "sparse_enabled": bool(attn_dim["sparse_indexer"].get("enabled")),
        "has_dsa_lightning": has_dsa_lightning,
        "is_moe": is_moe,
        "engram_enabled": bool(engram_cfg.get("enabled")),
        "has_block_diff": block_diff_cfg is not None,
        "use_gemma_norm": use_gemma_norm,
    }
    sharding_block: Dict[str, Any] = {
        "supported_tp": supported_tp,
        "default_tp": default_tp,
        "ep_mode": "tp_sharded_experts" if is_moe else "none",
        "fast_ar_shm_max_bytes_per_rank": 524288,
        "rules": _build_sharding_rules(flags, engram_cfg),
    }
    if default_tp == 8:
        sharding_block["topology"] = build_tp_topology(8)

    raw_kv_dt = str(text_cfg.get("kv_cache_dtype") or root_cfg.get("kv_cache_dtype") or "").strip()
    valid_kv_dts = {"int4_symmetric_group32", "int4_turboquant_fwht128", "pure3bit", "fp8_e4m3_group32", "bf16"}
    resolved_kv_dt = raw_kv_dt if raw_kv_dt in valid_kv_dts else "int4_symmetric_group32"
    long_prefill_mode = (
        "cp_macro_chunk_block_causal"
        if block_diff_cfg
        else ("cp_macro_chunk_with_sparse_indexer" if flags["sparse_enabled"] else "cp_macro_chunk_standard")
    )

    spec: Dict[str, Any] = {
        "schema_version": 1,
        "model_id": model_id,
        "family": _build_family_tag(flags),
        "hf_reference": {
            "model_type": str(text_cfg.get("model_type") or root_cfg.get("model_type") or arch_family),
            "architectures": list(root_cfg.get("architectures") or text_cfg.get("architectures") or []),
            "checkpoint_hint": hf_dir,
            "quantization": quant_summary,
            "multimodal_vision": has_vision,
        },
        "architecture": _build_arch_block(root_cfg, text_cfg, hidden_size, num_layers, vocab_size),
        "primitives": {
            "norm": norm_dim["type"],
            "token_mixer": _compose_token_mixers(sched, is_mla, block_diff_cfg),
            "ffn": (["FFN(Dense)"] if ffn_dense_layers else []) + (["FFN(MoE)"] if ffn_moe_layers else []),
            "engram": "EngramHostPrefetch" if flags["engram_enabled"] else "None",
            "residual": "Residual(mHC)" if has_mhc else "Residual(Std)",
            "decode_loop": decode_prim,
        },
        "dimensions": {
            "norm": norm_dim,
            "attention": attn_dim,
            "recurrent": rec_dim,
            "ffn": ffn_dim,
            "residual": residual_dim,
            "engram_host_prefetch": engram_cfg,
        },
        "layer_schedule": {
            "attention_layers": sched["attention_layers"],
            "sliding_attention_layers": sched["sliding_layers"],
            "sparse_attention_layers": sched["sparse_attn_layers"],
            "recurrent_layers": sched["recurrent_layers"],
            "ffn_dense_layers": ffn_dense_layers,
            "ffn_moe_layers": ffn_moe_layers,
            "engram_layers": list(engram_cfg.get("layers", [])) if flags["engram_enabled"] else [],
        },
        "sharding": sharding_block,
        "context_regimes": {
            "short": {
                "max_tokens": min(4096, max(512, max_pos)),
                "prefill_mode": "block_causal_sram_mme" if block_diff_cfg else "dense_sram_mme",
                "kv_dtype": "int4_symmetric_group32",
            },
            "medium": {
                "max_tokens": min(32768, max(2048, max_pos)),
                "prefill_tile_rows": 512,
                "prefill_mode": "block_causal_rolling_sram" if block_diff_cfg else "rolling_sram_tiled",
                "kv_dtype": "int4_symmetric_group32",
            },
            "long": {
                "max_tokens": min(524288, max(8192, max_pos)),
                "prefill_mode": long_prefill_mode,
                "kv_dtype": "int4_symmetric_group32",
                "cp_degrees": [d for d in (2, 4, 8) if d <= max(supported_tp)] or [1],
            },
        },
        "kv_cache": {
            "dtype": resolved_kv_dt,
            "block_tokens": CANONICAL_KV_BLOCK_TOKENS,
            "tp8_lane_or_ownership": True,
            "host_ram_preempt_by_swap": True,
            "block_causal_commit": bool(block_diff_cfg is not None),
        },
        "prefix_cache": {
            "joint_kv_and_recurrent": bool(sched["rec_enabled"]),
            "prompt_end_only": True,
            "end_of_gen_tail_fuse": True,
            "one_row_per_session_supersede": True,
        },
        "decode_loop": decode_loop,
    }
    spec = forge_layouts.apply(spec, root_cfg, text_cfg, weight_index, hf_dir, build_tp_topology)
    is_mla, supported_tp, default_tp = forge_layouts.lever_inputs(spec, is_mla)
    _attach_spec_levers(
        spec,
        supported_tp,
        default_tp,
        is_mla=is_mla,
        is_kda_spec=bool(sched["rec_enabled"] and sched["rec_kind"] == "KDA"),
    )
    return spec, arch_family


def _estimate_model_weight_bytes_from_dims(
    hidden: int,
    vocab: int,
    dims: Dict[str, Any],
    layer_counts: Tuple[int, int, int, int],
    *,
    weight_index: Optional[Dict[str, Any]] = None,
) -> int:
    """Estimate total model weight bytes (uses safetensors metadata.total_size if available)."""
    if weight_index and isinstance(weight_index.get("metadata"), dict):
        ts = weight_index["metadata"].get("total_size")
        if isinstance(ts, int) and ts > 0:
            return ts

    attn_dim = dims.get("attention") or {}
    rec_dim = dims.get("recurrent") or {}
    ffn_dim = dims.get("ffn") or {}
    n_attn_layers, n_rec_layers, n_dense_ffn, n_moe_ffn = layer_counts

    # Analytical fallback
    total = 2 * vocab * hidden * 2  # embed + lm_head in BF16
    # Attention params (BF16 = 2B)
    hq = int(attn_dim.get("num_attention_heads", 32))
    hkv = int(attn_dim.get("num_key_value_heads", hq))
    hd = int(attn_dim.get("head_dim") or 128)
    if attn_dim.get("kv_lora_rank", 0) > 0:
        ql = int(attn_dim.get("q_lora_rank", 1536))
        kvl = int(attn_dim.get("kv_lora_rank", 512))
        qkn = int(attn_dim.get("qk_nope_head_dim", 128))
        qkr = int(attn_dim.get("qk_rope_head_dim", 64))
        vhd = int(attn_dim.get("v_head_dim", 128))
        attn_params = (
            hidden * ql
            + ql * hq * (qkn + qkr)
            + hidden * (kvl + qkr)
            + kvl * hq * (qkn + vhd)
            + (hq * vhd) * hidden
        )
    else:
        attn_params = hidden * (hq * hd + 2 * hkv * hd) + (hq * hd) * hidden
    total += n_attn_layers * attn_params * 2

    # Recurrent params
    if rec_dim.get("enabled"):
        rh = int(rec_dim.get("num_heads", 64))
        rhd = int(rec_dim.get("head_dim", 128))
        rec_params = 4 * hidden * (rh * rhd) + (rh * rhd) * hidden
        total += n_rec_layers * rec_params * 2

    # Dense FFN (BF16)
    di = int(ffn_dim.get("dense_intermediate_size", hidden * 3))
    total += n_dense_ffn * (3 * hidden * di) * 2

    # MoE FFN
    moe = ffn_dim.get("moe") or {}
    if moe.get("enabled") and n_moe_ffn > 0:
        n_exp = int(moe.get("n_routed_experts", 64))
        mi = int(moe.get("moe_intermediate_size", 2048))
        edt = str(moe.get("expert_weight_dtype", "F8_E4M3"))
        bpe = 0.5 if "FP4" in edt else (1.0 if "F8" in edt else 2.0)
        shared_n = int(moe.get("n_shared_experts", 0))
        shared_i = int(moe.get("shared_intermediate_size", mi))
        per_layer_moe = int(n_exp * (3 * hidden * mi) * bpe) + shared_n * (3 * hidden * shared_i) * 2
        total += n_moe_ffn * per_layer_moe

    return total


# ---------------------------------------------------------------------------
# Built-in JSON Schema Validator (stdlib-only, validates against schema.json)
# ---------------------------------------------------------------------------

def _check_schema_object(val: Any, sch: Dict[str, Any], path: str, errors: List[str]) -> None:
    if not isinstance(val, dict):
        errors.append(f"{path}: expected object, got {type(val).__name__}")
        return
    for req in sch.get("required", []):
        if req not in val:
            errors.append(f"{path}: missing required key '{req}'")
    props = sch.get("properties", {})
    add_props = sch.get("additionalProperties")
    for k, v in val.items():
        if k in props:
            _check_schema_node(v, props[k], f"{path}.{k}", errors)
        elif isinstance(add_props, dict):
            _check_schema_node(v, add_props, f"{path}.{k}", errors)


def _check_schema_array(val: Any, sch: Dict[str, Any], path: str, errors: List[str]) -> None:
    if not isinstance(val, list):
        errors.append(f"{path}: expected array, got {type(val).__name__}")
        return
    if "minItems" in sch and len(val) < sch["minItems"]:
        errors.append(f"{path}: len {len(val)} < minItems {sch['minItems']}")
    item_sch = sch.get("items")
    if isinstance(item_sch, dict):
        for idx, item in enumerate(val):
            _check_schema_node(item, item_sch, f"{path}[{idx}]", errors)


def _check_schema_numeric(
    val: Any,
    sch: Dict[str, Any],
    path: str,
    errors: List[str],
    *,
    int_only: bool = False,
) -> None:
    expected_types: Any = int if int_only else (int, float)
    if not isinstance(val, expected_types) or isinstance(val, bool):
        label = "integer" if int_only else "number"
        errors.append(f"{path}: expected {label}, got {type(val).__name__}")
        return
    if "minimum" in sch and val < sch["minimum"]:
        errors.append(f"{path}: {val} < minimum {sch['minimum']}")
    if (not int_only) and "exclusiveMinimum" in sch and val <= sch["exclusiveMinimum"]:
        errors.append(f"{path}: {val} <= exclusiveMinimum {sch['exclusiveMinimum']}")
    if "maximum" in sch and val > sch["maximum"]:
        errors.append(f"{path}: {val} > maximum {sch['maximum']}")


def _check_schema_string(val: Any, sch: Dict[str, Any], path: str, errors: List[str]) -> None:
    if not isinstance(val, str):
        errors.append(f"{path}: expected string, got {type(val).__name__}")
        return
    if "minLength" in sch and len(val) < sch["minLength"]:
        errors.append(f"{path}: len {len(val)} < minLength {sch['minLength']}")


def _check_schema_boolean(val: Any, _sch: Dict[str, Any], path: str, errors: List[str]) -> None:
    if not isinstance(val, bool):
        errors.append(f"{path}: expected boolean, got {type(val).__name__}")


_SCHEMA_TYPE_CHECKERS: Dict[str, Any] = {
    "object": _check_schema_object,
    "array": _check_schema_array,
    "integer": functools.partial(_check_schema_numeric, int_only=True),
    "number": _check_schema_numeric,
    "string": _check_schema_string,
    "boolean": _check_schema_boolean,
}


def _check_schema_node(val: Any, sch: Dict[str, Any], path: str, errors: List[str]) -> None:
    if "const" in sch and val != sch["const"]:
        errors.append(f"{path}: expected const {sch['const']!r}, got {val!r}")
        return
    if "enum" in sch and val not in sch["enum"] and val not in SCHEMA_ENUM_COMPAT.get(path, ()):
        errors.append(f"{path}: value {val!r} not in enum {sch['enum']}")
        return
    checker = _SCHEMA_TYPE_CHECKERS.get(str(sch.get("type", "")))
    if checker is not None:
        checker(val, sch, path, errors)


def validate_spec_against_schema(spec: Dict[str, Any], schema_path: Path = DEFAULT_SCHEMA_PATH) -> List[str]:
    """Validate `spec` against `models/schema.json` using stdlib-only recursive checks."""
    if not schema_path.is_file():
        return [f"Schema file missing: {schema_path}"]
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors: List[str] = []
    _check_schema_node(spec, schema, "$", errors)
    return errors


# ---------------------------------------------------------------------------
# Kernel Gap Diff Analyzer
# ---------------------------------------------------------------------------

def _add_unique_ops(ops: List[str], names: Sequence[str]) -> None:
    for op in names:
        if op not in ops:
            ops.append(op)


def _collect_attn_ops(ops: List[str], attn: Dict[str, Any], prims: Dict[str, Any], max_pos: int) -> bool:
    is_mla = int(attn.get("kv_lora_rank", 0) or 0) > 0 or str(attn.get("kind", "")).upper() in ("MLA", "MLA_DSA")
    if attn.get("rope", {}).get("enabled", False):
        _add_unique_ops(ops, ("rope",) if is_mla else ("rope", "rope_neox_head", "megafused_norm_rope_f8"))
    if not is_mla and max_pos >= 32768:
        _add_unique_ops(ops, ("mme_attn_tile",))
    if attn.get("attention_output_gate", False):
        _add_unique_ops(ops, ("attn_output_gate",))
    if attn.get("attn_sink", False):
        _add_unique_ops(ops, ("attn_decode_sink", "mme_prefill_flash_sink"))
    if attn.get("o_act_quant"):
        _add_unique_ops(ops, ("fp8_fake_quant_b32",))
    sparse_idx = attn.get("sparse_indexer", {})
    if sparse_idx.get("enabled", False) or "Attention(DSA)" in prims.get("token_mixer", []):
        _add_unique_ops(ops, ("dsa_indexer_score", "layer_norm"))
        if sparse_idx.get("kpool_compress", False) or sparse_idx.get("kind") == "dsa_lightning":
            _add_unique_ops(ops, ("dsa_kpool_topk",))
        if is_mla:
            _add_unique_ops(ops, ("mme_dsa_softmax", "dsa_kpool_softmax"))
    return is_mla


_RECURRENT_KIND_OPS: Dict[str, Tuple[str, ...]] = {
    "KDA": ("recurrent_kda", "slim_decode_kda", "wy_prefill_ops", "wy_prefill_ops_hilo", "kda_prefill_causal"),
    "GDN": ("recurrent_gdn", "slim_decode_kda", "wy_prefill_ops", "gdn_diag_inv16", "gdn_decode_mega"),
    "MAMBA": ("recurrent_mamba",),
    "LIGHTNING": ("recurrent_lightning",),
}


def _collect_recurrent_ops(ops: List[str], rec: Dict[str, Any], is_mhc: bool) -> None:
    if not rec.get("enabled", False):
        return
    if int(rec.get("short_conv_kernel_size", 0) or 0) > 0:
        _add_unique_ops(ops, ("causal_conv1d",))
    rk = str(rec.get("kind", "")).upper()
    _add_unique_ops(ops, _RECURRENT_KIND_OPS.get(rk, ()))
    if rk == "KDA" and is_mhc:
        _add_unique_ops(ops, ("mhc_kda_fused",))


def _collect_moe_and_quant_ops(ops: List[str], moe: Dict[str, Any], hf_quant: str) -> None:
    if moe.get("enabled", False):
        _add_unique_ops(ops, ("moe_router_topk", "moe_mme_ops"))
        exp_dt = str(moe.get("expert_weight_dtype", ""))
        if "F8" in exp_dt or "fp8" in hf_quant:
            _add_unique_ops(ops, ("fp8_dequant_quant", "prmoe_f8mac_fast", "prmoe_gu_swiglu_fp8", "swiglu_f8quant"))
        if "FP4" in exp_dt or "E2M1" in exp_dt:
            _add_unique_ops(ops, ("mxfp4_weight_unpack",))
    if "fp8" in hf_quant:
        _add_unique_ops(ops, ("fp8_dequant_quant",))
    if "fp4" in hf_quant or "e2m1" in hf_quant:
        _add_unique_ops(ops, ("mxfp4_weight_unpack",))


def _collect_mhc_and_engram_ops(ops: List[str], res: Dict[str, Any], engram: Dict[str, Any], is_mhc: bool) -> None:
    if is_mhc:
        _add_unique_ops(ops, ("mhc_sinkhorn", "mhc_collapse"))
        if int(res.get("hc_sinkhorn_iters", 0) or 0) > 0:
            _add_unique_ops(ops, ("mhc_ms", "mhc_ms_post", "fused_norm_hc_f8", "mhc_sink_norm_f8"))
        else:
            _add_unique_ops(ops, ("hc_ops", "hc_post_norm_fused", "hc_pre_fused", "hc_pre_mix_t8"))
    if engram.get("enabled", False):
        _add_unique_ops(ops, ("engram_gate_fuse",))
        pats = " ".join(str(p).lower() for p in (engram.get("host_tensor_patterns") or []))
        if engram.get("ple_embed_dim") or "ple" in pats:
            _add_unique_ops(ops, ("ple_gate", "ple_conv1d_d3"))


def _collect_decode_and_runner_ops(ops: List[str], spec: Dict[str, Any]) -> None:
    dloop = spec.get("decode_loop", {})
    dkind = dloop.get("kind")
    if dkind == "BlockDiffusion":
        _add_unique_ops(ops, ("diffusion_unmask",))
    elif dkind == "Speculative":
        _add_unique_ops(ops, ("mtp_verify_advance",))
        drafters = {str(d).lower() for d in (dloop.get("speculation", {}).get("supported_drafters") or [])}
        if "dflash2" in drafters:
            _add_unique_ops(ops, ("df2_draft_fused", "df2_topk_merge_sel", "dflash2_conv", "dflash2_selector"))
        if "dspine2" in drafters:
            _add_unique_ops(ops, ("dspine2_ops",))

    supported_tp = spec.get("sharding", {}).get("supported_tp") or []
    if any(int(t) >= 2 for t in supported_tp):
        _add_unique_ops(ops, ("roce_reduce_bf16",))

    # Package explicit choices for every supported rank. Compilation does not enable a lever.
    scopes = [flags for key, flags in spec.items()
              if (key == "runner_levers" or re.fullmatch(r"tp[1-9]\d*_runner_levers", key))
              and isinstance(flags, dict)]
    opt_runner_ops = ("kda_mega", "gdn_mega_24tpc", "router_topk_fast", "hc_silu_f8", "mega_post_f8")
    for flags in scopes:
        _add_unique_ops(ops, [op for op in opt_runner_ops if flags.get(op) is True])

    # Ship the direct path's companions with compatible graphs, even when selected at runtime.
    # Resolve namespaced entries from the same catalog as the graph's HC implementation.
    if {"recurrent_gdn", "hc_ops", "ple_gate", "prmoe_f8mac_fast"}.issubset(ops):
        prefix = OP_TO_KERNEL["hc_ops"][0].removesuffix("hc_ops_bf16.c")
        for lever in ("gdn_mega_24tpc", "router_topk_fast", "mega_post_f8",
                      "hc_pre_mix_t1_fp8", "splitkv_int4_24tpc"):
            choices = [flags[lever] for flags in scopes if lever in flags]
            if choices and not any(value is True for value in choices):
                continue
            op = lever if lever in OP_TO_KERNEL else prefix + lever
            if op not in OP_TO_KERNEL:
                raise ValueError(f"Missing kernel registration for runner lever {lever}")
            _add_unique_ops(ops, (op,))


def required_ops_for_spec(spec: Dict[str, Any]) -> List[str]:
    """Derive exact set of core + promoted Wave 1..6 TPC-C kernel ops required by a ModelSpec."""
    ops: List[str] = [
        "embedding_lookup",
        "rms_norm",
        "residual_add_rms_norm",
        "swiglu_or_geglu",
        "attn_decode_paged",
        "attn_online_finalize",
        "int4_kv_quant",
        "int4_kv_dequant",
        "int4_kv_quant_idx",
        "int4_kv_dequant_idx",
        "kv_fwht_rotate",
        "mme_prefill_flash_attn",
        "splitkv_int4_attn",
        "slim_decode_swiglu",
        "slim_decode_splitkv",
        "vocab_bitmask",
        "argmax_finish",
    ]
    arch = spec.get("architecture", {})
    dims = spec.get("dimensions", {})
    prims = spec.get("primitives", {})
    max_pos = int(arch.get("max_position_embeddings", 0) or 0)
    res = dims.get("residual", {})
    is_mhc = res.get("kind") == "mHC"

    _collect_attn_ops(ops, dims.get("attention", {}), prims, max_pos)
    _collect_recurrent_ops(ops, dims.get("recurrent", {}), is_mhc)
    if str(spec.get("kv_cache", {}).get("dtype", "")).lower() == "pure3bit":
        _add_unique_ops(ops, ("kv_pure3bit",))
    _collect_moe_and_quant_ops(
        ops, dims.get("ffn", {}).get("moe", {}), str(spec.get("hf_reference", {}).get("quantization", "")).lower()
    )
    _collect_mhc_and_engram_ops(ops, res, dims.get("engram_host_prefetch", {}), is_mhc)
    _collect_decode_and_runner_ops(ops, spec)
    return ops


def get_75_elf_inventory(kernels_dir: Path = DEFAULT_KERNELS_DIR) -> Dict[str, Any]:
    """Audit `kernels/src/*.c` + `*.h` against `OP_TO_KERNEL`, NO-GO companions and runner variants."""
    c_files = sorted(p.name for p in kernels_dir.glob("*.c") if p.is_file()) if kernels_dir.is_dir() else []
    h_files = sorted(p.name for p in kernels_dir.glob("*.h") if p.is_file()) if kernels_dir.is_dir() else []
    c_set = set(c_files)
    mapped_files = {kf for kf, _ in OP_TO_KERNEL.values()}
    nogo_files = set(NOGO_COMPANION_KERNELS.keys())
    variant_files = set(RUNNER_VARIANT_KERNELS.keys())
    return {
        "kernels_dir": str(kernels_dir),
        "expected_elf_total": ELF_CATALOG_TOTAL,
        "c_source_count": len(c_files),
        "h_header_count": len(h_files),
        "mapped_op_count": len(OP_TO_KERNEL),
        "mapped_on_disk_count": len(mapped_files & c_set),
        "mapped_not_on_disk": sorted(mapped_files - c_set),
        "nogo_companion_on_disk_count": len(nogo_files & c_set),
        "runner_variant_on_disk_count": len(variant_files & c_set),
        "unaccounted_c_files": sorted(c_set - mapped_files - nogo_files - variant_files),
        "pending_prereq_count": len(PENDING_KERNEL_PREREQS),
    }


def get_85_elf_inventory(
    kernels_dir: Path = DEFAULT_KERNELS_DIR,
    tpc_kernels_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audit both kernel source directories, including optional decode kernels."""
    base = get_75_elf_inventory(kernels_dir=kernels_dir)
    tk_dir = tpc_kernels_dir if tpc_kernels_dir is not None else (kernels_dir.parent.parent / "tpc_kernels")
    tk_c_files = sorted(p.name for p in tk_dir.glob("*.c") if p.is_file()) if tk_dir.is_dir() else []
    tk_set = set(tk_c_files)
    w16_mapped = {kf for kf, _ in WAVE16_TPC_KERNELS.values()}
    total_on_disk = int(base["c_source_count"]) + len(tk_c_files)
    missing_optional_variants = max(
        0, len(RUNNER_VARIANT_KERNELS) - int(base["runner_variant_on_disk_count"])
    )
    expected_src_here = ELF_CATALOG_TOTAL - missing_optional_variants
    expected_w23_here = ELF_CATALOG_TOTAL_W23 - missing_optional_variants
    complete_85 = (
        total_on_disk == expected_w23_here
        and len(base["unaccounted_c_files"]) == 0
        and int(base["runner_variant_on_disk_count"]) >= 2
        and (int(base["mapped_on_disk_count"]) + int(base["nogo_companion_on_disk_count"])
             + int(base["runner_variant_on_disk_count"]) == expected_src_here)
        and len(w16_mapped - tk_set) == 0
        and len(tk_set - w16_mapped) == 0
    )
    return {
        **base,
        "tpc_kernels_dir": str(tk_dir),
        "expected_elf_total_w16": ELF_CATALOG_TOTAL_W16,
        "expected_elf_total_w20": ELF_CATALOG_TOTAL_W20,
        "wave16_c_source_count": len(tk_c_files),
        "wave16_mapped_on_disk_count": len(w16_mapped & tk_set),
        "wave16_missing": sorted(w16_mapped - tk_set),
        "wave16_unaccounted": sorted(tk_set - w16_mapped),
        "total_c_source_count": total_on_disk,
        "catalog_83_complete": complete_85,
        "catalog_85_complete": complete_85,
    }


def get_83_elf_inventory(
    kernels_dir: Path = DEFAULT_KERNELS_DIR,
    tpc_kernels_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compatibility alias for `get_85_elf_inventory` (full 85/85 LUT-free TPC ELF catalog)."""
    return get_85_elf_inventory(kernels_dir=kernels_dir, tpc_kernels_dir=tpc_kernels_dir)


def compute_kernel_gap_diff(spec: Dict[str, Any], kernels_dir: Path = DEFAULT_KERNELS_DIR) -> Dict[str, Any]:
    """Compare required ops for `spec` against files present in `kernels/src/`."""
    present_files = set(p.name for p in kernels_dir.iterdir() if p.is_file()) if kernels_dir.is_dir() else set()
    on_disk_c_count = sum(1 for fn in present_files if fn.endswith(".c"))
    req_ops = required_ops_for_spec(spec)
    covered: List[Dict[str, str]] = []
    pending: List[Dict[str, str]] = []
    missing: List[Dict[str, str]] = []

    for op in req_ops:
        kfile, desc = OP_TO_KERNEL[op]
        entry = {"op": op, "kernel": kfile, "description": desc}
        if kfile in present_files:
            covered.append(entry)
        elif kfile in PENDING_KERNEL_PREREQS and PENDING_KERNEL_PREREQS[kfile][0] in present_files:
            prereq, note = PENDING_KERNEL_PREREQS[kfile]
            pending.append({**entry, "prereq_on_disk": prereq, "note": note})
        else:
            missing.append(entry)

    card_gap = _card_gap_summary(spec)
    return {
        "kernels_dir": str(kernels_dir),
        "elf_catalog_total": ELF_CATALOG_TOTAL,
        "on_disk_c_count": on_disk_c_count,
        "total_required": len(req_ops),
        "covered_count": len(covered),
        "pending_count": len(pending),
        "missing_count": len(missing),
        # Coarse: a kernel source file exists for every op family. Says nothing about running on cards.
        "ready_for_day1": len(missing) == 0 and len(pending) == 0,
        "card_ready": bool(card_gap.get("card_ready")),
        "card_gap": card_gap,
        "covered": covered,
        "pending": pending,
        "missing": missing,
    }


def _card_gap_summary(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Hook (B7): the honest card answer from tools/banz_card_gap.py (runner, dropped fields, binders, features)."""
    import banz_card_gap  # local import: banz_card_gap reads this module's runner table

    return banz_card_gap.card_gap_summary(spec, sys.modules[__name__])


# ---------------------------------------------------------------------------
# Subcommand 2: MME GEMM Shape Planner (`mme-plan`)
# ---------------------------------------------------------------------------

def get_phase_moe_topk(moe: Dict[str, Any]) -> Tuple[int, int]:
    """Return `(prefill_num_experts_per_tok, decode_num_experts_per_tok)` defaulting to `num_experts_per_tok`."""
    base_k = int(moe.get("num_experts_per_tok", 8))
    pf_raw = moe.get("prefill_num_experts_per_tok")
    dc_raw = moe.get("decode_num_experts_per_tok")
    prefill_k = int(pf_raw) if pf_raw is not None else base_k
    decode_k = int(dc_raw) if dc_raw is not None else base_k
    return (prefill_k, decode_k)


def _ceildiv_aligned(val: int, divisor: int, align: int = 1) -> int:
    q = max(1, (val + divisor - 1) // divisor)
    if align > 1:
        q = ((q + align - 1) // align) * align
    return q


def _resolve_mme_m_buckets(
    m_buckets: Optional[Sequence[int]],
    exact_18_buckets: bool,
    p7_buckets: bool,
) -> Tuple[str, Tuple[int, ...]]:
    if m_buckets is not None:
        return ("custom", tuple(int(x) for x in m_buckets))
    if p7_buckets:
        return ("p7", MME_BATCH_ROWS_P7)
    if exact_18_buckets:
        return ("exact_18", MME_BATCH_ROWS_EXACT_18)
    return ("default", MME_BATCH_ROWS)


def _resolve_mme_dense_dtypes(hf_quant: str) -> Tuple[str, ...]:
    if "bf16_or_fp8" in hf_quant:
        return ("BF16", "FP8_143")
    if "bf16_dense" in hf_quant or "bf16_gdn" in hf_quant:
        return ("BF16",)
    if "fp8_dense" in hf_quant:
        return ("FP8_143",)
    if (
        "fp8" in hf_quant
        and "compressed_tensors" not in hf_quant
        and not re.search(r"fp8[^_]*(?:_e4m3(?:fnuz)?)?_experts", hf_quant)
    ):
        return ("FP8_143",)
    return ("BF16",)


class _MmeShapeCollector:
    """Shared deduplicating MME GEMM shape accumulator for spec and .bnzw planners."""

    def __init__(self, active_m: Tuple[int, ...], dense_dts: Tuple[str, ...] = ("BF16",)) -> None:
        self.active_m = active_m
        self.dense_dts = dense_dts
        self.unique_shapes: Dict[Tuple[int, int, int, str, str, int, int], Dict[str, Any]] = {}

    def add(
        self,
        role: str,
        tp: int,
        k_n: Tuple[int, int],
        *,
        dtype: str = "BF16",
        out_dtype: str = "BF16",
        m_values: Optional[Sequence[int]] = None,
    ) -> None:
        k_dim, n_dim = k_n
        if k_dim <= 0 or n_dim <= 0:
            return
        for m_val in (self.active_m if m_values is None else m_values):
            key = (int(m_val), int(k_dim), int(n_dim), dtype, out_dtype, 0, 1)
            entry = self.unique_shapes.get(key)
            if entry is None:
                entry = {
                    "m": int(m_val),
                    "k": int(k_dim),
                    "n": int(n_dim),
                    "dtype": dtype,
                    "out_dtype": out_dtype,
                    "trans_a": 0,
                    "trans_b": 1,
                    "roles": [],
                    "tp_degrees": [],
                }
                self.unique_shapes[key] = entry
            if role not in entry["roles"]:
                entry["roles"].append(role)
            if tp not in entry["tp_degrees"]:
                entry["tp_degrees"].append(tp)

    def add_dense(
        self,
        role: str,
        tp: int,
        k_n: Tuple[int, int],
        *,
        m_values: Optional[Sequence[int]] = None,
    ) -> None:
        for dt in self.dense_dts:
            self.add(role, tp, k_n, dtype=dt, out_dtype="BF16", m_values=m_values)

    def finalize_plan(
        self,
        header: Dict[str, Any],
        tp_degrees: Sequence[int],
        bucket_profile: str,
    ) -> Dict[str, Any]:
        ordered = sorted(
            self.unique_shapes.values(),
            key=lambda x: (x["dtype"], x["out_dtype"], x["k"], x["n"], x["m"]),
        )
        return {
            **header,
            "tp_degrees": list(tp_degrees),
            "bucket_profile": bucket_profile,
            "m_buckets": list(self.active_m),
            "unique_shape_count": len(ordered),
            "estimated_cpu_bake_seconds": round(max(0.15, len(ordered) * 0.012), 2),
            "shapes": ordered,
        }


def _emit_mme_attn_shapes(
    col: _MmeShapeCollector,
    tp: int,
    hidden_size: int,
    attn: Dict[str, Any],
    *,
    kvb_bf16: bool,
) -> None:
    hq = int(attn.get("num_attention_heads", 32))
    hkv = int(attn.get("num_key_value_heads", hq))
    hd = int(attn.get("head_dim") or 128)
    idx_cfg = attn.get("sparse_indexer", {})
    hq_local = _ceildiv_aligned(hq, tp)
    if int(attn.get("kv_lora_rank", 0) or 0) > 0:
        ql = int(attn.get("q_lora_rank", 1536))
        kvl = int(attn.get("kv_lora_rank", 512))
        qkn = int(attn.get("qk_nope_head_dim", 128))
        qkr = int(attn.get("qk_rope_head_dim", 0))
        vhd = int(attn.get("v_head_dim", 128))
        if ql > 0:
            col.add("mla_q_a_proj", tp, (hidden_size, ql), dtype="BF16")
            col.add_dense("mla_q_b_proj", tp, (ql, hq_local * (qkn + qkr)))
        else:
            col.add_dense("mla_q_proj", tp, (hidden_size, hq_local * (qkn + qkr)))
        col.add("mla_kv_a_proj", tp, (hidden_size, kvl + qkr), dtype="BF16")
        if kvb_bf16:
            col.add("mla_kv_b_proj", tp, (kvl, hq_local * (qkn + vhd)), dtype="BF16")
        else:
            col.add_dense("mla_kv_b_proj", tp, (kvl, hq_local * (qkn + vhd)))
        col.add_dense("attn_o_proj", tp, (hq_local * vhd, hidden_size))
        if idx_cfg.get("enabled") and idx_cfg.get("kind") == "dsa_lightning":
            ih = int(idx_cfg.get("num_heads", 32))
            ihd = int(idx_cfg.get("head_dim", 128))
            if ql > 0:
                col.add("dsa_indexer_wq_b", tp, (ql, ih * ihd), dtype="BF16")
            col.add("dsa_indexer_wk", tp, (hidden_size, ihd), dtype="BF16")
        return

    hkv_local = _ceildiv_aligned(hkv, tp)
    q_out = hq_local * hd * (2 if attn.get("attention_output_gate") else 1)
    kv_out = hkv_local * hd
    col.add_dense("attn_qkv_fused", tp, (hidden_size, q_out + 2 * kv_out))
    col.add_dense("attn_q_proj", tp, (hidden_size, q_out))
    col.add_dense("attn_kv_proj", tp, (hidden_size, kv_out))
    col.add_dense("attn_o_proj", tp, (hq_local * hd, hidden_size))
    if idx_cfg.get("enabled") and idx_cfg.get("kind") in ("dsa_lightning", "qsa_3tensor_index_qk_proj"):
        ih = int(idx_cfg.get("num_heads", 4))
        ikh = int(idx_cfg.get("num_kv_heads", 1))
        ihd = int(idx_cfg.get("head_dim", 128))
        col.add("qsa_indexer_qk_proj", tp, (hidden_size, (ih + ikh) * ihd), dtype="BF16")


def _emit_mme_recurrent_shapes(col: _MmeShapeCollector, tp: int, hidden_size: int, rec: Dict[str, Any]) -> None:
    if not rec.get("enabled", False):
        return
    rkind = str(rec.get("kind", "KDA")).upper()
    rn_v = int(rec.get("num_heads", 64))
    rn_k = int(rec.get("num_key_heads", rn_v))
    rhd_k = int(rec.get("head_dim", 128))
    rhd_v = int(rec.get("value_head_dim", rhd_k))
    rnv_local = _ceildiv_aligned(rn_v, tp)
    rnk_local = _ceildiv_aligned(rn_k, tp)
    v_dim_local = rnv_local * rhd_v
    if rkind == "KDA":
        gate_rank = int(rec.get("gate_rank", 128))
        col.add("recurrent_q_k_v_proj", tp, (hidden_size, rnv_local * rhd_k), dtype="BF16")
        col.add("recurrent_b_proj", tp, (hidden_size, rnv_local), dtype="BF16")
        col.add("recurrent_f_a_g_a_proj", tp, (hidden_size, gate_rank), dtype="BF16")
        col.add("recurrent_f_b_g_b_proj", tp, (gate_rank, v_dim_local), dtype="BF16")
        col.add("recurrent_o_proj", tp, (v_dim_local, hidden_size), dtype="BF16")
    elif rkind == "GDN":
        qkv_n = 2 * rnk_local * rhd_k + v_dim_local
        col.add("recurrent_in_proj_qkv", tp, (hidden_size, qkv_n), dtype="BF16")
        col.add("recurrent_in_proj_z", tp, (hidden_size, v_dim_local), dtype="BF16")
        col.add("recurrent_in_proj_a_b", tp, (hidden_size, rnv_local), dtype="BF16")
        col.add("recurrent_o_proj", tp, (v_dim_local, hidden_size), dtype="BF16")
    else:
        col.add("recurrent_qkv_proj", tp, (hidden_size, 3 * rnv_local * rhd_k), dtype="BF16")
        col.add("recurrent_o_proj", tp, (v_dim_local, hidden_size), dtype="BF16")


def _emit_mme_moe_shapes(
    col: _MmeShapeCollector,
    tp: int,
    hidden_size: int,
    moe: Dict[str, Any],
    *,
    ep_mode: str,
    moe_dt: str,
    router_dt: str,
) -> Optional[Dict[str, Any]]:
    if not moe.get("enabled", False):
        return None
    n_exp = int(moe.get("n_routed_experts", 64))
    mi = int(moe.get("moe_intermediate_size", 2048))
    mi_local = mi if ep_mode == "ep_local_experts" else _ceildiv_aligned(mi, tp)
    col.add("moe_router_gate", tp, (hidden_size, n_exp), dtype=router_dt, out_dtype=router_dt)
    col.add("moe_expert_w13_gate_up", tp, (hidden_size, 2 * mi_local), dtype=moe_dt)
    if moe.get("separate_gate_up_weights", False):
        col.add("moe_expert_gate_up_separate", tp, (hidden_size, mi_local), dtype=moe_dt)
    col.add("moe_expert_w2_down", tp, (mi_local, hidden_size), dtype=moe_dt)

    moe_phase_m_buckets: Optional[Dict[str, Any]] = None
    prefill_k, decode_k = get_phase_moe_topk(moe)
    if prefill_k != decode_k:
        max_bucket = max(col.active_m)
        decode_m = sorted({
            *(int(m) for m in col.active_m if m <= 128),
            *(max(1, min(max_bucket, _ceildiv_aligned(b * decode_k, max(1, n_exp)))) for b in (1, 2, 4, 8, 16, 32, 64, 128)),
        })
        prefill_m = sorted({
            *(int(m) for m in col.active_m if m >= 64),
            *(max(1, min(max_bucket, _ceildiv_aligned(t * prefill_k, max(1, n_exp)))) for t in (64, 128, 256, 512, 1024, 2048, 4096) if t <= max_bucket),
        })
        col.add("moe_expert_w13_gate_up_prefill", tp, (hidden_size, 2 * mi_local), dtype=moe_dt, m_values=prefill_m)
        col.add("moe_expert_w2_down_prefill", tp, (mi_local, hidden_size), dtype=moe_dt, m_values=prefill_m)
        col.add("moe_expert_w13_gate_up_decode", tp, (hidden_size, 2 * mi_local), dtype=moe_dt, m_values=decode_m)
        col.add("moe_expert_w2_down_decode", tp, (mi_local, hidden_size), dtype=moe_dt, m_values=decode_m)
        moe_phase_m_buckets = {
            "num_experts_per_tok": int(moe.get("num_experts_per_tok", 8)),
            "prefill_num_experts_per_tok": prefill_k,
            "decode_num_experts_per_tok": decode_k,
            "prefill_m_buckets": prefill_m,
            "decode_m_buckets": decode_m,
        }

    if int(moe.get("n_shared_experts", 0)) > 0:
        si = int(moe.get("shared_intermediate_size", mi))
        si_local = _ceildiv_aligned(si, tp)
        col.add_dense("moe_shared_gate_up", tp, (hidden_size, 2 * si_local))
        if moe.get("separate_gate_up_weights", False):
            col.add_dense("moe_shared_gate_up_separate", tp, (hidden_size, si_local))
        col.add_dense("moe_shared_down", tp, (si_local, hidden_size))
    return moe_phase_m_buckets


def _emit_mme_aux_and_head_shapes(
    col: _MmeShapeCollector,
    tp: int,
    hidden_size: int,
    vocab_size: int,
    spec: Dict[str, Any],
) -> None:
    dims = spec["dimensions"]
    res = dims.get("residual", {})
    eng = dims.get("engram_host_prefetch", {})
    ffn = dims.get("ffn", {})
    hc_lowrank = int(res.get("hc_lowrank", 0) or 0)
    if res.get("kind") == "mHC" and hc_lowrank > 0:
        hc_mult = int(res.get("hc_mult", 4))
        hc_dim = hc_mult * hidden_size
        col.add("mhc_input_mix_down", tp, (hc_dim, hc_lowrank), dtype="BF16")
        col.add("mhc_input_mix_up", tp, (hc_lowrank, hc_dim), dtype="BF16")
        col.add("mhc_block_inject", tp, (hc_dim, hc_mult), dtype="BF16")
    if eng.get("enabled") and eng.get("ple_embed_dim"):
        ple_d = int(eng["ple_embed_dim"])
        hc_dim = int(res.get("hc_mult", 4)) * hidden_size if res.get("kind") == "mHC" else hidden_size
        col.add("ple_key_proj", tp, (ple_d, hc_dim), dtype="BF16")
        col.add("ple_value_proj", tp, (ple_d, hidden_size), dtype="BF16")
    if spec.get("layer_schedule", {}).get("ffn_dense_layers"):
        dense_inter = int(ffn.get("dense_intermediate_size", hidden_size * 3))
        di_local = _ceildiv_aligned(dense_inter, tp)
        col.add_dense("dense_ffn_gate_up", tp, (hidden_size, 2 * di_local))
        col.add_dense("dense_ffn_down", tp, (di_local, hidden_size))
    v_local = _ceildiv_aligned(vocab_size, tp)
    v_short_local = _ceildiv_aligned(min(vocab_size, SHORTLIST_VOCAB_SIZE), tp)
    col.add("lm_head_full", tp, (hidden_size, v_local), dtype="BF16")
    col.add("lm_head_shortlist_32k", tp, (hidden_size, v_short_local), dtype="BF16")


# Per-op planning assumptions from the local silicon roofline (small BF16 MME),
# barrier/ECB (TPC ring), and dispatch receipts. These are estimates, not traces.
_ENGINE_US = {"mme": 3.38, "tpc": 2.367, "scheduler": 2.55}


def _weight_bytes(elements: int, dtype: str) -> int:
    name = dtype.upper()
    if "F4" in name or "FP4" in name or "INT4" in name:
        return (elements + 1) // 2
    if "F8" in name or "FP8" in name or "INT8" in name:
        return elements
    return elements * (4 if "32" in name else 2)


def analyze_spec_roofline(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate single-card decode weight traffic and overlapped engine/dispatch floors.

    Weights are streamed once per step per distinct expert. The routing envelope
    assumes maximal spread, without retraversals. Excludes KV, activations, scales,
    host tables and communication. All counts describe one chain, not cache shapes.
    """
    arch = spec.get("architecture") or {}
    dims = spec.get("dimensions") or {}
    schedule = spec.get("layer_schedule") or {}
    h = int(arch.get("hidden_size", dims.get("hidden_size", spec.get("hidden_size", 0))))
    n = int(arch.get("num_hidden_layers", dims.get("num_layers", spec.get("num_hidden_layers", 0))))
    vocab = int(arch.get("vocab_size", dims.get("vocab_size", spec.get("vocab_size", 0))))
    if min(h, n, vocab) <= 0:
        return {"available": False, "reason": "missing layer count, hidden size or vocabulary"}
    att = dims.get("attention") or {}
    rec = dims.get("recurrent") or {}
    ffn = dims.get("ffn") or {}
    moe = ffn.get("moe") or dims.get("moe") or {}
    experts = int(moe.get("n_routed_experts") or moe.get("num_routed_experts") or 0)
    topk = int(moe.get("num_experts_per_tok") or moe.get("top_k") or 1)
    inter = int(moe.get("moe_intermediate_size") or 0)
    routed = set(schedule.get("ffn_moe_layers", range(n) if moe.get("enabled", experts > 0) else []))
    recurrent = set(schedule.get("recurrent_layers", []))
    attention = set(schedule.get("attention_layers", set(range(n)) - recurrent))
    if routed and (not 0 < topk <= experts or inter <= 0):
        return {"available": False, "reason": "incomplete routing dimensions"}
    dense_dtype = str(arch.get("weight_dtype") or arch.get("torch_dtype") or "BF16")
    expert_bytes = _weight_bytes(3 * h * inter, str(moe.get("expert_weight_dtype", "BF16")))
    shared = int(moe.get("shared_intermediate_size") or inter) * int(moe.get("n_shared_experts") or 0)
    q = int(att.get("num_attention_heads") or 1)
    kv = int(att.get("num_key_value_heads") or q)
    hd = int(att.get("head_dim") or h // q)
    rank = int(att.get("kv_lora_rank") or 0)
    if rank:
        qr = int(att.get("q_lora_rank") or 0)
        rope = int(att.get("qk_rope_head_dim") or 0)
        nope = int(att.get("qk_nope_head_dim") or hd)
        val = int(att.get("v_head_dim") or hd)
        att_params = (h * qr + (qr or h) * q * (nope + rope) + h * (rank + rope)
                      + rank * q * (nope + val) + h * q * val)
    else:
        att_params = h * hd * ((2 + int(bool(att.get("attention_output_gate")))) * q + 2 * kv)
    vh = int(rec.get("num_heads") or q)
    kh = int(rec.get("num_key_heads") or vh)
    kd = int(rec.get("head_dim") or hd)
    vd = int(rec.get("value_head_dim") or kd)
    rec_params = h * (2 * kh * kd + 3 * vh * vd + 2 * vh)
    residual = dims.get("residual") or {}
    mult = int(residual.get("hc_mult") or 1)
    low = int(residual.get("hc_lowrank") or 0)
    hc = h * mult * (2 * low + mult) if low else 0
    ple = dims.get("engram_host_prefetch") or {}
    ple_layers = set(ple.get("layers", [])) if ple.get("enabled") else set()
    dense_bytes = []
    # Count fused projection, state, normalization, routing and readout operations.
    mme, tpc = 1 + (2 if hc else 0), 3
    for layer in range(n):
        params = 2 * hc
        mme += 6 if hc else 0
        tpc += 4 if hc else 2
        if layer in attention:
            params += att_params
            mme += (4 + int(bool(qr))) if rank else 4
            tpc += 7
        if layer in recurrent:
            params += rec_params
            mme += 3
            tpc += 1
        if layer in ple_layers:
            params += int(ple.get("ple_embed_dim") or h) * h * (mult + 1)
            mme += 2
            tpc += 4
        router = 0
        if layer in routed:
            params += 3 * h * shared
            router = _weight_bytes(h * experts, str(moe.get("router_dtype", "FP32")))
            mme += 1 + (2 if shared else 0)
            tpc += 5 + int(bool(shared))
        else:
            params += 3 * h * int(ffn.get("dense_intermediate_size") or dims.get("intermediate_size")
                                  or spec.get("intermediate_size") or 0)
            mme += 2
            tpc += 1
        dense_bytes.append(_weight_bytes(params, dense_dtype) + router)

    head = _weight_bytes(h * vocab, str(arch.get("lm_head_dtype") or dense_dtype))
    fixed = sum(dense_bytes) + head + _weight_bytes(2 * h * mult * low, dense_dtype)
    # Independent maximum for a fused graph. Keep this separate from the estimated
    # launch count so adding dispatches cannot increase its own allowance.
    budget = 8 + 16 * n + 8 * len(routed) + (10 * n if hc else 0) + 6 * len(ple_layers)
    batches = {}
    for batch in (1, 8, 24):
        routes = batch * topk if routed else 0
        unique = min(routes, experts)
        rows = routes / unique if unique else 0.0
        grouped = rows >= 2
        # Grouped GEMMs replace the two routed matrix-vector kernels.
        moved = 2 * len(routed) if grouped else 0
        m, t = mme + moved, tpc - moved
        total = fixed + batch * _weight_bytes(h, dense_dtype) + len(routed) * unique * expert_bytes
        engine_us = max(m * _ENGINE_US["mme"], t * _ENGINE_US["tpc"])
        scheduler_us = (m + t) * _ENGINE_US["scheduler"]
        batches[str(batch)] = {
            "bytes_per_step": total, "floor_a_us": total / 2_450_000,
            "engine_us": engine_us, "scheduler_us": scheduler_us,
            "floor_b_us": max(engine_us, scheduler_us), "mme_ops": m, "tpc_ops": t,
            "distinct_experts_per_layer": unique, "rows_per_expert": rows,
            "moe_regime": ("grouped_mme" if grouped else "tpc_mac") if routed else "dense",
        }
    result = {
        "available": True, "bandwidth_tb_s": 2.45, "op_us": dict(_ENGINE_US),
        "scope": "single-card weight payload, maximal routing spread, overlapping engines and scheduler",
        "dense_bytes_per_layer": dense_bytes, "bytes_per_routed_expert": expert_bytes if routed else 0,
        "lm_head_bytes": head, "batches": batches, "estimated_launch_count": mme + tpc,
        "launch_count_budget": budget,
    }
    check_launch_budget(result, mme + tpc)
    return result


def check_launch_budget(roof: Dict[str, Any], count: int) -> None:
    if not roof["available"] or type(count) is not int or count <= 0:
        raise ValueError("launch gate requires a complete spec and positive integer count")
    if count > roof["launch_count_budget"]:
        raise ValueError(f"launch count {count} exceeds budget {roof['launch_count_budget']}")


def _print_roofline(roof: Dict[str, Any]) -> None:
    if not roof["available"]:
        print(f"  Roofline unavailable ({roof['reason']})")
        return
    dense = roof["dense_bytes_per_layer"]
    print(f"  Roofline estimate at 2.45 TB/s | dense {min(dense)}..{max(dense)} B/layer | "
          f"expert {roof['bytes_per_routed_expert']} B | "
          f"launches {roof['estimated_launch_count']}/{roof['launch_count_budget']}")
    for batch, row in roof["batches"].items():
        print(f"    B={batch} {row['bytes_per_step']} B/step | Floor A {row['floor_a_us']:.2f} us | "
              f"Floor B {row['floor_b_us']:.2f} us | {row['moe_regime']}")


def build_mme_plan(
    spec: Dict[str, Any],
    tp_list: Sequence[int],
    m_buckets: Optional[Sequence[int]] = None,
    exact_18_buckets: bool = False,
    p7_buckets: bool = False,
) -> Dict[str, Any]:
    """Enumerate every unique Gaudi 2 MME GEMM shape across requested TP degrees (P1-25 accurate)."""
    arch = spec["architecture"]
    dims = spec["dimensions"]
    H = int(arch["hidden_size"])
    V = int(arch["vocab_size"])
    bucket_profile, active_m = _resolve_mme_m_buckets(m_buckets, exact_18_buckets, p7_buckets)

    attn = dims.get("attention", {})
    rec = dims.get("recurrent", {})
    moe = dims.get("ffn", {}).get("moe", {})
    hf_quant = str(spec.get("hf_reference", {}).get("quantization", "")).lower()
    sharding_cfg = spec.get("sharding", {}) or {}
    ep_mode = str(sharding_cfg.get("ep_mode", "none"))
    tdn = (sharding_cfg.get("rules") or {}).get("tensor_dtype_notes") or {}
    kvb_bf16 = (
        str(attn.get("kv_b_proj_dtype", "")).upper() == "BF16"
        or (bool(rec.get("enabled", False)) and str(rec.get("kind", "")).upper() == "KDA")
        or any(
            "bf16" in str(dk).lower() and "kv_b_proj" in [str(x) for x in (vals or [])]
            for dk, vals in tdn.items()
        )
    )
    col = _MmeShapeCollector(active_m, _resolve_mme_dense_dtypes(hf_quant))
    moe_dt = "FP8_143" if "F8" in str(moe.get("expert_weight_dtype", "BF16")) else "BF16"
    router_dt = "FP32" if str(moe.get("router_dtype", "FP32")).upper() == "FP32" else "BF16"

    moe_phase_m_buckets: Optional[Dict[str, Any]] = None
    for tp in tp_list:
        if tp not in (1, 2, 4, 8):
            raise ValueError(f"Unsupported TP degree {tp}; must be in {{1, 2, 4, 8}}")
        _emit_mme_attn_shapes(col, tp, H, attn, kvb_bf16=kvb_bf16)
        _emit_mme_recurrent_shapes(col, tp, H, rec)
        phase_b = _emit_mme_moe_shapes(col, tp, H, moe, ep_mode=ep_mode, moe_dt=moe_dt, router_dt=router_dt)
        if phase_b is not None:
            moe_phase_m_buckets = phase_b
        _emit_mme_aux_and_head_shapes(col, tp, H, V, spec)

    result = col.finalize_plan({"model_id": spec["model_id"], "family": spec["family"]}, tp_list, bucket_profile)
    result["roofline"] = analyze_spec_roofline(spec)
    if moe_phase_m_buckets is not None:
        result["moe_phase_m_buckets"] = moe_phase_m_buckets
    return result


def _write_json_lf(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(data, indent=2) + "\n")


def _load_bake_source_spec(src: Path) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """Load a ModelSpec from an HF directory, config.json, or prebuilt spec JSON."""
    if src.is_dir():
        cfg_path = src / "config.json"
        if not cfg_path.is_file():
            return (None, False, f"config.json not found in {src}")
        root_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        idx_path = src / "model.safetensors.index.json"
        widx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else None
        spec, _ = build_model_spec(str(src), root_cfg, widx)
        return (spec, True, None)
    if src.is_file():
        doc = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return (None, False, f"Expected JSON object in {src}")
        if {"schema_version", "dimensions", "primitives"}.issubset(doc.keys()):
            return (doc, False, None)
        idx_path = src.parent / "model.safetensors.index.json"
        widx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else None
        spec, _ = build_model_spec(str(src.parent), doc, widx)
        return (spec, True, None)
    return (None, False, f"Source path not found: {src}")


_ALLOWED_DUMP_MME_NAMES: FrozenSet[str] = frozenset({"banz_dump_mme", "banz_dump_mme.exe"})
_SAFE_CLI_PATH_RE = re.compile(r"^[^\x00-\x1f\x7f]+$")


def _exec_validated_dump_mme(
    dump_mme_bin: Path,
    shapes_path: Path,
    eff_tp: int,
    target_bzf1: Path,
) -> Tuple[int, Optional[str]]:
    """Validate binary name & paths against allowlist, then run banz_dump_mme without a shell."""
    if not dump_mme_bin.is_file():
        return (
            2,
            f"banz_dump_mme binary not found at {dump_mme_bin}; "
            "pass --dry-run on CPU-only hosts or --dump-mme-bin <path> where Synapse is built.",
        )
    exe = dump_mme_bin.resolve()
    if exe.name not in _ALLOWED_DUMP_MME_NAMES:
        return (2, f"Refusing unallowlisted banz_dump_mme executable name: {exe.name!r}")
    tp_arg = {1: "1", 2: "2", 4: "4", 8: "8"}.get(int(eff_tp))
    if tp_arg is None:
        return (2, f"Unsupported TP degree {eff_tp}")
    shapes_str = str(shapes_path.resolve())
    out_str = str(target_bzf1.resolve())
    if not (_SAFE_CLI_PATH_RE.fullmatch(shapes_str) and _SAFE_CLI_PATH_RE.fullmatch(out_str)):
        return (2, "Refusing control characters in bake-mme file paths")
    target_bzf1.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [os.fspath(exe), "--shapes-json", shapes_str, "--tp", tp_arg, "--out", out_str],
        shell=False,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    rc = int(proc.returncode)
    return (rc, f"banz_dump_mme exited with code {rc}" if rc != 0 else None)


def run_bake_mme(
    source: Path,
    tp: Optional[int],
    out_dir: Path,
    dump_mme_bin: Path,
    *,
    out_bzf1: Optional[Path] = None,
    dry_run: bool = False,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> Tuple[int, Dict[str, Any]]:
    """Run inspect (if needed) -> mme-plan --p7 -> shapes JSON -> optional banz_dump_mme bake."""
    src = source.resolve()
    spec, from_hf, load_err = _load_bake_source_spec(src)
    if load_err is not None or spec is None:
        return (2, {"error": load_err or "Invalid source", "dry_run": dry_run, "executed": False})

    errs = validate_spec_against_schema(spec, schema_path=schema_path)
    if errs:
        return (1, {"error": "; ".join(errs), "schema_errors": errs, "dry_run": dry_run, "executed": False})

    eff_tp = int(tp) if tp is not None else int(spec.get("sharding", {}).get("default_tp", 4))
    if eff_tp not in (1, 2, 4, 8):
        return (2, {"error": f"Unsupported TP degree {eff_tp}", "dry_run": dry_run, "executed": False})

    slug = _slugify_model_id(str(spec.get("model_id", "forged_model")))
    plan = build_mme_plan(spec, [eff_tp], p7_buckets=True)
    out_root = out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    spec_out: Optional[Path] = (out_root / f"{slug}_spec.json") if from_hf else None
    if spec_out is not None:
        _write_json_lf(spec_out, spec)
    shapes_path = out_root / f"{slug}_mme_tp{eff_tp}_shapes.json"
    _write_json_lf(shapes_path, plan)

    hint_name = f"{slug}_mme_tp{eff_tp}_p7.bzf1"
    target_bzf1 = out_bzf1.resolve() if out_bzf1 is not None else (out_root / hint_name)
    cmd = [str(dump_mme_bin), "--shapes-json", str(shapes_path), "--tp", str(eff_tp), "--out", str(target_bzf1)]
    payload: Dict[str, Any] = {
        "model_id": spec["model_id"],
        "slug": slug,
        "tp": eff_tp,
        "roofline": plan["roofline"],
        "bucket_profile": "p7",
        "unique_shape_count": plan["unique_shape_count"],
        "estimated_cpu_bake_seconds": plan["estimated_cpu_bake_seconds"],
        "spec_json": str(spec_out) if spec_out is not None else str(src),
        "shapes_json": str(shapes_path),
        "out_bzf1": str(target_bzf1),
        "mme_plan_hint_filename": hint_name,
        "dump_mme_bin": str(dump_mme_bin),
        "command": cmd,
        "dry_run": bool(dry_run),
        "executed": False,
        "returncode": 0,
        "schema_errors": [],
    }
    if "moe_phase_m_buckets" in plan:
        payload["moe_phase_m_buckets"] = plan["moe_phase_m_buckets"]
    if dry_run:
        return (0, payload)

    rc, exec_err = _exec_validated_dump_mme(dump_mme_bin, shapes_path, eff_tp, target_bzf1)
    payload["returncode"] = rc
    payload["executed"] = dump_mme_bin.is_file() and dump_mme_bin.resolve().name in _ALLOWED_DUMP_MME_NAMES
    if exec_err is not None:
        payload["error"] = exec_err
    return (rc, payload)


def _bnzw_dtype_to_mme(dt: str) -> Optional[str]:
    u = dt.upper()
    if u in ("F8_E4M3", "F8_E4M3FNUZ"):
        return "FP8_143"
    if u == "F8_E5M2":
        return "FP8_152"
    if u == "BF16":
        return "BF16"
    if u == "F16":
        return "FP16"
    if u == "F32":
        return "FP32"
    return None


def _role_from_tensor_name(name: str) -> str:
    s = _LAYERS_NUM_RE.sub(".layers.L.", name)
    s = _EXPERTS_NUM_RE.sub(".experts.E.", s)
    s = s.removesuffix(".weight")
    for pfx in ("model.language_model.", "language_model.model.", "model."):
        if s.startswith(pfx):
            s = s[len(pfx):]
    return _NON_IDENT_RE.sub("_", s).strip("_") or "gemm"


def _read_bnzw_rank0_toc(manifest_path: Path) -> Tuple[Dict[str, Any], Path, int, Dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ranks = manifest.get("ranks") or []
    if not ranks:
        raise ValueError(f"{manifest_path}: manifest contains no rank entries")
    rank0_file = manifest_path.parent / str(ranks[0]["file"])
    if not rank0_file.is_file():
        raise FileNotFoundError(f"Rank shard missing: {rank0_file}")
    with rank0_file.open("rb") as f:
        hdr_raw = f.read(64)
        if len(hdr_raw) != 64:
            raise ValueError(f"{rank0_file}: truncated .bnzw header")
        magic, _ver, _flags, _rank, ws, _align, _tcnt, toc_off, toc_len, _doff, _dbytes = struct.unpack(
            "<8sIIIIIIQQQQ", hdr_raw
        )
        if magic != b"BNZW0001":
            raise ValueError(f"{rank0_file}: bad magic {magic!r}")
        f.seek(toc_off)
        toc = json.loads(f.read(toc_len).decode("utf-8"))
    return (manifest, rank0_file, ws, toc)


def _extract_bnzw_tensor_kn(shape: Sequence[int], low_name: str) -> Optional[Tuple[int, int]]:
    if len(shape) == 2:
        return (shape[1], shape[0])
    if len(shape) == 3 and "expert" in low_name:
        return (shape[2], shape[1])
    return None


def build_mme_plan_from_bnzw_manifest(
    manifest_path: Path,
    m_buckets: Optional[Sequence[int]] = None,
    exact_18_buckets: bool = False,
    p7_buckets: bool = False,
) -> Dict[str, Any]:
    """Derive exact post-sharding `(K, N, dtype)` MME shapes directly from a packed `.bnzw` TOC."""
    manifest, rank0_file, ws, toc = _read_bnzw_rank0_toc(manifest_path)
    bucket_profile, active_m = _resolve_mme_m_buckets(m_buckets, exact_18_buckets, p7_buckets)
    tp = int(manifest.get("world_size", ws))
    col = _MmeShapeCollector(active_m)

    skip_tokens = ("embed_tokens", "scale_inv", "weight_scale", "conv1d", "visual.", "vision_tower.")
    shortlist_n = _ceildiv_aligned(SHORTLIST_VOCAB_SIZE, tp)
    for t in toc.get("tensors", []):
        name = str(t.get("name", ""))
        low = name.lower()
        if any(st in low for st in skip_tokens):
            continue
        k_n = _extract_bnzw_tensor_kn([int(x) for x in t.get("shape", [])], low)
        mme_dt = _bnzw_dtype_to_mme(str(t.get("dtype", "")))
        if k_n is None or mme_dt is None:
            continue
        out_dt = "FP32" if (mme_dt == "FP32" and "mlp.gate" in low) else "BF16"
        col.add(_role_from_tensor_name(name), tp, k_n, dtype=mme_dt, out_dtype=out_dt)
        if "lm_head" in low and k_n[1] > shortlist_n:
            col.add("lm_head_shortlist_32k", tp, (k_n[0], shortlist_n), dtype=mme_dt, out_dtype="BF16")

    header = {
        "model_id": str(manifest.get("model_id", rank0_file.parent.name)),
        "family": "from_bnzw_manifest",
        "source_manifest": str(manifest_path),
        "roofline": analyze_spec_roofline(manifest.get("spec") or manifest)
                    if isinstance(manifest.get("spec", manifest), dict)
                    else {"available": False, "reason": "manifest has no embedded spec"},
    }
    return col.finalize_plan(header, [tp], bucket_profile)


# ---------------------------------------------------------------------------
# Subcommand 3: 3-Tier Turbo Test Plan (`turbo-plan`)
# ---------------------------------------------------------------------------

def _pick_representative_2_layers(spec: Dict[str, Any]) -> Tuple[List[int], List[str]]:
    """Select 2 representative layer indices spanning distinct token-mixer + FFN archetypes."""
    n_layers = int(spec["architecture"]["num_hidden_layers"])
    sched = spec.get("layer_schedule", {})
    attn_set = set(sched.get("attention_layers", []))
    rec_set = set(sched.get("recurrent_layers", []))
    sparse_set = set(sched.get("sparse_attention_layers", []))
    sliding_set = set(sched.get("sliding_attention_layers", []))
    moe_set = set(sched.get("ffn_moe_layers", []))
    engram_set = set(sched.get("engram_layers", []))

    def _signature(i: int) -> str:
        tm = "Recurrent" if i in rec_set else (
            "SparseAttn" if i in sparse_set else (
                "SlidingAttn" if i in sliding_set else ("Attn" if i in attn_set else "Other")
            )
        )
        ffn_t = "MoE" if i in moe_set else "Dense"
        eng = "+Engram" if i in engram_set else ""
        return f"{tm}+{ffn_t}{eng}"

    archetypes: Dict[str, int] = {}
    for i in range(n_layers):
        sig = _signature(i)
        if sig not in archetypes:
            archetypes[sig] = i

    if len(archetypes) >= 2:
        # Prefer the first archetype (typically L0) plus the heaviest/most common MoE/Attn archetype
        chosen_sigs = list(archetypes.keys())
        first_idx = archetypes[chosen_sigs[0]]
        # Prefer an MoE + SparseAttn/Attn archetype for the second slot if available
        second_sig = next(
            (s for s in chosen_sigs[1:] if "MoE" in s and "Attn" in s),
            chosen_sigs[1],
        )
        second_idx = archetypes[second_sig]
        return [first_idx, second_idx], [f"L{first_idx} ({chosen_sigs[0]})", f"L{second_idx} ({second_sig})"]

    idx1 = min(1, n_layers - 1)
    return [0, idx1], [f"L0 ({_signature(0)})", f"L{idx1} ({_signature(idx1)})"]


def _extract_tier2_shards(
    weight_index: Optional[Dict[str, Any]],
    layers_to_load: Sequence[int] = (0, 1),
) -> Dict[str, Any]:
    """Identify exact safetensors shard filenames needed for embed + layers 0..1 + norm + lm_head."""
    if not weight_index or not isinstance(weight_index.get("weight_map"), dict):
        return {
            "index_available": False,
            "layers_loaded": list(layers_to_load),
            "required_shards": [],
            "total_shards": 0,
            "note": "No model.safetensors.index.json found; pass --hf-dir (or --ssh) pointing to HF checkpoint.",
        }

    wmap: Dict[str, str] = weight_index["weight_map"]
    all_shards = sorted(set(wmap.values()))
    layer_pat = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    target_set = set(layers_to_load)

    req_shards: Set[str] = set()
    matched_tensors: Dict[str, int] = {"embed_and_head": 0}
    for lidx in layers_to_load:
        matched_tensors[f"layer_{lidx}"] = 0

    for tensor_name, shard in wmap.items():
        # Skip vision tower weights for text-backbone parity
        if any(vp in tensor_name for vp in ("visual.", "vision_tower.", "vision_model.")):
            continue
        m = layer_pat.search(tensor_name)
        if m:
            lidx = int(m.group(1))
            if lidx in target_set:
                req_shards.add(shard)
                matched_tensors[f"layer_{lidx}"] += 1
        elif any(tok in tensor_name for tok in ("embed_tokens", "lm_head", ".norm.weight", "model.norm.")):
            req_shards.add(shard)
            matched_tensors["embed_and_head"] += 1

    sorted_req = sorted(req_shards)
    total_size = int((weight_index.get("metadata") or {}).get("total_size", 0))
    est_subset_gib = (
        round((total_size / (1024.0 ** 3)) * (len(sorted_req) / max(1, len(all_shards))), 2)
        if total_size > 0 and all_shards
        else None
    )

    return {
        "index_available": True,
        "layers_loaded": list(layers_to_load),
        "required_shards": sorted_req,
        "required_shard_count": len(sorted_req),
        "total_shards": len(all_shards),
        "shard_reduction_ratio": round(len(all_shards) / max(1, len(sorted_req)), 2),
        "estimated_subset_gib": est_subset_gib,
        "matched_tensor_counts": matched_tensors,
    }


def build_turbo_plan(
    spec: Dict[str, Any],
    tp: int = 4,
    weight_index: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate the 3-Tier Turbo Test Plan for rapid bring-up and iteration."""
    arch = spec["architecture"]
    dims = spec["dimensions"]
    n_layers = int(arch["num_hidden_layers"])
    H = int(arch["hidden_size"])
    V = int(arch["vocab_size"])

    rep_layers, rep_labels = forge_layouts.representative_layers(spec) or _pick_representative_2_layers(spec)

    # Estimate 2-layer synthetic HBM footprint per rank (weights + KV + activation scratch)
    sched = spec.get("layer_schedule", {})
    n_attn = max(1, len(sched.get("attention_layers", [])))
    n_rec = len(sched.get("recurrent_layers", []))
    n_dense = len(sched.get("ffn_dense_layers", []))
    n_moe = len(sched.get("ffn_moe_layers", []))

    full_wt_bytes = _estimate_model_weight_bytes_from_dims(
        H, V, dims, (n_attn, n_rec, n_dense, n_moe), weight_index=weight_index,
    )
    # Estimate Tier 1 synthetic 2-layer HBM footprint from the ACTUAL 2 chosen representative layers
    moe_set = set(sched.get("ffn_moe_layers", []))
    rep_dense_cnt = sum(1 for idx in rep_layers if idx not in moe_set)
    rep_moe_cnt = sum(1 for idx in rep_layers if idx in moe_set)
    rep_attn_cnt = sum(1 for idx in rep_layers if idx in set(sched.get("attention_layers", [])))
    rep_rec_cnt = sum(1 for idx in rep_layers if idx in set(sched.get("recurrent_layers", [])))

    rep_2l_wt_bytes = _estimate_model_weight_bytes_from_dims(
        H, min(V, SHORTLIST_VOCAB_SIZE), dims,
        (rep_attn_cnt, rep_rec_cnt, rep_dense_cnt, rep_moe_cnt),
        weight_index=None,
    )
    tier1_weights_per_rank_bytes = rep_2l_wt_bytes / tp
    tier1_kv_scratch_bytes = 256 * 1024 * 1024  # 256 MiB KV + activations for 2L
    tier1_total_gib_per_rank = round((tier1_weights_per_rank_bytes + tier1_kv_scratch_bytes) / (1024.0 ** 3), 2)

    extrap_mult = round(n_layers / 2.0, 3)

    tier2 = forge_layouts.tier2_shards(spec, weight_index) or _extract_tier2_shards(weight_index, layers_to_load=(0, 1))

    tier3_checklist = [
        "1. Keep `rank{r}.bnzw` weight arena pinned in HBM (zero re-stream across code/kernel iterations).",
        "2. Recompile modified TPC-C `.c` -> `.o` via CPU-only `tpc-clang -march=gaudi2 -O2` (<0.8s per kernel).",
        "3. Refresh `.bzf1` MME cache offline via `banz_dump_mme` only if GEMM shapes changed (<2.0s CPU-only).",
        "4. Hot-swap TPC ELF bytes into SRAM/HBM code arena and rebuild Direct-SCAL Host-ECB packet ring (<200ms).",
        f"5. Re-run deterministic greedy token parity + p50/p99 decode latency check on {forge_layouts.tier3_target(spec, tp) or 'Node A (modules 4,5,6,7)'}.",
    ]

    return {
        "model_id": spec["model_id"],
        "family": spec["family"],
        "tp": tp,
        "num_hidden_layers": n_layers,
        "roofline": analyze_spec_roofline(spec),
        "tier1_synthetic_2layer": {
            "representative_layers": rep_layers,
            "representative_labels": rep_labels,
            "estimated_hbm_per_rank_gib": tier1_total_gib_per_rank,
            "full_model_hbm_per_rank_gib": forge_layouts.rank_gib(spec, tp) or round((full_wt_bytes / tp) / (1024.0 ** 3), 2),
            "extrapolation_multiplier": extrap_mult,
            "extrapolation_formula": f"full_step_ms ~= (two_layer_step_ms * {extrap_mult:.3f}) + embed_lmhead_ms",
        },
        "tier2_real_weight_parity_l0_l1": tier2,
        "tier3_resident_hot_reload_checklist": tier3_checklist,
    }


# ---------------------------------------------------------------------------
# Subcommand 4: Day-1 Checkpoint Auto-Oracle (`oracle`, pure stdlib)
# ---------------------------------------------------------------------------

_ORACLE_OCP_EXP15_FINITE_BYTES: Tuple[int, ...] = (
    0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E,
    0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE,
)
_ORACLE_DTYPE_BYTES: Dict[str, int] = {
    "F64": 8, "I64": 8, "U64": 8,
    "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F8_E4M3": 1, "F8_E4M3FNUZ": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
}
_ORACLE_HOST_PATS: Tuple[str, ...] = (
    "ple.ple_embedding.", "ngram_embedding.", "engram.tables.", "engram_table", "engram.embed",
)
_ORACLE_VISION_PATS: Tuple[str, ...] = (
    "visual.", "vision_tower.", "vision_model.", "mm_projector.",
)
_ORACLE_SCALE_SFX: Tuple[str, ...] = (
    ".weight_scale_inv", ".weight_scale", ".scale_inv", "_scale_inv",
)
_ORACLE_DENSE_NEVER: Tuple[str, ...] = (
    "layernorm", ".norm", "norm.", "q_norm", "k_norm", "o_norm", "hc_norm",
    ".bias", "a_log", "dt_bias", "conv1d", "embed_tokens", "embedding",
    "in_proj_a", "in_proj_b", "block_inject_weight", "shared_expert_gate",
    "indexer.", "visual.", "vision_tower.", "vision_model.", "mm_projector.",
    "fc_embedding", "fc_hidden", "routing_bias", "e_score_correction_bias",
)
_ORACLE_FUSABLE_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    (".gate_proj.weight", ".up_proj.weight", "gate_up"),
    (".k_proj.weight", ".v_proj.weight", "kv"),
    (".in_proj_a.weight", ".in_proj_b.weight", "gdn_ab"),
    (".in_proj_qkv.weight", ".in_proj_z.weight", "gdn_qkvz"),
    (".f_a_proj.weight", ".g_a_proj.weight", "kda_fga"),
    (".f_b_proj.weight", ".g_b_proj.weight", "kda_fgb"),
)
_ORACLE_NORM_RE = re.compile(r"norm[^.]*\.weight$", re.IGNORECASE)
_ORACLE_MLP_ROUTER_RE = re.compile(r"(?:^|\.)mlp\.gate(?:\.weight|\.bias|\.e_score|$)")
_ORACLE_EXP_ID_RE = re.compile(r"\.experts\.(\d+)\.")
_ORACLE_NAT_RE = re.compile(r"(\d+)")


def _oracle_nat_key(name: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok for tok in _ORACLE_NAT_RE.split(name)]


def _oracle_read_st_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with path.open("rb") as f:
        hb = f.read(8)
        if len(hb) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hlen = struct.unpack("<Q", hb)[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        return hdr, 8 + hlen


def _oracle_decode_floats(raw: bytes, dtype: str) -> List[float]:
    u = dtype.upper()
    if u == "F32":
        n = len(raw) // 4
        return list(struct.unpack_from(f"<{n}f", raw))
    if u == "BF16":
        n = len(raw) // 2
        u16 = struct.unpack_from(f"<{n}H", raw)
        packed = struct.pack(f"<{n}I", *(v << 16 for v in u16))
        return list(struct.unpack(f"<{n}f", packed))
    if u == "F16":
        n = len(raw) // 2
        return list(struct.unpack_from(f"<{n}e", raw))
    if u == "F64":
        n = len(raw) // 8
        return list(struct.unpack_from(f"<{n}d", raw))
    return []


def _oracle_is_dense_bf16_gemm(name: str, dtype: str, shape: Sequence[int], existing_scales: Set[str]) -> str:
    """Return `'dense'`, `'lm_head'`, or `''` matching `banz_pack.py --quant-dense-fp8`."""
    if dtype != "BF16" or len(shape) != 2 or shape[0] < 64 or shape[1] < 64:
        return ""
    low = name.lower()
    if any(low.endswith(s) for s in _ORACLE_SCALE_SFX):
        return ""
    if f"{name}_scale_inv" in existing_scales or f"{name}.weight_scale_inv" in existing_scales:
        return ""
    if _ORACLE_MLP_ROUTER_RE.search(low) or any(tok in low for tok in _ORACLE_DENSE_NEVER):
        return ""
    if ".experts." in low and "shared_expert" not in low:
        return ""
    if low == "lm_head.weight" or low.endswith(".lm_head.weight"):
        return "lm_head"
    if (
        _IN_PROJ_RE.search(low)
        or _OUT_QKV_PROJ_RE.search(low)
        or "shared_expert." in low
        or "shared_experts." in low
        or "input_mix_weight_" in low
    ):
        return "dense"
    return ""


def _oracle_classify_norm_mean(mean: float) -> str:
    if abs(mean) < 0.40 and abs(mean) < abs(mean - 1.0):
        return "gemma_1p"
    if abs(mean - 1.0) <= 0.60:
        return "plain_rmsnorm"
    return "shifted_other"


def _oracle_pattern_key(name: str) -> str:
    s = _LAYERS_NUM_RE.sub(".layers.L.", name)
    s = _BLOCKS_NUM_RE.sub(".blocks.B.", s)
    s = _EXPERTS_NUM_RE.sub(".experts.E.", s)
    return s


def _oracle_load_tensors(hf_dir: Path) -> Tuple[List[Path], List[Dict[str, Any]]]:
    shards = sorted(hf_dir.glob("*.safetensors"), key=lambda p: _oracle_nat_key(p.name))
    if not shards:
        raise FileNotFoundError(f"No *.safetensors files found in {hf_dir}")
    tensors: List[Dict[str, Any]] = []
    for sh in shards:
        hdr, data_base = _oracle_read_st_header(sh)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            tensors.append({
                "name": name,
                "file": sh,
                "src_offset": data_base + int(off0),
                "nbytes": int(off1) - int(off0),
                "dtype": str(meta["dtype"]),
                "shape": [int(x) for x in meta["shape"]],
            })
    tensors.sort(key=lambda t: _oracle_nat_key(t["name"]))
    return (shards, tensors)


def _oracle_account_bytes(
    tensors: Sequence[Dict[str, Any]],
    existing_scales: Set[str],
    text_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    counts: Dict[str, int] = {
        "total": 0, "host_ram": 0, "vision": 0, "mtp": 0, "hbm_text": 0,
        "embed": 0, "lm_head": 0, "routed_moe": 0, "dense_backbone": 0,
        "bf16_dense": 0, "bf16_lm_head": 0,
    }
    bf16_dense_by_role: Dict[str, Dict[str, Any]] = {}
    dtype_counts: Dict[str, int] = {}
    dtype_bytes_map: Dict[str, int] = {}
    observed_expert_ids: Set[int] = set()

    for t in tensors:
        nm, low, nb, dt = t["name"], t["name"].lower(), t["nbytes"], t["dtype"]
        counts["total"] += nb
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
        dtype_bytes_map[dt] = dtype_bytes_map.get(dt, 0) + nb
        _oracle_accumulate_one_tensor(t, nm, low, existing_scales, counts=counts, bf16_dense_by_role=bf16_dense_by_role, observed_expert_ids=observed_expert_ids)

    n_experts = int(
        text_cfg.get("n_routed_experts")
        or text_cfg.get("num_local_experts")
        or text_cfg.get("num_experts")
        or len(observed_expert_ids)
        or 0
    )
    topk = int(text_cfg.get("num_experts_per_tok") or (8 if n_experts >= 8 else max(1, n_experts)))
    active_moe = int(round(counts["routed_moe"] * (topk / n_experts))) if n_experts > 0 else 0
    active_excl_lm = counts["dense_backbone"] + active_moe
    active_incl_lm = active_excl_lm + counts["lm_head"]
    scale_overhead = int(round(counts["bf16_dense"] / 2.0 * (4.0 / (128 * 128))))
    est_dense_fp8_saved = max(0, (counts["bf16_dense"] // 2) - scale_overhead)
    return {
        "counts": counts,
        "bf16_dense_by_role": bf16_dense_by_role,
        "dtype_counts": dtype_counts,
        "dtype_bytes_map": dtype_bytes_map,
        "n_experts": n_experts,
        "topk": topk,
        "active_excl_lm": active_excl_lm,
        "active_incl_lm": active_incl_lm,
        "est_dense_fp8_saved": est_dense_fp8_saved,
    }


def _oracle_accumulate_one_tensor(
    t: Dict[str, Any],
    nm: str,
    low: str,
    existing_scales: Set[str],
    *,
    counts: Dict[str, int],
    bf16_dense_by_role: Dict[str, Dict[str, Any]],
    observed_expert_ids: Set[int],
) -> None:
    nb, dt = t["nbytes"], t["dtype"]
    if any(p in low for p in _ORACLE_HOST_PATS):
        counts["host_ram"] += nb
        return
    if any(p in low for p in _ORACLE_VISION_PATS):
        counts["vision"] += nb
        return
    counts["hbm_text"] += nb
    if low.startswith("mtp.") or ".mtp." in low:
        counts["mtp"] += nb
        return
    if "embed_tokens" in low:
        counts["embed"] += nb
        return
    if low == "lm_head.weight" or low.endswith(".lm_head.weight"):
        counts["lm_head"] += nb
        if _oracle_is_dense_bf16_gemm(nm, dt, t["shape"], existing_scales) == "lm_head":
            counts["bf16_lm_head"] += nb
        return
    em = _ORACLE_EXP_ID_RE.search(low)
    is_routed = (em is not None or (".experts." in low and len(t["shape"]) == 3)) and "shared_expert" not in low
    if is_routed:
        counts["routed_moe"] += nb
        if em is not None:
            observed_expert_ids.add(int(em.group(1)))
        return
    counts["dense_backbone"] += nb
    if _oracle_is_dense_bf16_gemm(nm, dt, t["shape"], existing_scales) == "dense":
        counts["bf16_dense"] += nb
        rec = bf16_dense_by_role.setdefault(_oracle_pattern_key(nm), {"count": 0, "bytes": 0, "shape": t["shape"]})
        rec["count"] += 1
        rec["bytes"] += nb


def _oracle_get_open_file(open_files: Dict[Path, Any], path: Path) -> Any:
    fh = open_files.get(path)
    if fh is None:
        fh = path.open("rb")
        open_files[path] = fh
    return fh


def _oracle_sample_norms(
    tensors: Sequence[Dict[str, Any]],
    open_files: Dict[Path, Any],
    *,
    max_norm_tensors: int,
    norm_sample_elems: int,
    include_vision: bool,
) -> Dict[str, Any]:
    candidates = [
        t for t in tensors
        if _ORACLE_NORM_RE.search(t["name"])
        and len(t["shape"]) == 1
        and t["dtype"] in ("BF16", "F32", "F16", "F64")
        and (include_vision or not any(p in t["name"].lower() for p in _ORACLE_VISION_PATS))
    ]
    if max_norm_tensors > 0 and len(candidates) > max_norm_tensors:
        step = len(candidates) / max_norm_tensors
        sample_list = [candidates[int(i * step)] for i in range(max_norm_tensors)]
    else:
        sample_list = candidates

    entries: List[Dict[str, Any]] = []
    by_pattern: Dict[str, Dict[str, Any]] = {}
    for t in sample_list:
        eb = _ORACLE_DTYPE_BYTES.get(t["dtype"], 2)
        n_total = t["shape"][0]
        n_read = min(n_total, max(1, norm_sample_elems)) if norm_sample_elems > 0 else n_total
        f = _oracle_get_open_file(open_files, t["file"])
        f.seek(t["src_offset"])
        vals = [v for v in _oracle_decode_floats(f.read(n_read * eb), t["dtype"]) if math.isfinite(v)]
        if not vals:
            continue
        mean_v = sum(vals) / len(vals)
        var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
        kind = _oracle_classify_norm_mean(mean_v)
        entries.append({
            "name": t["name"],
            "dtype": t["dtype"],
            "dim": n_total,
            "sampled": len(vals),
            "mean": round(mean_v, 6),
            "std": round(math.sqrt(var_v), 6),
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
            "detected": kind,
        })
        pg = by_pattern.setdefault(
            _oracle_pattern_key(t["name"]),
            {"count": 0, "dtype": t["dtype"], "dim": n_total, "means": [], "counts_by_kind": {}},
        )
        pg["count"] += 1
        pg["means"].append(mean_v)
        pg["counts_by_kind"][kind] = pg["counts_by_kind"].get(kind, 0) + 1

    patterns_summary = [
        {
            "pattern": pkey,
            "count": pg["count"],
            "dtype": pg["dtype"],
            "dim": pg["dim"],
            "mean_avg": round(sum(pg["means"]) / len(pg["means"]), 6),
            "mean_min": round(min(pg["means"]), 6),
            "mean_max": round(max(pg["means"]), 6),
            "detected": max(pg["counts_by_kind"].items(), key=lambda kv: kv[1])[0],
            "verdict_counts": pg["counts_by_kind"],
        }
        for pkey, pg in sorted(by_pattern.items())
    ]
    return {
        "total_norm_tensors": len(candidates),
        "sampled_norm_tensors": len(entries),
        "gemma_1p_count": sum(1 for e in entries if e["detected"] == "gemma_1p"),
        "plain_rmsnorm_count": sum(1 for e in entries if e["detected"] == "plain_rmsnorm"),
        "shifted_other_count": sum(1 for e in entries if e["detected"] == "shifted_other"),
        "by_pattern": patterns_summary,
        "tensors": entries,
    }


def _oracle_scan_tensor_fp8_blocks(
    t: Dict[str, Any],
    take: int,
    blk_bytes: int,
    open_files: Dict[Path, Any],
) -> Tuple[int, int, int, int, int]:
    t_nb = t["nbytes"]
    avail = max(1, t_nb // blk_bytes)
    take_clamped = min(take, avail)
    f = _oracle_get_open_file(open_files, t["file"])
    blocks_scanned = blocks_hit = bytes_scanned = exp15_cnt = nan_cnt = 0
    for bi in range(take_clamped):
        b_idx = int(bi * avail / take_clamped)
        rlen = min(blk_bytes, t_nb - b_idx * blk_bytes)
        if rlen <= 0:
            continue
        f.seek(t["src_offset"] + b_idx * blk_bytes)
        chunk = f.read(rlen)
        if not chunk:
            continue
        blocks_scanned += 1
        bytes_scanned += len(chunk)
        hits = sum(chunk.count(bv) for bv in _ORACLE_OCP_EXP15_FINITE_BYTES)
        if hits > 0:
            blocks_hit += 1
            exp15_cnt += hits
        nan_cnt += chunk.count(0x7F) + chunk.count(0xFF)
    return (blocks_scanned, blocks_hit, bytes_scanned, exp15_cnt, nan_cnt)


def _oracle_scan_fp8_pool(
    pool: Sequence[Dict[str, Any]],
    budget_blocks: int,
    open_files: Dict[Path, Any],
) -> Dict[str, Any]:
    if not pool or budget_blocks <= 0:
        return {
            "tensors_in_pool": len(pool),
            "tensors_sampled": 0,
            "blocks_scanned": 0,
            "blocks_with_exp15": 0,
            "blocks_with_exp15_pct": 0.0,
            "bytes_scanned": 0,
            "finite_exp15_bytes": 0,
            "finite_exp15_pct": 0.0,
            "nan_bytes": 0,
        }
    blk_bytes = 128 * 128
    total_avail_blocks = sum(max(1, t["nbytes"] // blk_bytes) for t in pool)
    target = min(budget_blocks, total_avail_blocks)
    n_t = min(len(pool), target)
    t_step = len(pool) / n_t
    blks_per_t = max(1, target // n_t)
    extra = target - blks_per_t * n_t

    blocks_scanned = blocks_hit = bytes_scanned = exp15_cnt = nan_cnt = 0
    for idx_i in range(n_t):
        t = pool[int(idx_i * t_step)]
        take = blks_per_t + (1 if idx_i < extra else 0)
        bs, bh, bys, e15, nc = _oracle_scan_tensor_fp8_blocks(t, take, blk_bytes, open_files)
        blocks_scanned += bs
        blocks_hit += bh
        bytes_scanned += bys
        exp15_cnt += e15
        nan_cnt += nc

    return {
        "tensors_in_pool": len(pool),
        "tensors_sampled": n_t,
        "blocks_scanned": blocks_scanned,
        "blocks_with_exp15": blocks_hit,
        "blocks_with_exp15_pct": round((blocks_hit * 100.0 / blocks_scanned), 4) if blocks_scanned else 0.0,
        "bytes_scanned": bytes_scanned,
        "finite_exp15_bytes": exp15_cnt,
        "finite_exp15_pct": round((exp15_cnt * 100.0 / bytes_scanned), 6) if bytes_scanned else 0.0,
        "nan_bytes": nan_cnt,
    }


def _oracle_find_fusable_pairs(
    tensors: Sequence[Dict[str, Any]],
    by_name: Dict[str, Dict[str, Any]],
    existing_scales: Set[str],
    *,
    include_vision: bool,
) -> Dict[str, Any]:
    fusable_groups: Dict[Tuple[str, str, str, Tuple[int, ...], Tuple[int, ...]], Dict[str, Any]] = {}
    total_pairs = 0
    for t in tensors:
        nm = t["name"]
        if not include_vision and any(p in nm.lower() for p in _ORACLE_VISION_PATS):
            continue
        for sfx_a, sfx_b, kind in _ORACLE_FUSABLE_PAIRS:
            if not nm.endswith(sfx_a):
                continue
            partner_nm = nm[: -len(sfx_a)] + sfx_b
            pt = by_name.get(partner_nm)
            if pt is None or pt["dtype"] != t["dtype"]:
                continue
            if len(t["shape"]) == 2 and len(pt["shape"]) == 2 and t["shape"][1] != pt["shape"][1]:
                continue
            aligned_256 = (t["nbytes"] % 256) == 0
            blocked_by_scale = (f"{nm}_scale_inv" in existing_scales) or (f"{nm}.weight_scale_inv" in existing_scales)
            pat_pair = f"{_oracle_pattern_key(nm)} + {sfx_b.lstrip('.')}"
            gk = (kind, pat_pair, t["dtype"], tuple(t["shape"]), tuple(pt["shape"]))
            grp = fusable_groups.setdefault(gk, {
                "kind": kind,
                "pattern": pat_pair,
                "dtype": t["dtype"],
                "shape_a": t["shape"],
                "shape_b": pt["shape"],
                "pair_count": 0,
                "aligned_256b": aligned_256,
                "blocked_by_scale_inv": blocked_by_scale,
                "gap0_after_scale_grouping": aligned_256,
                "example_a": nm,
                "example_b": partner_nm,
            })
            grp["pair_count"] += 1
            total_pairs += 1
    return {
        "total_pairs": total_pairs,
        "groups": sorted(fusable_groups.values(), key=lambda g: (-g["pair_count"], g["pattern"])),
    }


def _oracle_describe_conv1d_layout(sh: Sequence[int]) -> Tuple[str, str]:
    if len(sh) == 3 and sh[1] == 1:
        return (f"kernel_fastest [D={sh[0]}, 1, k={sh[2]}]", f"[k={sh[2]}, D={sh[0]}] channel_fastest")
    if len(sh) == 2 and sh[0] >= sh[1]:
        return (f"kernel_fastest [D={sh[0]}, k={sh[1]}]", f"[k={sh[1]}, D={sh[0]}] channel_fastest")
    if len(sh) == 2:
        return (f"channel_fastest [k={sh[0]}, D={sh[1]}]", "already channel_fastest")
    return (f"shape {sh}", "manual")


def _oracle_inspect_conv1d_and_gdn(
    tensors: Sequence[Dict[str, Any]],
    *,
    include_vision: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    conv_groups: Dict[Tuple[str, str, Tuple[int, ...]], Dict[str, Any]] = {}
    gdn_param_groups: Dict[Tuple[str, str, Tuple[int, ...]], int] = {}
    has_non_f32_gdn = False
    for t in tensors:
        nm, low = t["name"], t["name"].lower()
        if not include_vision and any(p in low for p in _ORACLE_VISION_PATS):
            continue
        if re.search(r"(?:^|\.)[a-z0-9_]*conv1d\.weight$", low):
            sh = t["shape"]
            cur_layout, target_layout = _oracle_describe_conv1d_layout(sh)
            ck = (_oracle_pattern_key(nm), t["dtype"], tuple(sh))
            cg = conv_groups.setdefault(ck, {
                "pattern": ck[0], "dtype": ck[1], "shape": sh, "count": 0,
                "current_layout": cur_layout, "target_layout": target_layout,
            })
            cg["count"] += 1
        elif re.search(r"(?:^|\.)(?:a_log|dt_bias)$", low):
            pk = (_oracle_pattern_key(nm), t["dtype"], tuple(t["shape"]))
            gdn_param_groups[pk] = gdn_param_groups.get(pk, 0) + 1
            if t["dtype"] != "F32":
                has_non_f32_gdn = True
    conv_list = sorted(conv_groups.values(), key=lambda c: c["pattern"])
    gdn_list = [
        {"pattern": pk[0], "dtype": pk[1], "shape": list(pk[2]), "count": cnt}
        for pk, cnt in sorted(gdn_param_groups.items())
    ]
    return (conv_list, gdn_list, has_non_f32_gdn)


def _oracle_build_recommendations(
    acct: Dict[str, Any],
    norms: Dict[str, Any],
    fp8_hbm_scan: Dict[str, Any],
    fusable: Dict[str, Any],
    *,
    has_conv: bool,
    has_non_f32_gdn: bool,
) -> Tuple[List[str], List[str]]:
    counts = acct["counts"]
    rec_flags: List[str] = []
    recs: List[str] = []
    if fp8_hbm_scan["finite_exp15_bytes"] > 0:
        rec_flags.append("--ocp-to-g2-fp8")
        recs.append(
            f"OCP E4M3FN exp==15 ([256..448]) detected in {fp8_hbm_scan['blocks_with_exp15']}/"
            f"{fp8_hbm_scan['blocks_scanned']} sampled blocks ({fp8_hbm_scan['blocks_with_exp15_pct']:.2f}%, "
            f"{fp8_hbm_scan['finite_exp15_bytes']} bytes = {fp8_hbm_scan['finite_exp15_pct']:.5f}%): "
            "PASS `--ocp-to-g2-fp8` for exact ÷2 shift to native Gaudi 2 IEEE FP8_143 (<=240)!"
        )
    elif fp8_hbm_scan["tensors_in_pool"] > 0:
        rec_flags.append("--ocp-to-g2-fp8")
        recs.append(
            "HBM F8_E4M3 tensors present (0 exp==15 in sample); PASS `--ocp-to-g2-fp8` anyway "
            "as a 0-loss guard against unsampled [256..448] bytes (blocks without exp==15 stay bit-identical)."
        )
    if (counts["routed_moe"] > 0) or any(g["blocked_by_scale_inv"] for g in fusable["groups"]) or has_conv:
        rec_flags.append("--pretranspose-moe-n-fast")
        recs.append(
            "PASS `--pretranspose-moe-n-fast` for N-fastest routed MoE layout, 0-gap [gate; up] weight grouping "
            "(scales moved after weights), and channel-fastest [k, D] conv1d weights."
        )
    if has_non_f32_gdn:
        rec_flags.append("--upcast-gdn-params")
        recs.append("PASS `--upcast-gdn-params` to pre-upcast BF16/F16 A_log/dt_bias to FP32.")
    if counts["bf16_dense"] > 0:
        rec_flags.append("--quant-dense-fp8")
        pct_act = (counts["bf16_dense"] * 100.0 / acct["active_excl_lm"]) if acct["active_excl_lm"] > 0 else 0.0
        recs.append(
            f"Leftover BF16 dense GEMM weights = {counts['bf16_dense'] / (1024**3):.3f} GiB "
            f"({pct_act:.1f}% of active decode backbone bytes): PASS `--quant-dense-fp8` "
            f"(saves ~{acct['est_dense_fp8_saved'] / (1024**3):.3f} GiB HBM & active read BW)!"
        )
    if counts["bf16_lm_head"] > 0:
        recs.append(
            f"Optional: `lm_head.weight` is BF16 ({counts['bf16_lm_head'] / (1024**3):.3f} GiB); "
            "add `--quant-lm-head` if LM-head bandwidth dominates decode."
        )
    if counts["vision"] > 0:
        rec_flags.append("--exclude-vision")
        recs.append(
            f"Vision tower is {counts['vision'] / (1024**3):.3f} GiB; PASS `--exclude-vision` for text-only serving."
        )
    g1p, plain_n = norms["gemma_1p_count"], norms["plain_rmsnorm_count"]
    if g1p > 0 and plain_n > 0:
        recs.append(
            f"MIXED NORMS DETECTED ({g1p} `+1` GemmaRMSNorm near 0.0, {plain_n} plain RMSNorm near 1.0): "
            "verify per-role weight_offset in runner!"
        )
    elif g1p > 0:
        recs.append(
            f"All {g1p} sampled norm tensors have mean near 0.0 -> use `+1` GemmaRMSNorm (`weight_offset = 1.0f`)!"
        )
    return (rec_flags, recs)


def run_oracle(
    hf_dir: Path,
    sample_fp8_blocks: int = 512,
    max_norm_tensors: int = 512,
    norm_sample_elems: int = 512,
    include_vision: bool = False,
) -> Dict[str, Any]:
    """Run fast Day-1 checkpoint auto-diagnostics (norms, OCP exp==15 FP8, BF16 dense, gap=0 pairs, conv1d)."""
    if not hf_dir.is_dir():
        raise FileNotFoundError(f"HF model directory not found: {hf_dir}")

    cfg_path = hf_dir / "config.json"
    root_cfg: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    text_cfg: Dict[str, Any] = root_cfg.get("text_config") if isinstance(root_cfg.get("text_config"), dict) else root_cfg

    shards, tensors = _oracle_load_tensors(hf_dir)
    by_name = {t["name"]: t for t in tensors}
    existing_scales = {t["name"] for t in tensors if any(t["name"].lower().endswith(s) for s in _ORACLE_SCALE_SFX)}
    acct = _oracle_account_bytes(tensors, existing_scales, text_cfg)

    fp8_hbm_tensors = [
        t for t in tensors
        if t["dtype"] == "F8_E4M3"
        and len(t["shape"]) in (2, 3)
        and not any(p in t["name"].lower() for p in _ORACLE_HOST_PATS)
        and (include_vision or not any(p in t["name"].lower() for p in _ORACLE_VISION_PATS))
    ]
    fp8_host_tensors = [
        t for t in tensors
        if t["dtype"] == "F8_E4M3" and any(p in t["name"].lower() for p in _ORACLE_HOST_PATS)
    ]

    open_files: Dict[Path, Any] = {}
    try:
        norms = _oracle_sample_norms(
            tensors, open_files,
            max_norm_tensors=max_norm_tensors,
            norm_sample_elems=norm_sample_elems,
            include_vision=include_vision,
        )
        fp8_hbm_scan = _oracle_scan_fp8_pool(fp8_hbm_tensors, sample_fp8_blocks, open_files)
        fp8_host_scan = _oracle_scan_fp8_pool(fp8_host_tensors, min(64, max(0, sample_fp8_blocks // 4)), open_files)
    finally:
        for fh in open_files.values():
            fh.close()

    fusable = _oracle_find_fusable_pairs(tensors, by_name, existing_scales, include_vision=include_vision)
    conv_layouts, gdn_params, has_non_f32_gdn = _oracle_inspect_conv1d_and_gdn(tensors, include_vision=include_vision)
    rec_flags, recommendations = _oracle_build_recommendations(
        acct, norms, fp8_hbm_scan, fusable, has_conv=bool(conv_layouts), has_non_f32_gdn=has_non_f32_gdn
    )

    counts = acct["counts"]
    gib = 1024.0 ** 3
    bf16_dense = counts["bf16_dense"]
    return {
        "model_dir": str(hf_dir),
        "model_type": str(text_cfg.get("model_type") or root_cfg.get("model_type") or "unknown"),
        "shard_count": len(shards),
        "tensor_count": len(tensors),
        "dtype_counts": acct["dtype_counts"],
        "dtype_gib": {k: round(v / gib, 4) for k, v in sorted(acct["dtype_bytes_map"].items())},
        "footprint": {
            "total_gib": round(counts["total"] / gib, 4),
            "hbm_text_gib": round(counts["hbm_text"] / gib, 4),
            "host_ram_engram_gib": round(counts["host_ram"] / gib, 4),
            "vision_gib": round(counts["vision"] / gib, 4),
            "mtp_gib": round(counts["mtp"] / gib, 4),
            "embed_gib": round(counts["embed"] / gib, 4),
            "lm_head_gib": round(counts["lm_head"] / gib, 4),
            "routed_moe_gib": round(counts["routed_moe"] / gib, 4),
            "n_experts": acct["n_experts"],
            "num_experts_per_tok": acct["topk"],
            "active_decode_excl_lm_head_gib": round(acct["active_excl_lm"] / gib, 4),
            "active_decode_incl_lm_head_gib": round(acct["active_incl_lm"] / gib, 4),
        },
        "norms": norms,
        "fp8_ocp_exp15_scan": {
            "hbm": fp8_hbm_scan,
            "host_ram_engram": fp8_host_scan,
            "recommend_ocp_to_g2_fp8": fp8_hbm_scan["finite_exp15_bytes"] > 0,
        },
        "bf16_dense_gemm": {
            "bytes": bf16_dense,
            "gib": round(bf16_dense / gib, 4),
            "pct_of_hbm_text": round(bf16_dense * 100.0 / counts["hbm_text"], 2) if counts["hbm_text"] else 0.0,
            "pct_of_active_excl_lm_head": round(bf16_dense * 100.0 / acct["active_excl_lm"], 2) if acct["active_excl_lm"] else 0.0,
            "pct_of_active_incl_lm_head": round(bf16_dense * 100.0 / acct["active_incl_lm"], 2) if acct["active_incl_lm"] else 0.0,
            "est_savings_gib": round(acct["est_dense_fp8_saved"] / gib, 4),
            "lm_head_bf16_gib": round(counts["bf16_lm_head"] / gib, 4),
            "recommend_quant_dense_fp8": bf16_dense > 0,
            "by_role": [
                {"pattern": k, "count": v["count"], "shape": v["shape"], "gib": round(v["bytes"] / gib, 4)}
                for k, v in sorted(acct["bf16_dense_by_role"].items(), key=lambda kv: -kv[1]["bytes"])
            ],
        },
        "fusable_gap0_pairs": fusable,
        "conv1d_layouts": conv_layouts,
        "gdn_scalar_params": gdn_params,
        "recommended_pack_flags": rec_flags,
        "recommendations": recommendations,
    }


def _print_oracle_norms_and_fp8(nm: Dict[str, Any], f8: Dict[str, Any], f8h: Dict[str, Any]) -> None:
    print(
        f"\n[1] Norm Offset Detection ({nm['sampled_norm_tensors']}/{nm['total_norm_tensors']} sampled): "
        f"gemma_1p={nm['gemma_1p_count']}, plain_rmsnorm={nm['plain_rmsnorm_count']}, "
        f"shifted_other={nm['shifted_other_count']}"
    )
    for pg in nm["by_pattern"]:
        print(
            f"  {pg['detected']:<14s} x{pg['count']:<3d} {pg['dtype']:<4s} [{pg['dim']:<4d}] "
            f"mean={pg['mean_avg']:+.4f} [{pg['mean_min']:+.3f}..{pg['mean_max']:+.3f}]  {pg['pattern']}"
        )

    print("\n[2] OCP E4M3FN exp==15 ([256..448]) Sample Scan (Gaudi 2 IEEE FP8_143 max=240):")
    print(
        f"  HBM F8_E4M3           : {f8['blocks_with_exp15']}/{f8['blocks_scanned']} blocks "
        f"({f8['blocks_with_exp15_pct']:.2f}%)  bytes={f8['finite_exp15_bytes']}/{f8['bytes_scanned']} "
        f"({f8['finite_exp15_pct']:.5f}%)  nan={f8['nan_bytes']}"
    )
    if f8h["tensors_in_pool"] > 0:
        print(
            f"  Host Engram F8_E4M3   : {f8h['blocks_with_exp15']}/{f8h['blocks_scanned']} blocks "
            f"({f8h['blocks_with_exp15_pct']:.2f}%)  bytes={f8h['finite_exp15_bytes']}/{f8h['bytes_scanned']} "
            f"({f8h['finite_exp15_pct']:.5f}%)"
        )


def _print_oracle_dense_and_pairs(bf: Dict[str, Any], fg: Dict[str, Any], rep: Dict[str, Any]) -> None:
    print("\n[3] Leftover BF16 Dense GEMM Weights:")
    print(
        f"  Eligible BF16 Dense   : {bf['gib']:.3f} GiB ({bf['pct_of_active_excl_lm_head']:.1f}% of active excl lm_head, "
        f"{bf['pct_of_active_incl_lm_head']:.1f}% incl lm_head, {bf['pct_of_hbm_text']:.1f}% of HBM text)  "
        f"est_FP8_savings=~{bf['est_savings_gib']:.3f} GiB"
    )
    if bf["lm_head_bf16_gib"] > 0:
        print(f"  Optional lm_head BF16 : {bf['lm_head_bf16_gib']:.3f} GiB (--quant-lm-head)")
    for role in bf["by_role"][:12]:
        print(f"    {role['gib']:6.3f} GiB  x{role['count']:<3d} {str(role['shape']):<14s}  {role['pattern']}")

    print(f"\n[4] Fusable gap=0 Weight Pairs ({fg['total_pairs']} total pairs):")
    for g in fg["groups"]:
        blk_s = "scale_gap(fix:--pretranspose-moe-n-fast)" if g["blocked_by_scale_inv"] else "gap=0"
        al_s = "256B-ok" if g["aligned_256b"] else "unaligned"
        print(
            f"  [{g['kind']:<8s}] x{g['pair_count']:<5d} {g['dtype']:<7s} "
            f"{str(g['shape_a']):<12s}+{str(g['shape_b']):<12s} {al_s:<7s} {blk_s}  {g['pattern']}"
        )

    if rep["conv1d_layouts"] or rep["gdn_scalar_params"]:
        print("\n[5] Conv1d & Recurrent Parameter Layouts:")
        for c in rep["conv1d_layouts"]:
            print(f"  x{c['count']:<3d} {c['dtype']:<4s} {c['current_layout']} -> {c['target_layout']}  {c['pattern']}")
        for gp in rep["gdn_scalar_params"]:
            print(f"  x{gp['count']:<3d} {gp['dtype']:<4s} {str(gp['shape']):<10s}  {gp['pattern']}")


def print_oracle_report(rep: Dict[str, Any]) -> None:
    fp = rep["footprint"]
    print(f"=== BANZ FORGE ORACLE: {Path(rep['model_dir']).name} ({rep['model_type']}) ===")
    print(f"  Shards / Tensors      : {rep['shard_count']} shards, {rep['tensor_count']} tensors")
    print(f"  DTypes (GiB)          : {rep['dtype_gib']}")
    print(
        f"  Footprint (GiB)       : total={fp['total_gib']:.3f}  hbm_text={fp['hbm_text_gib']:.3f}  "
        f"host_engram={fp['host_ram_engram_gib']:.3f}  vision={fp['vision_gib']:.3f}  mtp={fp['mtp_gib']:.3f}"
    )
    print(
        f"  Active Decode (GiB)   : excl_lm={fp['active_decode_excl_lm_head_gib']:.3f}  "
        f"incl_lm={fp['active_decode_incl_lm_head_gib']:.3f}  "
        f"(experts={fp['n_experts']}, top_k={fp['num_experts_per_tok']})"
    )
    _print_oracle_norms_and_fp8(rep["norms"], rep["fp8_ocp_exp15_scan"]["hbm"], rep["fp8_ocp_exp15_scan"]["host_ram_engram"])
    _print_oracle_dense_and_pairs(rep["bf16_dense_gemm"], rep["fusable_gap0_pairs"], rep)
    print("\n[Recommendations]")
    for r in rep["recommendations"]:
        print(f"  * {r}")
    if rep["recommended_pack_flags"]:
        print(f"  Suggested banz_pack.py flags: {' '.join(rep['recommended_pack_flags'])}")


# ---------------------------------------------------------------------------
# Subcommand 3: Architecture-Driven Wave-6 Lever & Wrapper Planner (`lever-plan`)
# ---------------------------------------------------------------------------

def _slugify_model_id(model_id: str) -> str:
    """Convert arbitrary `model_id` into a safe filesystem/shell identifier (display/paths only)."""
    s = _NON_ALNUM_RE.sub("_", str(model_id or "model")).strip("_").lower()
    return s or "model"


def _sanitize_comment_token(val: Any) -> str:
    """Strip everything outside `[A-Za-z0-9._-]` so shell comment lines cannot be injected."""
    cleaned = _NON_SAFE_VAL_RE.sub("", str(val if val is not None else ""))
    return cleaned or "unknown"


def _fmt_lever_cli_val(val: Any) -> str:
    if isinstance(val, bool):
        return "on" if val else "off"
    return _sanitize_comment_token(val)


def _spec_identity(spec: Dict[str, Any]) -> Tuple[int, int, int]:
    """(hidden size, layer count, vocab size): the dims a dedicated runner has compiled in."""
    arch = spec.get("architecture") or {}
    return (int(arch.get("hidden_size", 0) or 0), int(arch.get("num_hidden_layers", 0) or 0),
            int(arch.get("vocab_size", 0) or 0))


@functools.lru_cache(maxsize=None)
def _reference_identity(spec_file: str) -> Tuple[int, int, int]:
    """Identity of a dedicated runner's reference spec; (0, 0, 0) when the file is missing or unreadable."""
    path = Path(__file__).resolve().parent.parent / "models" / spec_file
    try:
        return _spec_identity(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return (0, 0, 0)


def _select_runner_binary_hint(spec: Dict[str, Any], is_mla: bool, is_kda: bool, tp: int) -> str:
    """A dedicated runner only for the exact model it was built for; every other model gets the spec runner."""
    attn_family = bool(is_mla or is_kda)
    identity = _spec_identity(spec)
    for name, ref_file, needs_attn_family, lowest_tp, highest_tp in DEDICATED_RUNNERS:
        if (needs_attn_family == attn_family and lowest_tp <= tp <= highest_tp
                and identity == _reference_identity(ref_file)):
            return f"{RUNNER_BIN_DIR}/{name}"
    return f"{RUNNER_BIN_DIR}/{UNIFIED_RUNNER_NAME}"


def _accepted_levers_for_runner(runner_bin: str) -> FrozenSet[str]:
    """Return the exact accepted `--lever` key set for a target Banz F1 runner binary."""
    base = Path(runner_bin).name
    if base == UNIFIED_RUNNER_NAME:
        return ACCEPTED_LEVERS_UNIFIED
    if base == "banz_glm53_runner":
        return ACCEPTED_LEVERS_GLM53
    if base == "banz_qwen4_tp_runner":
        return ACCEPTED_LEVERS_QWEN4_TP
    return ACCEPTED_LEVERS_QWEN4_TP1


def _filter_runner_levers(bag: Dict[str, Any], accepted: FrozenSet[str]) -> Dict[str, Any]:
    """Filter a runner lever bag to keys guaranteed accepted by the target runner `set_kv`."""
    return {k: v for k, v in bag.items() if k in accepted}


def _classify_fp8_or_bf16_dtype(raw_dt: str) -> Optional[bool]:
    dt_u = raw_dt.upper()
    if "F8" in dt_u or "FP8" in dt_u:
        return True
    if any(tok in dt_u for tok in ("BF16", "FP16", "F16", "FP32", "F32")):
        return False
    return None


def _resolve_lm_head_from_dtype_notes(tdn: Dict[str, Any]) -> Optional[Tuple[bool, str]]:
    for dk, vals in tdn.items():
        if not any("lm_head" in str(x).lower() for x in (vals or [])):
            continue
        verdict = _classify_fp8_or_bf16_dtype(str(dk))
        if verdict is not None:
            return (verdict, f"tensor_dtype_notes.{dk}")
    return None


def _resolve_lm_head_fp8(spec: Dict[str, Any], is_mla: bool) -> Tuple[bool, str]:
    """Resolve `lm_head_fp8_143` purely from spec dtype metadata & explicit `levers` override.

    Default is `True` for non-MLA FP8 checkpoints whose `lm_head` is packed/rescaled to FP8_143,
    and `False` when `lm_head` is BF16, tied to BF16 embeddings, or in an MLA-BF16 pack unless
    explicitly enabled. Zero hardcoded model names.
    """
    existing_levers = spec.get("levers") or {}
    if isinstance(existing_levers, dict) and isinstance(existing_levers.get("lm_head_fp8_143"), bool):
        return (bool(existing_levers["lm_head_fp8_143"]), "explicit spec.levers.lm_head_fp8_143")

    arch = spec.get("architecture") or {}
    dims = spec.get("dimensions") or {}
    hf_ref = spec.get("hf_reference") or {}
    for src_name, raw_dt in (
        ("architecture.lm_head_dtype", arch.get("lm_head_dtype")),
        ("dimensions.lm_head_dtype", dims.get("lm_head_dtype")),
        ("hf_reference.lm_head_dtype", hf_ref.get("lm_head_dtype")),
    ):
        verdict = _classify_fp8_or_bf16_dtype(str(raw_dt)) if raw_dt else None
        if verdict is not None:
            return (verdict, f"{src_name}={raw_dt}")

    tdn = ((spec.get("sharding") or {}).get("rules") or {}).get("tensor_dtype_notes") or {}
    from_notes = _resolve_lm_head_from_dtype_notes(tdn)
    if from_notes is not None:
        return from_notes
    if bool(arch.get("tie_word_embeddings", False)):
        return (False, "tie_word_embeddings=true (shared with BF16 embed_tokens)")
    hf_quant = str(hf_ref.get("quantization", "")).lower()
    if "lm_head_bf16" in hf_quant or hf_quant == "bf16":
        return (False, f"hf_reference.quantization={hf_quant}")
    if is_mla:
        return (False, "MLA pack defaults lm_head to BF16 unless lm_head_dtype=F8_E4M3 or levers.lm_head_fp8_143=true")
    return (True, "default FP8_143 rescaled lm_head for non-MLA quantized pack")


_DSA_MLA_COMMON_LEVERS: Dict[str, Any] = {
    "dsa_dbl_buf": True,
    "dsa_sram_indexer": True,
    "dsa_sram_bf16_attn": True,
    "dsa_cache_macro": True,
    "dsa_mme_prefill": True,
    "dsa_mme_skip_empty": False,
    "dsa_selective_kv_deq": True,
    "dsa_union_gather_f8": True,
    "dsa_prefill_single_plan": True,
    "gen_dsa_sparse": True,
    "index_share_for_mtp": True,
}
_KDA_COMMON_LEVERS: Dict[str, Any] = {
    "kda_prefill_causal": False,
    "kda_vlm_fast": True,
    "kda_mega": True,
    "fused_kda_onorm": True,
    "fast_conv_commit": True,
    "wy_chunk_size": 16,
    "kda_slim_split_v2": False,
    "kda_wy_hilo_fp32": False,
    "kda_wy_shared_tmpl": False,
    "kda_wy_f32_io": False,
    "kda_wy_f32_aux": False,
    "kda_wy_delta_hilo": False,
}
_GDN_COMMON_LEVERS: Dict[str, Any] = {
    "wy_prefill": True,
    "wy_chunk_size": 64,
    "wy_min_t": 64,
    "fused_gdn_norm_sig": True,
    "gdn_slim_split_v2": True,
    "qwen4_gdn_mega_v8": False,
    "qwen4_gdn_mega_v8_v2": False,
}
_MOE_COMMON_LEVERS: Dict[str, Any] = {
    "prmoe_f8mac": True,
    "prmoe_1box": True,
    "prmoe_expert_major": False,
    "prmoe_gu_swiglu_fp8": True,
    "fused_swiglu_f8": True,
    "moe_ecb_template_patch": True,
    "swz_f8": False,
    "prmoe_f8mac_grp": False,
    "prmoe_f8mac_reg2_t8": False,
    "prmoe_f8mac_dedup_t8": False,
    "prmoe_reg2_t8": False,
    "device_route_sort": False,
}


def _select_drafter_mode(dkind: str, drafters_list: Sequence[str], native_mtp: int) -> str:
    if dkind != "Speculative":
        return "off"
    if "dflash2" in drafters_list:
        return "dflash2"
    if "mtp" in drafters_list and native_mtp > 0:
        return "mtp"
    if "dspine2" in drafters_list:
        return "dspine2"
    if "prompt_lookup" in drafters_list:
        return "prompt_lookup"
    return "mtp" if native_mtp > 0 else "prompt_lookup"


def _extract_arch_traits(spec: Dict[str, Any], eff_tp: int) -> Dict[str, Any]:
    arch = spec.get("architecture", {}) or {}
    dims = spec.get("dimensions", {}) or {}
    prims = spec.get("primitives", {}) or {}
    dloop = spec.get("decode_loop", {}) or {}

    attn = dims.get("attention", {}) or {}
    attn_kind = str(attn.get("kind", "Causal"))
    token_mixers = [str(m) for m in (prims.get("token_mixer") or [])]
    is_mla = (
        int(attn.get("kv_lora_rank", 0) or 0) > 0
        or attn_kind.upper() in ("MLA", "MLA_DSA")
        or "Attention(MLA)" in token_mixers
    )
    sparse_idx = attn.get("sparse_indexer", {}) or {}
    has_sparse_idx = bool(sparse_idx.get("enabled", False)) or ("Attention(DSA)" in token_mixers)
    rec = dims.get("recurrent", {}) or {}
    rec_enabled = bool(rec.get("enabled", False))
    rec_kind = str(rec.get("kind", "")).upper() if rec_enabled else "NONE"
    moe = (dims.get("ffn", {}) or {}).get("moe", {}) or {}
    res = dims.get("residual", {}) or {}
    engram = dims.get("engram_host_prefetch", {}) or {}

    dkind = str(dloop.get("kind", "Autoregressive"))
    spec_cfg = dloop.get("speculation", {}) or {}
    native_mtp = int(spec_cfg.get("native_mtp_layers", 0) or 0)
    drafters_list = [str(d).lower() for d in (spec_cfg.get("supported_drafters") or [])]
    drafter_mode = _select_drafter_mode(dkind, drafters_list, native_mtp)
    is_spec = dkind == "Speculative"
    return {
        "attention_kind": attn_kind,
        "is_mla": is_mla,
        "num_kv_heads": int(attn.get("num_key_value_heads", 0) or 0),
        "rope_enabled": bool((attn.get("rope") or {}).get("enabled", False)),
        "sparse_indexer_enabled": has_sparse_idx,
        "sparse_indexer_kind": str(sparse_idx.get("kind", "")) or "none",
        "recurrent_enabled": rec_enabled,
        "recurrent_kind": rec_kind,
        "is_kda": rec_enabled and rec_kind == "KDA",
        "is_gdn": rec_enabled and rec_kind == "GDN",
        "is_mamba": rec_enabled and rec_kind == "MAMBA",
        "is_lightning": rec_enabled and rec_kind == "LIGHTNING",
        "moe_enabled": bool(moe.get("enabled", False)) or ("FFN(MoE)" in (prims.get("ffn") or [])),
        "moe_weight_dtype": str(moe.get("expert_weight_dtype") or "F8_E4M3").upper(),
        "residual_mhc": str(res.get("kind", "Std")) == "mHC" or str(prims.get("residual", "")) == "Residual(mHC)",
        "mhc_sinkhorn_iters": int(res.get("hc_sinkhorn_iters", 0) or 0),
        "engram_enabled": bool(engram.get("enabled", False)) or str(prims.get("engram", "None")) == "EngramHostPrefetch",
        "decode_loop_kind": dkind,
        "is_block_diff": dkind == "BlockDiffusion",
        "is_spec": is_spec,
        "native_mtp_layers": native_mtp,
        "selected_drafter": drafter_mode,
        "has_dflash2": is_spec and (drafter_mode == "dflash2" or "dflash2" in drafters_list),
        "adaptive_spec_tp1": bool(is_spec and drafter_mode != "off"),
        "adaptive_spec_eff": bool(is_spec and drafter_mode != "off" and eff_tp < 4),
        "max_position_embeddings": int(arch.get("max_position_embeddings", 0) or 0),
        "tp": eff_tp,
    }


def _build_canonical_levers(t: Dict[str, Any], use_lm_head_fp8: bool) -> Dict[str, Any]:
    is_mla, is_moe = t["is_mla"], t["moe_enabled"]
    eff_tp = t["tp"]
    return {
        "async_cached_ccb": True,
        "warm_tpc_icache": True,
        "barrier_collapse": True,
        "b2b_no_fence": False,
        "ecb_cmd_sfg": True,
        "high_priority_stream": True,
        "raw_fence_spin": True,
        "depth2_enqueue_ahead": True,
        "tpc_two_boxes": False,
        "resident_hot_swap": True,
        "tdp_600w_lock": True,
        "lean_numa1_pin": True,
        "prmoe_f8mac": bool(is_moe and is_mla),
        "qwen4_swz_f8": False,
        "prmoe_fp8_act": bool(is_moe),
        "prmoe_grp8_decode": False,
        "fused_hc_post_norm": bool(t["residual_mhc"]),
        "fused_hc_pre_mix": False,
        "gdn_diag_inv16": bool(t["is_gdn"]),
        "kda_prefill_causal": False,
        "ple_host_pdma_overlap": bool(t["engram_enabled"]),
        "ocp_fp8_div2": True,
        "dense_fp8_143": True,
        "lm_head_fp8_143": use_lm_head_fp8,
        "mme_rmw_bf16_add": False,
        "mme_dual_out_03ff": False,
        "sram_lm_head_shortlist": "off",
        "sub4_weight_unpack": "off",
        "fp6_weight_unpack": "off",
        "sram_arena_persist": True,
        "sram_hot_expert_pin": False,
        "static_qman_5edma": False,
        "dynamic_edma_wd_ctxt": False,
        "drafter_mode": t["selected_drafter"],
        "dflash2_early_tap_overlap": bool(t["has_dflash2"] and not is_mla),
        "adaptive_curve_k": bool(t["is_spec"]),
        "adaptive_spec_depth": t["adaptive_spec_eff"],
        "prompt_lookup_spec": bool(not t["is_block_diff"]),
        "ple_conv_spec_rollback": bool(t["engram_enabled"] and t["is_spec"]),
        "kv_mode": "int4",
        "enforce_4bit_kv_policy": True,
        "cascade_prefix_attn": False,
        "fast_ar_shm": bool(eff_tp >= 2),
        "pdma_tx_bf16_add": bool(eff_tp >= 2),
        "split_half_mme_ar": bool(eff_tp >= 2),
        "skip_load_crc": False,
        "parallel_load_crc": True,
        "load_odirect": True,
        "pdma_4mib_double_buf": True,
        "nanoflow_mixed_step": True,
        "thinking_always_on": False,
        "preserve_thinking": True,
        "reasoning_effort": "high",
        "mme_grouped_moe_prefill": bool(is_moe),
        "mme_grouped_moe_decode": False,
        "mme_longctx_attn": bool((not is_mla) and t["max_position_embeddings"] >= 32768),
        "splitkv_int4_inline": bool(not is_mla),
        "qo_side_fwht": True,
        "batched_dsa_indexer_mme": bool(t["sparse_indexer_enabled"]),
        "decode_compact_elfs": True,
        "inner_layer_fusion": True,
        "expert_parallel_moe": "off",
        "batched_drafter_oncard": bool(t["is_spec"]),
        "hugepages_dma": bool(eff_tp >= 4),
        "slim_decode_swiglu_elf": True,
        "slim_decode_splitkv_short": True,
    }


def _apply_common_rec_runner_levers(bag: Dict[str, Any], t: Dict[str, Any], *, is_tp1: bool) -> None:
    if t["is_gdn"]:
        bag.update(_GDN_COMMON_LEVERS)
        if is_tp1:
            bag.update({"qwen4_gdn_mega": True, "gdn_mega_24tpc": True})
    elif t["is_kda"]:
        bag.update(_KDA_COMMON_LEVERS)
        if not is_tp1:
            bag["wy_prewarm"] = False
    elif t["is_mamba"]:
        bag.update({"fast_conv_commit": True, "wy_prefill": False})
    elif t["is_lightning"]:
        bag["wy_prefill"] = True


def _apply_mhc_and_engram_runner_levers(bag: Dict[str, Any], t: Dict[str, Any], *, is_tp1: bool) -> None:
    if t["residual_mhc"]:
        bag["fused_hc_post_norm"] = True
        bag["fused_hc_pre_mix"] = False
        if t["mhc_sinkhorn_iters"] > 0:
            bag.update({"fused_mhc_post_ms": True, "mhc_ms_multi_tpc": True, "mhc_sink_norm_f8": False})
            if not is_tp1:
                bag.update({"mhc_sink_norm_parallel": True, "hc_fn_splitk_bgemm": True})
        elif is_tp1:
            bag.update({"fused_moe_epilogue": True, "hc_pre_mix_t8": False})
    if t["engram_enabled"]:
        bag["ple_overlap"] = True


def _apply_spec_runner_levers(bag: Dict[str, Any], t: Dict[str, Any], *, is_tp1: bool) -> None:
    if not t["is_spec"]:
        return
    bag.update({
        "drafter_mode": t["selected_drafter"],
        "adaptive_spec_depth": t["adaptive_spec_tp1"] if is_tp1 else bool(t["tp"] < 4),
        "df2_draft_fused_norm": False,
    })
    if is_tp1:
        bag["spec_sampled_verify"] = True
        if t["has_dflash2"]:
            bag.update({
                "df2_fast_draft": True,
                "df2_draft_fused_kernel": True,
                "df2_early_ov_fused": bool(not t["is_mla"]),
                "df2_topk_merge_oncard": False,
                "dflash2_early_tap_overlap": bool(not t["is_mla"]),
                "dflash2_block_size": "auto",
            })
    else:
        bag.update(
            {"sampled_spec_verify": True, "uniform_tail_verify": True}
            if t["is_mla"]
            else {"spec_sampled_verify": True, "unify_dflash2_skv_splits": True}
        )
        if t["has_dflash2"]:
            bag.update({"df2_draft_fused_kernel": True, "df2_oncard_topk64": True})
    if t["native_mtp_layers"] > 0:
        bag.update({"mtp_draft_k": 2, "mtp_conf_threshold": 0.0})


_RUNNER_COMMON_BASE_LEVERS: Dict[str, Any] = {
    "prepared_chain": True, "enable_epoch_snapshot": True, "cached_ccb": True, "warm_icache": True,
    "sram_scratch": True, "slim_swiglu": True, "slim_splitkv_short": True, "pchain_v2_dag": True,
    "qman_delta_compaction": True, "auto_sram_activations": True, "mme_b2b_no_eb": True,
    "tpc_shadow_preload_fix": True, "prefix_prefill_skip": True, "system_prefix_checkpoint": True,
    "cascade_prefix_attn": False, "mme_prefill_flash_attn": True, "mme_prefill_flash_fp8": False,
    "mme_prefill_flash_sm1p": False, "fused_hc_pre_mix": False, "static_qman_5edma": False,
    "dynamic_edma_wd_ctxt": False, "sub4_weight_unpack": "off", "fp6_weight_unpack": "off",
}
_TP1_BASE_ONLY_LEVERS: Dict[str, Any] = {
    "barrier_collapse": True, "b2b_no_fence": False, "raw_fence_spin": True, "depth2_enqueue": True,
    "decode_compact_elfs": True, "inchain_topk64": True, "b16_wall_opt": True, "mixed_prefill_decode": True,
    "async_step_ring_v2": True, "o1_conv1d_cow": True, "lazy_cow_spec": True, "topk64_fast": False,
    "sram_resident_gdn_state": False, "horiz_gemm_fusion": False, "prefill_fused_ops": False,
    "prefill_pool_trim": False, "fast_fp8_dequant": True, "flash_exp2_poly": "deg5",
    "int4_kv_swizzled": True, "sram_hot_pin": True, "skip_crc": True,
}
_TP4_BASE_ONLY_LEVERS: Dict[str, Any] = {
    "cross_layer_mme_tpc_overlap": True, "h2d_coalesce": True, "load_odirect": True,
    "direct_scaleup_nic": True, "split_half_ar": True, "roce_zero_copy_post": True, "roce_min_bytes": 65536,
    "shm_mapped_ar": True, "overlap_ar_dequant": True, "mme_hw_autosignal": True, "qman_compaction": True,
    "tpc_icache_prefetch": False, "prefill_interleave_slice": 512, "prefill_chunk": 2048,
    "clear_thinking": False, "device_topk_sample": True, "device_penalty_mask": False,
}
_MLA_COMMON_RUNNER_LEVERS: Dict[str, Any] = {
    "batch_mla_absorb": True, "batch16_qabs_oabs_mme": True, "mla_batch16_t1": True,
    "cache_shared_bf16": True, "fused_mla_tr": True, "fused_kvq_scatter": True,
    "mla_attn_box1": True, "sram_hot_act": True, "fwht_kv": True,
}
_NON_MLA_MOE_COMMON_LEVERS: Dict[str, Any] = {
    "fp8_hw": True, "down_split": True, "prmoe_ksplit": 1,
    "moe_scale_mode": "sram_bf16", "mme_moe_lossy_oracle_verified": False,
}


def _apply_attn_and_sparse_runner_levers(bag: Dict[str, Any], t: Dict[str, Any], *, is_tp1: bool) -> None:
    if t["is_mla"]:
        bag.update(_MLA_COMMON_RUNNER_LEVERS)
        if is_tp1:
            bag.update({"cross_layer_mme_tpc_overlap": True, "prefill_chunk": 2048})
        else:
            bag.update({
                "det_roce_ar": True, "split_half_min_bytes": 262144, "fast_fp8_deq_mode1": True,
                "flash_exp2_mode": "deg5", "pchain_dep_waits": False, "ar_deq_overlap": False,
                "roce_skip_redundant_votes": False, "moe_verify_pin_tpc": False,
            })
    elif is_tp1:
        bag.update({
            "mme_prefill_flash_resident": True, "prefill_fa_bf16_shadow": True, "prefill_chunk": 0,
            "prefill_chunk_2048": True, "incr_kv_deq": True, "kv_quant_idx": True, "kv_deq_idx": True,
            "kv_idx_box1": True, "splitkv_int4_24tpc": True, "c5_shared_m64_verify": True,
            "c5_causal_ver_suf": True, "c5_tok_major_vec_sc": bool(t["num_kv_heads"] == 2),
            "c5_fast_f8_interior": False, "mme_attn_fast_f8": False, "fused_qsa_norm_rope": bool(t["rope_enabled"]),
        })
    else:
        bag.update({
            "roce_deterministic": True, "split_half_ar_min_bytes": 262144, "splitkv_int4": True,
            "splitkv_l0_cache": True, "qo_fwht": True, "int4_kv_swizzled": True, "sram_hot_pin": True,
            "fast_fp8_dequant": True, "flash_exp2_poly": "deg5", "mme_attn_fp8": True,
            "mme_attn_fast_f8": False, "c5_fast_f8_interior": False, "fused_qsa_norm_rope": bool(t["rope_enabled"]),
        })
    if t["sparse_indexer_enabled"]:
        if t["is_mla"]:
            bag.update(_DSA_MLA_COMMON_LEVERS)
        else:
            bag.update({"index_share_for_mtp_iteration": True, "dsa_mme_skip_empty": False})
            if is_tp1:
                bag["qsa_sparse_idx"] = True


def _build_runner_levers(t: Dict[str, Any], use_lm_head_fp8: bool, *, is_tp1: bool) -> Dict[str, Any]:
    bag: Dict[str, Any] = dict(_RUNNER_COMMON_BASE_LEVERS)
    bag.update(_TP1_BASE_ONLY_LEVERS if is_tp1 else _TP4_BASE_ONLY_LEVERS)
    bag["prompt_lookup_spec"] = bool(not t["is_block_diff"])
    bag["lm_head_fp8"] = use_lm_head_fp8
    if is_tp1:
        bag["pchain_dep_waits"] = not (t["is_mla"] or t["is_kda"])
    _apply_attn_and_sparse_runner_levers(bag, t, is_tp1=is_tp1)
    _apply_common_rec_runner_levers(bag, t, is_tp1=is_tp1)
    if t["moe_enabled"]:
        bag.update(_MOE_COMMON_LEVERS)
        if not is_tp1:
            bag["device_route_sort_dn"] = True
        if (not is_tp1) and t["is_mla"]:
            bag.update({
                "moe_mla_overlap": True, "fold_moe_sh_gu_deq": True, "glm_down_24box": True,
                "glm_down_24box_verify": bool(t["is_spec"]), "mme_moe_scale_mode": "sram_bf16",
                "lossy_oracle_verified": False,
            })
        else:
            bag.update(_NON_MLA_MOE_COMMON_LEVERS)
    _apply_mhc_and_engram_runner_levers(bag, t, is_tp1=is_tp1)
    _apply_spec_runner_levers(bag, t, is_tp1=is_tp1)
    return bag


def _build_wave16_lever_plan(
    spec: Dict[str, Any],
    t: Dict[str, Any],
    tp1_runner: Dict[str, Any],
    tp4_runner: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool]:
    arch = spec.get("architecture", {}) or {}
    dims = spec.get("dimensions", {}) or {}
    sram_usable_bytes = 50_329_600
    num_layers_val = int(arch.get("num_hidden_layers") or dims.get("num_hidden_layers") or 32)
    hidden_val = int(arch.get("hidden_size") or dims.get("hidden_size") or 2048)
    est_pin_bytes = 65_536 + num_layers_val * hidden_val * 8
    est_decode_ovl_bytes = min(20_971_520, max(8_388_608, hidden_val * 64 * 16 * 8))
    est_sram_tail_bytes = max(0, sram_usable_bytes - est_pin_bytes - est_decode_ovl_bytes)
    sram_tail_eligible = est_sram_tail_bytes >= (4 * 1024 * 1024)

    wave_mme_eligible = bool(
        t["moe_enabled"] and any(tok in t["moe_weight_dtype"] for tok in ("F8", "FP8", "FP4", "MXFP4", "E4M3", "E2M1"))
    )
    sparse_kind = t["sparse_indexer_kind"]
    dsa_swap_eligible = bool(t["sparse_indexer_enabled"] and (t["is_mla"] or "dsa" in sparse_kind.lower()))

    tp1_runner["device_topk_sample"] = True
    tp1_runner["device_penalty_mask"] = True
    if wave_mme_eligible:
        tp1_runner["wave_mme_fp8_moe"] = False
        tp4_runner["wave_mme_fp8_moe"] = False
        tp1_runner["wave_mme_arc_op9"] = False
        tp4_runner["wave_mme_arc_op9"] = False
    if dsa_swap_eligible:
        tp4_runner["dsa_ecb_ptr_swap"] = True
    if sram_tail_eligible:
        tp1_runner["edma_sram_prefetch"] = False

    wave16_plan: Dict[str, Any] = {
        "device_topk_sample": {
            "recommended": True, "default": True, "safety": "safe",
            "kernel": "tpc_kernels/banz_topk64_bf16.c",
            "reason": "Model-agnostic 24-TPC on-device Top-64 extractor (384 B/row D2H vs full vocab).",
        },
        "device_penalty_mask": {
            "recommended": True, "default": True, "safety": "safe",
            "kernel": "tpc_kernels/banz_apply_penalties_bf16.c",
            "reason": "Silicon-proven model-agnostic 24-TPC on-card CoW repetition/frequency/presence penalty masking before Top-64 (default ON on TP1/unified; opt-in on TP4 until TP4 silicon proof).",
        },
        "wave_mme_fp8_moe": {
            "eligible": wave_mme_eligible, "recommended": False, "default": False, "safety": "experimental",
            "dispatch_mode": "single_ccb_sched_fence" if wave_mme_eligible else "none",
            "kernel": "tpc_kernels/banz_patch_mme_ecb.c",
            "reason": (
                "Path A single-CCB Scheduler-ARC fence candidate for Sparse MoE FP8/MXFP4 (opt-in default OFF until silicon proof passes)."
                if wave_mme_eligible else "Not applicable (dense FFN or non-FP8/MXFP4 experts)."
            ),
        },
        "wave_mme_arc_op9": {
            "eligible": wave_mme_eligible, "recommended": wave_mme_eligible, "default": False,
            "auto_when_fw_v17_or_v15_mounted": wave_mme_eligible,
            "auto_when_fw_v15_or_v14_mounted": wave_mme_eligible,
            "safety": "experimental",
            "arc_fw": "fw_v1.7" if wave_mme_eligible else "none",
            "arc_abi_version": 5 if wave_mme_eligible else 0,
            "fw_sha256_prefix": "0b9f5a95" if wave_mme_eligible else "",
            "even_odd_2mme": wave_mme_eligible, "waveloop": wave_mme_eligible, "arc_turbo": wave_mme_eligible,
            "kernels": (
                [
                    "tpc_kernels/banz_patch_mme_ecb.c",
                    "tpc_kernels/banz_moe_dedup_pack_f8_bf16.c",
                    "tpc_kernels/banz_moe_gu_scale_swiglu_f8_bf16.c",
                    "tpc_kernels/banz_moe_dn_scale_scatter_bf16.c",
                ]
                if wave_mme_eligible else []
            ),
            "reason": (
                "Silicon-proven custom MME ARC fw_v1.7 ABI v5 ARC Turbo + Wave-30 v1.9 runners (cached CQ4 CI + O(1) pow2 stride + register CQ4 prod + WaveLoop + Even/Odd 2-MME + DEQ_SRAM_PROMOTE + Qwen4 MIN_BATCH=16 hybrid + fail-closed v5-slim B1 guard + zero-sync cached sparse DSA chain + 4-tok quartet SplitKV-INT4 + 3-split wave fit; auto-mounted in wrapper)."
                if wave_mme_eligible else "Not applicable (dense FFN or non-FP8/MXFP4 experts)."
            ),
        },
        "dsa_ecb_ptr_swap": {
            "eligible": dsa_swap_eligible, "recommended": dsa_swap_eligible, "default": dsa_swap_eligible,
            "safety": "safe",
            "working_set_budget_mib": 52 if dsa_swap_eligible else 0,
            "max_entries": 16 if dsa_swap_eligible else 0,
            "max_chain_img_mib": 4 if dsa_swap_eligible else 0,
            "reason": (
                "Silicon-proven working-set-admitted zero-copy dirty-span DSA ECB pointer swap (4/4 bit-exact, +10.1%..+13.4%, default ON for DSA/MLA)."
                if dsa_swap_eligible else "Not applicable (no DSA/MLA sparse attention indexer)."
            ),
        },
        "edma_sram_prefetch": {
            "eligible": sram_tail_eligible, "recommended": False, "default": False, "safety": "experimental",
            "sram_usable_bytes": sram_usable_bytes,
            "min_ping_pong_tail_bytes": 4 * 1024 * 1024,
            "estimated_tail_bytes": est_sram_tail_bytes,
            "reason": (
                "Non-aliasing 5-EDMA ping-pong SRAM tail ring prefetch candidate (opt-in default OFF until silicon-verified)."
                if sram_tail_eligible else "Insufficient free SRAM tail (< 4 MiB) for non-aliasing 2x2 MiB ping-pong ring."
            ),
        },
    }
    return (wave16_plan, wave_mme_eligible)


def _resolve_allow_experimental(runner_bin: str, active_runner: Dict[str, Any]) -> Tuple[List[str], bool, bool, str]:
    enabled_exp = sorted(
        k for k in CANONICAL_EXPERIMENTAL_LEVERS
        if k in active_runner and active_runner[k] not in (False, "off", "0", None)
    )
    requires_exp = bool(enabled_exp)
    runner_name = Path(runner_bin).name
    accepts_flag = runner_name in ("banz_glm53_runner", "banz_qwen4_runner")
    if not enabled_exp:
        return (enabled_exp, requires_exp, accepts_flag, "none")
    joined = ", ".join(f"{k}={_fmt_lever_cli_val(active_runner[k])}" for k in enabled_exp)
    if accepts_flag:
        reason = f"Enabled canonical experimental lever(s) ({joined}) require --allow-experimental on {runner_name}."
    else:
        reason = (
            f"Enabled canonical experimental lever(s) ({joined}); "
            f"{runner_name} delegates registry.set(..., permissive()) and does not take --allow-experimental."
        )
    return (enabled_exp, requires_exp, accepts_flag, reason)


def _draft_k_for_users(drafter_mode: str, adaptive_spec_eff: bool, users: int) -> Tuple[str, int]:
    if drafter_mode == "off":
        return ("off", 0)
    if drafter_mode == "dflash2":
        if not adaptive_spec_eff:
            return ("dflash2", 7)
        if users <= 4:
            return ("dflash2", 7)
        if users <= 8:
            return ("dflash2", 3)
        return ("dflash2", 1) if users <= 12 else ("off", 0)
    if drafter_mode == "mtp":
        return ("mtp", 2 if (not adaptive_spec_eff or users <= 8) else 1)
    if drafter_mode == "dspine2":
        return ("dspine2", 15 if users <= 4 else (7 if users <= 8 else 0))
    return ("prompt_lookup", 4 if users <= 8 else 0)


def _build_auto_profile_lookup(
    slug: str,
    eff_tp: int,
    t: Dict[str, Any],
    active_runner: Dict[str, Any],
    *,
    use_lm_head_fp8: bool,
) -> Dict[str, Any]:
    topo = f"TP{eff_tp}"
    lookup_levers = dict(active_runner)
    lookup_levers.pop("dynamic_edma_wd_ctxt", None)
    lookup_levers.update({
        "enforce_4bit_kv_policy": True,
        "kv_mode": "int4",
        "qo_side_fwht": True,
        "dense_fp8_143": True,
        "lm_head_fp8_143": use_lm_head_fp8,
        "reasoning_effort": "high",
    })
    decode_entries: Dict[str, Dict[str, Any]] = {}
    for users in (1, 4, 8, 16):
        dm, dk = _draft_k_for_users(t["selected_drafter"], t["adaptive_spec_eff"], users)
        decode_entries[f"{slug}|{topo}|{eff_tp}|C={users}|short"] = {
            "model": slug, "topology": topo, "cards": eff_tp, "users": users, "ctx": "short",
            "prefill_len": None, "cache_mode": "warm", "draft_mode": dm, "k": max(0, min(16, dk)),
            "chunk": 2048, "levers": dict(lookup_levers), "tok_s_total": None, "tok_s_per_user": None,
            "step_ms": None, "ttft_ms": None, "hbm_free_gib": None, "pct_roof": None,
        }
    max_pos = t["max_position_embeddings"]
    prefill_entries: Dict[str, Dict[str, Any]] = {}
    for plen, ctx_tag in ((2048, "2K"), (16384, "16K"), (65536, "64K")):
        if max_pos > 0 and plen > max_pos:
            continue
        prefill_entries[f"{slug}|{topo}|{eff_tp}|C=1|T={plen}|cold"] = {
            "model": slug, "topology": topo, "cards": eff_tp, "users": 1, "ctx": ctx_tag,
            "prefill_len": plen, "cache_mode": "cold", "draft_mode": "off", "k": 0, "chunk": 2048,
            "levers": dict(lookup_levers), "tok_s_total": None, "tok_s_per_user": None,
            "step_ms": None, "ttft_ms": None, "hbm_free_gib": None, "pct_roof": None,
        }
    return {
        "schema_version": 1,
        "format": "banz_auto_profile_lookup",
        "decode_count": len(decode_entries),
        "prefill_count": len(prefill_entries),
        "levers": dict(lookup_levers),
        "decode": decode_entries,
        "prefill": prefill_entries,
    }


_DIRECT_ENV = {
    "banz_qwen4_runner": "BANZ_QWEN4_DIRECT_DECODE",
    "banz_dsv41_runner": "BANZ_DSV41_DIRECT_DECODE",
}


def direct_profile_identity(spec: Dict[str, Any], runner: str, tp: int) -> Dict[str, Any]:
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    return {"runner": Path(runner).name, "tp": tp, "spec_sha256": hashlib.sha256(canonical).hexdigest()}


def apply_direct_defaults(spec: Dict[str, Any], plan: Dict[str, Any], receipt: Dict[str, Any]) -> None:
    """Enable only the selected runner after exact token parity and a measured launch check."""
    identity = direct_profile_identity(spec, plan["runner_binary_hint"], plan["tp"])
    env = _DIRECT_ENV.get(identity["runner"])
    if not env:
        raise ValueError("selected runner does not advertise direct decode")
    if (not isinstance(receipt, dict) or receipt.get("passed") is not True
            or any(receipt.get(k) != v for k, v in identity.items())
            or type(receipt.get("compared_tokens")) is not int or receipt["compared_tokens"] <= 0
            or type(receipt.get("mismatches")) is not int or receipt["mismatches"] != 0):
        raise ValueError("direct defaults require passing token parity for this spec, runner and TP")
    check_launch_budget(plan["roofline"], receipt.get("launch_count"))
    plan["direct_defaults"] = {**identity, "enabled": True, "launch_count": receipt["launch_count"]}
    plan["env_locks"][env] = "1"
    plan["deploy_wrapper_sh"] = render_deploy_wrapper_sh(spec, plan)


def recommend_lever_profile(
    spec: Dict[str, Any],
    tp: Optional[int] = None,
    kernels_dir: Path = DEFAULT_KERNELS_DIR,
) -> Dict[str, Any]:
    """Generate the proven Wave-6 Gaudi 2 lever profile purely from architecture attributes.

    ZERO hardcoded model names: `model_id`, `family`, and `hf_reference.model_type` are
    NEVER inspected when choosing any lever value, NO-GO lock, or policy lock. Renaming
    a checkpoint produces an identical `levers`, `tp1_runner_levers`, `tp4_runner_levers`,
    `runner_levers`, `policy_locks`, and `nogo_locks` payload.
    """
    sharding = spec.get("sharding", {}) or {}
    supported_tp = [int(x) for x in (sharding.get("supported_tp") or [1, 2, 4, 8])]
    eff_tp = int(tp if tp is not None else sharding.get("default_tp", supported_tp[0] if supported_tp else 1))
    if eff_tp not in (1, 2, 4, 8):
        raise ValueError(f"Unsupported TP degree {eff_tp}; expected one of 1, 2, 4, 8")

    t = _extract_arch_traits(spec, eff_tp)
    use_lm_head_fp8, lm_head_fp8_reason = _resolve_lm_head_fp8(spec, is_mla=t["is_mla"])
    policy_locks: Dict[str, Any] = {
        "enforce_4bit_kv_policy": True, "kv_mode": "int4", "qo_side_fwht": True,
        "dense_fp8_143": True, "lm_head_fp8_143": use_lm_head_fp8,
        "sub4_weight_unpack": "off", "fp6_weight_unpack": "off",
        "preserve_thinking": True, "reasoning_effort": "high", "dynamic_edma_wd_ctxt": False,
    }
    levers = _build_canonical_levers(t, use_lm_head_fp8)
    tp1_runner = _build_runner_levers(t, use_lm_head_fp8, is_tp1=True)
    tp4_runner = _build_runner_levers(t, use_lm_head_fp8, is_tp1=False)
    wave16_lever_plan, wave_mme_eligible = _build_wave16_lever_plan(spec, t, tp1_runner, tp4_runner)

    tp1_runner_bin = _select_runner_binary_hint(spec, t["is_mla"], t["is_kda"], 1)
    tp4_runner_bin = _select_runner_binary_hint(spec, t["is_mla"], t["is_kda"], max(2, eff_tp))
    runner_bin = _select_runner_binary_hint(spec, t["is_mla"], t["is_kda"], eff_tp)
    tp1_runner = _filter_runner_levers(tp1_runner, _accepted_levers_for_runner(tp1_runner_bin))
    tp4_runner = _filter_runner_levers(tp4_runner, _accepted_levers_for_runner(tp4_runner_bin))
    active_runner = dict(tp1_runner if eff_tp == 1 else tp4_runner)

    enabled_exp, requires_exp, accepts_exp, allow_exp_reason = _resolve_allow_experimental(runner_bin, active_runner)
    env_locks: Dict[str, str] = {
        "BANZ_GLM53_DEVICE_SAMPLER": "0",
        "SCAL_DISABLE_HOST_WAIT_LOG": "1",
        "BANZ_PREFIX_CACHE_MIB": "4096",
        "BANZ_PREFIX_L2_NVME_DIR": DAY1_SERVING_ENV_DEFAULTS["BANZ_PREFIX_L2_NVME_DIR"],
        "BANZ_PREFIX_L2_NVME_GIB": DAY1_SERVING_ENV_DEFAULTS["BANZ_PREFIX_L2_NVME_GIB"],
        "BANZ_SUFFIX_LOOKUP_SPEC": DAY1_SERVING_ENV_DEFAULTS["BANZ_SUFFIX_LOOKUP_SPEC"],
        "BANZ_HORIZ_MME_FUSION": "1",
        "BANZ_GROUP_EQUAL_WAITS": "1",
        "BANZ_INLINE_FIRST_BOX": "1",
        "BANZ_CHAIN_SINGLE_OP": "1",
        "BANZ_CHAIN_TURBO": "1",
        "BANZ_CHAIN_DELTA_COMPACTION": "1",
    }
    if t["residual_mhc"] and eff_tp == 1:
        env_locks["BANZ_QWEN4_HC_WDOWN_SPLIT2"] = "1"

    req_ops = required_ops_for_spec(spec)
    kernel_gap = compute_kernel_gap_diff(spec, kernels_dir=kernels_dir)
    model_id = str(spec.get("model_id", "forged_model"))
    slug = _slugify_model_id(model_id)
    arch_traits = {
        k: t[k]
        for k in (
            "attention_kind", "is_mla", "num_kv_heads", "rope_enabled", "sparse_indexer_enabled",
            "sparse_indexer_kind", "recurrent_enabled", "recurrent_kind", "moe_enabled",
            "residual_mhc", "mhc_sinkhorn_iters", "engram_enabled", "decode_loop_kind",
            "native_mtp_layers", "selected_drafter", "max_position_embeddings", "tp",
        )
    }

    plan: Dict[str, Any] = {
        "schema_version": 1,
        "model_id": model_id,
        "slug": slug,
        "tp": eff_tp,
        "supported_tp": supported_tp,
        "topology": build_tp_topology(eff_tp),
        "roofline": analyze_spec_roofline(spec),
        "arch_traits": arch_traits,
        "runner_binary_hint": runner_bin,
        "direct_defaults": {**direct_profile_identity(spec, runner_bin, eff_tp), "enabled": False},
        "requires_allow_experimental": requires_exp,
        "runner_accepts_allow_experimental_flag": accepts_exp,
        "enabled_experimental_levers": enabled_exp,
        "allow_experimental_reason": allow_exp_reason,
        "lm_head_fp8_143": use_lm_head_fp8,
        "lm_head_fp8_reason": lm_head_fp8_reason,
        "mme_plan_hint": f"/mnt/fastmodels/banz-f1/build/mme_caches/{slug}_mme_tp{eff_tp}_p7.bzf1",
        "mme_bucket_profile": "p7",
        "mme_p7_bucket_count": len(MME_BATCH_ROWS_P7),
        "mme_p7_notes": (
            "Includes B=16 q_abs/o_abs, BF16->FP32 WY, and 72/72 D=512 FlashAttn recipes."
            if t["is_mla"]
            else "34 zero-padding M buckets (1..4096) covering unit decode, B=1..16 x K=8 verify, and prefill chunks."
        ),
        "elf_catalog_total": ELF_CATALOG_TOTAL,
        "elf_catalog_total_w16": ELF_CATALOG_TOTAL_W16,
        "elf_catalog_total_w20": ELF_CATALOG_TOTAL_W20,
        "wave16_kernel_catalog": {op: fn for op, (fn, _) in WAVE16_TPC_KERNELS.items()},
        "wave16_lever_plan": wave16_lever_plan,
        "wave25_auto_opt_plan": {
            "bad_core_efuse_tpc_binning": "automatic_in_engine",
            "horiz_mme_fusion": True, "group_equal_waits": True, "inline_first_box": True,
            "pchain_v2_dag": True, "overlap_ar_dequant": bool(eff_tp >= 2), "roce_min_bytes": 65536,
            "dflash2_block_size": "auto" if (t["has_dflash2"] and eff_tp == 1) else "fixed",
            "hc_wdown_split2": bool(t["residual_mhc"] and eff_tp == 1),
            "fw_v15_waveloop_even_odd_auto_mount": bool(wave_mme_eligible),
            "wave26_deq_sram_and_prequant": bool(wave_mme_eligible),
        },
        "policy_locks": policy_locks,
        "env_locks": env_locks,
        "day1_env_levers": {
            "serving_defaults": dict(DAY1_SERVING_ENV_DEFAULTS),
            "qwen4": dict(DAY1_QWEN4_ENV_DEFAULTS),
            "dsv41": {k: dict(v) for k, v in DAY1_DSV41_ENV_LEVERS.items()},
        },
        "levers": levers,
        "tp1_runner_levers": tp1_runner,
        "tp4_runner_levers": tp4_runner,
        "runner_levers": active_runner,
        "nogo_locks": {k: dict(meta) for k, meta in PROVEN_NOGO_LEVERS.items()},
        "runner_scoped_nogo_locks": {k: dict(v) for k, v in RUNNER_SCOPED_NOGO_LEVERS.items()},
        "kernel_map": {op: OP_TO_KERNEL[op][0] for op in req_ops},
        "kernel_gap_summary": {
            "total_required": kernel_gap["total_required"],
            "covered_count": kernel_gap["covered_count"],
            "pending_count": kernel_gap["pending_count"],
            "missing_count": kernel_gap["missing_count"],
            "ready_for_day1": kernel_gap["ready_for_day1"],
            "on_disk_c_count": kernel_gap["on_disk_c_count"],
        },
        "auto_profile_lookup": _build_auto_profile_lookup(
            slug, eff_tp, t, active_runner, use_lm_head_fp8=use_lm_head_fp8
        ),
    }
    plan["deploy_wrapper_sh"] = render_deploy_wrapper_sh(spec, plan)
    return plan


def _common_pack_mme_tpc_args(slug: str, tp: int, plan: Dict[str, Any]) -> List[str]:
    return [
        f"  --pack-dir /mnt/fastmodels/banz-packs/{slug}_tp{tp}",
        f"  --mme-cache {plan['mme_plan_hint']}",
        "  --tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs",
    ]


def _unified_runner_cmd_args(slug: str, tp: int, plan: Dict[str, Any]) -> List[str]:
    """Flags `banz_unified_runner` takes (no `--modules`: cards come from HABANA_VISIBLE_MODULES).

    The spec runner plans and validates a model on its cards; serving waits on the spec executor front (F-4),
    so this wrapper is a plan and pack check, never a server (`banz_forge.py card-gap` lists what is missing).
    """
    args = [
        f"  --tp {tp}",
        f"  --model-spec /mnt/fastmodels/banz-f1/models/{slug}.json",
        *_common_pack_mme_tpc_args(slug, tp, plan),
        '  --context-len "${KV_TOKS}"',
        '  --max-seqs "${MAX_SEQS}"',
        "  --validate-pack",
    ]
    if plan.get("requires_allow_experimental"):
        args.append("  --allow-experimental")
    return args


def _resolve_wrapper_default_modules(spec: Dict[str, Any], tp: int) -> str:
    if os.environ.get("BANZ_ALLOW_MODULE_6", "") == "1":
        default_mods = ",".join(str(4 + i) for i in range(min(tp, 4))) if tp <= 4 else "0,1,2,3,4,5,6,7"
    else:
        safe_node_a = [4, 5, 7]
        default_mods = ",".join(str(m) for m in safe_node_a[:tp]) if tp <= len(safe_node_a) else ""
    return forge_layouts.default_modules(spec, tp) or default_mods


def _render_fw_v13_auto_mount_block(runner_name: str, plan: Dict[str, Any], accepted: FrozenSet[str]) -> List[str]:
    v5_flags: List[str] = ["--lever", "wave_mme_fp8_moe=on", "--lever", "wave_mme_arc_op9=on"]
    for opt_k in ("wave_mme_arc_op9_dedup", "wave_mme_arc_v5", "wave_mme_arc_v5_dyn_patch"):
        if opt_k in accepted:
            v5_flags.extend(["--lever", f"{opt_k}=on"])
    v5_joined = " ".join(v5_flags)
    glm_lines: List[str] = []
    if runner_name == "banz_glm53_runner":
        glm_lines = [
            '  export BANZ_GLM_BATCH_DSA_DECODE="${BANZ_GLM_BATCH_DSA_DECODE:-1}"',
            '  export BANZ_GLM_DSA_DEV_CHAIN="${BANZ_GLM_DSA_DEV_CHAIN:-1}"',
            '  export BANZ_GLM_SKV_SPLITS_B16="${BANZ_GLM_SKV_SPLITS_B16:-3}"',
        ]
        if not plan.get("requires_allow_experimental"):
            glm_lines.append("  export BANZ_ALLOW_EXPERIMENTAL=1")

    qwen4_v17_lines = (
        [
            '  export BANZ_OP9_MIN_BATCH="${BANZ_OP9_MIN_BATCH:-16}"',
            '  export BANZ_QWEN4_PREFILL_MOE_C2="${BANZ_QWEN4_PREFILL_MOE_C2:-0}"',
        ]
        if runner_name == "banz_qwen4_runner"
        else []
    )
    v15_op9_exports = [
        '  export BANZ_OP9_EVEN_ODD_2MME="${BANZ_OP9_EVEN_ODD_2MME:-1}"',
        '  export BANZ_OP9_WAVELOOP="${BANZ_OP9_WAVELOOP:-1}"',
        '  export BANZ_OP9_DEQ_SRAM_PROMOTE="${BANZ_OP9_DEQ_SRAM_PROMOTE:-1}"',
        '  export BANZ_OP9_PREQUANT_MIXED="${BANZ_OP9_PREQUANT_MIXED:-1}"',
    ]
    branches = (
        ("if", "BANZ_WAVE28_FW_V17", "FW_V17_DIR", v15_op9_exports + qwen4_v17_lines),
        ("elif", "BANZ_WAVE26_FW_V15", "FW_V15_DIR", v15_op9_exports),
        ("elif", "BANZ_WAVE25_FW_V14", "FW_V14_DIR", ['  export BANZ_OP9_EVEN_ODD_2MME="${BANZ_OP9_EVEN_ODD_2MME:-1}"']),
        ("elif", "BANZ_WAVE25_FW_V13", "FW_V13_DIR", []),
    )
    block: List[str] = [
        "# Wave-28 auto-opt: mount fw_v1.7 (ARC Turbo + WaveLoop + Even/Odd 2-MME) or fw_v1.5/v1.4/v1.3 automatically when present.",
        'FW_V17_DIR="${BANZ_FW_V17_DIR:-/mnt/fastmodels/banz-f1/build/arc_fw/fw_v17}"',
        'FW_V15_DIR="${BANZ_FW_V15_DIR:-/mnt/fastmodels/banz-f1/build/arc_fw/fw_v15}"',
        'FW_V14_DIR="${BANZ_FW_V14_DIR:-/mnt/fastmodels/banz-f1/build/arc_fw/fw_v14}"',
        'FW_V13_DIR="${BANZ_FW_V13_DIR:-/mnt/fastmodels/banz-f1/build/arc_fw/fw_v13}"',
        "FW_V13_ARGS=()",
    ]
    for kw, env_gate, dir_var, extra in branches:
        block.append(f'{kw} [ "${{{env_gate}:-1}}" = "1" ] && [ -d "${{{dir_var}}}" ]; then')
        block.append(f'  export HABANA_SCAL_BIN_PATH="${{{dir_var}}}"')
        block.extend(extra)
        block.extend(glm_lines)
        block.append(f"  FW_V13_ARGS=({v5_joined})")
    block.extend(["fi", ""])
    return block


_MOD6_ABORT_BODY: Tuple[str, ...] = (
    '  echo "[SAFETY ABORT] Module 6 (Card 6 / live trading) is blocked; set BANZ_ALLOW_MODULE_6=1 to override." >&2',
    "  exit 2",
    "fi",
)


def _mod_guard_lines(upper_slug: str, tp: int, default_mods: str, *, single: bool) -> List[str]:
    if single:
        return [
            f'MOD="${{BANZ_{upper_slug}_MODULE:-4}}"',
            'if [ "${MOD}" = "6" ] && [ "${BANZ_ALLOW_MODULE_6:-0}" != "1" ]; then',
            *_MOD6_ABORT_BODY,
        ]
    return [
        "# Default avoids Module 6 unless BANZ_ALLOW_MODULE_6=1. Set BANZ_<MODEL>_MODULES explicitly for TP4/TP8.",
        f'MODULES="${{BANZ_{upper_slug}_MODULES:-{default_mods}}}"',
        'if [ -z "${MODULES}" ]; then',
        f'  echo "[SAFETY ABORT] TP{tp} requires explicit BANZ_{upper_slug}_MODULES while Module 6 is reserved (or set BANZ_ALLOW_MODULE_6=1)." >&2',
        "  exit 2",
        "fi",
        'if [[ ",${MODULES}," == *",6,"* ]] && [ "${BANZ_ALLOW_MODULE_6:-0}" != "1" ]; then',
        *_MOD6_ABORT_BODY,
        'export BANZ_ALLOWED_MODULES="${MODULES}"',
        'export HABANA_VISIBLE_MODULES="${MODULES}"',
    ]


def _render_module_guard_block(
    runner_name: str,
    upper_slug: str,
    tp: int,
    default_mods: str,
    *,
    default_kv: int,
) -> List[str]:
    is_single = runner_name == "banz_qwen4_runner" or (runner_name != "banz_qwen4_tp_runner" and tp == 1)
    out = _mod_guard_lines(upper_slug, tp, default_mods, single=is_single)
    if runner_name in ("banz_qwen4_runner", "banz_qwen4_tp_runner"):
        out.extend([
            f'MAX_SEQ="${{BANZ_{upper_slug}_MAX_SEQ:-{default_kv}}}"',
            f'MAX_BATCH="${{BANZ_{upper_slug}_MAX_BATCH:-16}}"',
        ])
        return out
    out.extend([
        f'KV_TOKS="${{BANZ_{upper_slug}_KV_TOKENS:-{default_kv}}}"',
        f'MAX_SEQS="${{BANZ_{upper_slug}_MAX_SEQS:-{16 if tp == 1 else 32}}}"',
        f'MAX_SPEC_SEQS="${{BANZ_{upper_slug}_MAX_SPEC_SEQS:-16}}"',
    ])
    if tp == 1 and runner_name == UNIFIED_RUNNER_NAME:
        out.append('export HABANA_VISIBLE_MODULES="${MOD}"')
    return out


def _render_runner_base_cmd_args(runner_name: str, slug: str, tp: int, plan: Dict[str, Any]) -> List[str]:
    if runner_name == UNIFIED_RUNNER_NAME:
        return _unified_runner_cmd_args(slug, tp, plan)
    mme_hint = plan["mme_plan_hint"]
    if runner_name == "banz_qwen4_runner":
        return [
            '  --module "${MOD}"',
            f"  --model-spec /mnt/fastmodels/banz-f1/models/{slug}.json",
            f"  --pack /mnt/fastmodels/banz-packs/{slug}_tp1_g2fp8_nfast",
            f"  --mme-fp8 /mnt/fastmodels/banz-f1/build/mme_caches/{slug}_mme_tp1_allfp8_p7.bzf1",
            f"  --mme-moe-cache {mme_hint}",
            f"  --mme-wy-cache {mme_hint}",
            f"  --mme-flash-cache {mme_hint}",
            "  --mme-flash-elf /mnt/fastmodels/banz-f1/build/tpc_elfs/banz_mme_prefill_flash_bf16.o",
            "  --tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs",
            "  --qwen4-tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs",
            "  --moe-scale-mode sram_bf16",
            "  --skip-crc",
            '  --max-seq "${MAX_SEQ}"',
            "  --max-m 2048",
            "  --prefill-chunk 0",
            '  --max-batch "${MAX_BATCH}"',
        ]
    if runner_name == "banz_qwen4_tp_runner":
        return [
            f"  --tp {tp}",
            '  --modules "${MODULES}"',
            f"  --model-spec /mnt/fastmodels/banz-f1/models/{slug}.json",
            f"  --pack /mnt/fastmodels/banz-packs/{slug}_tp{tp}_g2fp8_nfast",
            f"  --mme-cache {mme_hint}",
            f"  --mme-moe-cache {mme_hint}",
            f"  --mme-wy-cache {mme_hint}",
            f"  --mme-flash-cache {mme_hint}",
            "  --mme-flash-elf /mnt/fastmodels/banz-f1/build/tpc_elfs/banz_mme_prefill_flash_bf16.o",
            "  --roce-reduce-elf /mnt/fastmodels/banz-f1/build/tpc_elfs/banz_roce_reduce_bf16.o",
            "  --tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs",
            "  --qwen4-tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs",
            "  --moe-scale-mode sram_bf16",
            '  --max-seq "${MAX_SEQ}"',
            "  --max-m 2048",
            "  --prefill-chunk 2048",
            '  --max-batch "${MAX_BATCH}"',
        ]
    args = [
        f"  --tp {tp}",
        '  --modules "${MODULES}"' if tp > 1 else '  --modules "${MOD}"',
        *_common_pack_mme_tpc_args(slug, tp, plan),
    ]
    if tp >= 2:
        args.append("  --roce-reduce-elf /mnt/fastmodels/banz-f1/build/tpc_elfs/banz_roce_reduce_bf16.o")
    args.extend([
        f"  --model-spec /mnt/fastmodels/banz-f1/models/{slug}.json",
        '  --kv-tokens "${KV_TOKS}"',
        '  --max-seqs "${MAX_SEQS}"',
        '  --max-spec-seqs "${MAX_SPEC_SEQS}"',
        "  --prefill-chunk 2048",
        "  --pread-threads 4",
    ])
    if plan.get("requires_allow_experimental"):
        args.append("  --allow-experimental")
    return args


def _append_wrapper_lever_args(
    cmd_args: List[str],
    runner_name: str,
    active: Dict[str, Any],
    accepted: FrozenSet[str],
    *,
    lm_head_cli: str,
) -> None:
    nogo_keys = set(PROVEN_NOGO_LEVERS.keys()) | {
        k for k, meta in RUNNER_SCOPED_NOGO_LEVERS.items()
        if runner_name in (meta.get("locked_off_runners") or ())
    }
    if "drafter_mode" in active:
        cmd_args.append('  --lever drafter_mode="${DRAFTER}"')
    for k in sorted(k for k in active if k in nogo_keys) + sorted(k for k in active if k not in nogo_keys and k != "drafter_mode"):
        if _LOWER_IDENT_RE.fullmatch(k):
            cmd_args.append(f"  --lever {k}={_fmt_lever_cli_val(active[k])}")
    for pk, pv in (
        ("enforce_4bit_kv_policy", "on"),
        ("kv_mode", "int4"),
        ("dense_fp8_143", "on"),
        ("lm_head_fp8_143", lm_head_cli),
        ("reasoning_effort", "high"),
    ):
        if pk in accepted and pk not in active:
            cmd_args.append(f"  --lever {pk}={pv}")


_QWEN4_WRAPPER_ENV_LINES: Tuple[str, ...] = (
    'export BANZ_PF_SH_ASYNC="${BANZ_PF_SH_ASYNC:-1}"',
    'export BANZ_PF_SH_ASYNC_PRE="${BANZ_PF_SH_ASYNC_PRE:-1}"',
    'export BANZ_PF_FA_WAVE_OVL="${BANZ_PF_FA_WAVE_OVL:-2}"',
    'export BANZ_WY_FAST_MODES="${BANZ_WY_FAST_MODES:-3}"',
    'export BANZ_WY_UNPACK_V2="${BANZ_WY_UNPACK_V2:-1}"',
    'export BANZ_PF_HC_PN_BOX4="${BANZ_PF_HC_PN_BOX4:-1}"',
    'export BANZ_PF_CONV_ALL_T="${BANZ_PF_CONV_ALL_T:-1}"',
    'export BANZ_PF_CONV_CHUNK="${BANZ_PF_CONV_CHUNK:-512}"',
    'export BANZ_MOE_ECB_ZC="${BANZ_MOE_ECB_ZC:-1}"',
    'export BANZ_MOE_FASTPIPE_SLIM="${BANZ_MOE_FASTPIPE_SLIM:-1}"',
    'export BANZ_MOE_PLAN_FLAT="${BANZ_MOE_PLAN_FLAT:-1}"',
    'export BANZ_PF_CONV_3W="${BANZ_PF_CONV_3W:-1}"',
    'export BANZ_PF_HC_SILU_B2="${BANZ_PF_HC_SILU_B2:-1}"',
    'export BANZ_PF_HC_WINJ_OVL="${BANZ_PF_HC_WINJ_OVL:-1}"',
    'export BANZ_PF_FA_INLINE_Q="${BANZ_PF_FA_INLINE_Q:-1}"',
    'export BANZ_PF_FA_EPI_OVL="${BANZ_PF_FA_EPI_OVL:-1}"',
    'export BANZ_PF_FA_SYNC_N="${BANZ_PF_FA_SYNC_N:-32}"',
    'export BANZ_PF_FA_N1_OVL="${BANZ_PF_FA_N1_OVL:-1}"',
    'export BANZ_MOE_ECB_SORT="${BANZ_MOE_ECB_SORT:-1}"',
    'export BANZ_QWEN4_PREFILL_SLICE="${BANZ_QWEN4_PREFILL_SLICE:-4096}"',
    'export BANZ_SUFFIX_DRAFT="${BANZ_SUFFIX_DRAFT:-1}"',
    'export BANZ_BDF2_ADAPT_ENABLE="${BANZ_BDF2_ADAPT_ENABLE:-1}"',
    'export BANZ_BDF2_MAX_KV="${BANZ_BDF2_MAX_KV:-4096}"',
    'export BANZ_BATCHED_DFLASH2_SERVE="${BANZ_BATCHED_DFLASH2_SERVE:-1}"',
    'export BANZ_BATCHED_DFLASH2_MAX_B="${BANZ_BATCHED_DFLASH2_MAX_B:-2}"',
    'export BANZ_MIXED_KEEP_DF2="${BANZ_MIXED_KEEP_DF2:-0}"',
    'export BANZ_MOE_ECB_EARLY="${BANZ_MOE_ECB_EARLY:-1}"',
    'export BANZ_QWEN4_MAX_C5_ENTRIES="${BANZ_QWEN4_MAX_C5_ENTRIES:-40}"',
    'export BANZ_QWEN4_MAX_C5_MIB="${BANZ_QWEN4_MAX_C5_MIB:-64}"',
    'export BANZ_PREFIX_CACHE_SLOTS="${BANZ_PREFIX_CACHE_SLOTS:-512}"',
)
_DSV41_WRAPPER_ENV_LINES: Tuple[str, ...] = (
    "# Proven MoE + MLA + Engram Day-1 speed stack (zero-alloc small-tail batched ovf, dual-bank 12-bank/24-tile MME attn, 2-group MT barriers, SRPF, async FP32 RS+AG, prefix reuse).",
    'export BANZ_CHAIN_MT_BARRIER="${BANZ_CHAIN_MT_BARRIER:-1}"',
    'export BANZ_DSV41_BATCH_STEP="${BANZ_DSV41_BATCH_STEP:-1}"',
    'export BANZ_DSV41_BUCKETS="${BANZ_DSV41_BUCKETS:-1,8,24,32,48,64,96,128,512,2048}"',
    'export BANZ_DSV41_CONC_PREFILL_BUDGET="${BANZ_DSV41_CONC_PREFILL_BUDGET:-512}"',
    'export BANZ_DSV41_SUFFIX_DRAFT="${BANZ_DSV41_SUFFIX_DRAFT:-1}"',
    'export BANZ_DSV41_GOODPUT_K="${BANZ_DSV41_GOODPUT_K:-1}"',
    'export BANZ_DSV41_NEXTN="${BANZ_DSV41_NEXTN:-auto}"',
    'export BANZ_DSV41_SRPF="${BANZ_DSV41_SRPF:-1}"',
    'export BANZ_DSV41_SHARED_BUCKET_ARENA="${BANZ_DSV41_SHARED_BUCKET_ARENA:-1}"',
    'export BANZ_DSV41_COMPACT_MOE_MME="${BANZ_DSV41_COMPACT_MOE_MME:-1}"',
    'export BANZ_DSV41_COMPACT_MOE_ARENA="${BANZ_DSV41_COMPACT_MOE_ARENA:-1}"',
    'export BANZ_DSV41_COMPACT_MOE_M="${BANZ_DSV41_COMPACT_MOE_M:-128}"',
    'export BANZ_DSV41_COMPACT_MOE_ASYNC="${BANZ_DSV41_COMPACT_MOE_ASYNC:-1}"',
    'export BANZ_DSV41_BATCH_OVF="${BANZ_DSV41_BATCH_OVF:-1}"',
    'export BANZ_DSV41_MME_ATTN="${BANZ_DSV41_MME_ATTN:-1}"',
    'export BANZ_DSV41_MME_ATTN_MAX_CH="${BANZ_DSV41_MME_ATTN_MAX_CH:-24576}"',
    'export BANZ_DSV41_SHARED_MME_ATTN="${BANZ_DSV41_SHARED_MME_ATTN:-1}"',
    'export BANZ_DSV41_SWZ_WEIGHTS="${BANZ_DSV41_SWZ_WEIGHTS:-1}"',
    'export BANZ_DSV41_FP32_RS_AG="${BANZ_DSV41_FP32_RS_AG:-1}"',
    'export BANZ_DSV41_ASYNC_FFN_AR="${BANZ_DSV41_ASYNC_FFN_AR:-1}"',
    'export BANZ_DSV41_ASYNC_FFN_AR_MIN_BYTES="${BANZ_DSV41_ASYNC_FFN_AR_MIN_BYTES:-131072}"',
    'export BANZ_DSV41_ASYNC_IDX_AR="${BANZ_DSV41_ASYNC_IDX_AR:-1}"',
    'export BANZ_DSV41_WB_AR="${BANZ_DSV41_WB_AR:-1}"',
    'export BANZ_DSV41_ROCE_MIN_BYTES="${BANZ_DSV41_ROCE_MIN_BYTES:-65536}"',
    'export BANZ_DSV41_PREFIX_REUSE="${BANZ_DSV41_PREFIX_REUSE:-1}"',
    'export BANZ_DSV41_ACTIVE_IDX_SLOTS="${BANZ_DSV41_ACTIVE_IDX_SLOTS:-1}"',
    'export BANZ_DSV41_SKIP_SLOT_ZERO="${BANZ_DSV41_SKIP_SLOT_ZERO:-1}"',
    'export BANZ_DSV41_MERGE_ROUTED_RUNS="${BANZ_DSV41_MERGE_ROUTED_RUNS:-1}"',
    'export BANZ_DSV41_SHARED_ENGRAM="${BANZ_DSV41_SHARED_ENGRAM:-1}"',
    'export BANZ_DSV41_ENGRAM_THREADS="${BANZ_DSV41_ENGRAM_THREADS:-16}"',
    'export BANZ_DSV41_MTP_MAX_SLOTS="${BANZ_DSV41_MTP_MAX_SLOTS:-24}"',
    'export BANZ_DSV41_CHAIN_SLAB_MIB="${BANZ_DSV41_CHAIN_SLAB_MIB:-200}"',
    "# Opt-in ready Day-1 hardware acceleration flags (default OFF until silicon-proven; set to 1 to activate).",
    'export BANZ_DSV41_MME_IDX="${BANZ_DSV41_MME_IDX:-0}"',
    'export BANZ_DSV41_FP8_MME="${BANZ_DSV41_FP8_MME:-0}"',
    'export BANZ_DSV41_VMOE="${BANZ_DSV41_VMOE:-0}"',
    'export BANZ_DSV41_DENSE_FP8="${BANZ_DSV41_DENSE_FP8:-0}"',
    'export BANZ_DSV41_DENSE_FP8_INPLACE="${BANZ_DSV41_DENSE_FP8_INPLACE:-0}"',
    'export BANZ_DSV41_ROCE_KSOB="${BANZ_DSV41_ROCE_KSOB:-0}"',
)


def render_deploy_wrapper_sh(spec: Dict[str, Any], plan: Dict[str, Any]) -> str:
    """Render a ready-to-run Apache-2.0 POSIX bash runner wrapper script (pure LF)."""
    slug = _slugify_model_id(str(plan.get("slug") or plan.get("model_id") or "model"))
    tp = int(plan["tp"])
    traits = plan["arch_traits"]
    runner_bin = plan["runner_binary_hint"]
    runner_name = Path(runner_bin).name
    accepted = _accepted_levers_for_runner(runner_bin)
    active = _filter_runner_levers(plan["runner_levers"], accepted)
    upper_slug = _NON_UPPER_ALNUM_RE.sub("_", slug.upper()).strip("_") or "MODEL"
    default_kv = min(int(traits.get("max_position_embeddings") or 131072), 262144 if tp >= 4 else 131072)
    default_mods = _resolve_wrapper_default_modules(spec, tp)

    safe_model_id = _sanitize_comment_token(plan.get("model_id", slug))
    safe_attn = _sanitize_comment_token(traits.get("attention_kind", "Causal"))
    safe_rec = _sanitize_comment_token(traits.get("recurrent_kind", "NONE"))
    safe_drafter = _sanitize_comment_token(traits.get("selected_drafter", "off"))
    use_lm_head_fp8 = bool(plan.get("lm_head_fp8_143", plan.get("levers", {}).get("lm_head_fp8_143", False)))
    spec_drafters = {
        str(d).lower()
        for d in (((spec.get("decode_loop") or {}).get("speculation") or {}).get("supported_drafters") or [])
    }
    emit_dflash2_dir = runner_name != UNIFIED_RUNNER_NAME and (
        safe_drafter == "dflash2"
        or (traits.get("decode_loop_kind") == "Speculative" and "dflash2" in spec_drafters)
    )

    lines: List[str] = [
        "#!/usr/bin/env bash",
        "# SPDX-License-Identifier: Apache-2.0",
        f"# Auto-generated by tools/banz_forge.py lever-plan (Wave-8 profile, TP{tp}).",
        f"# ModelSpec: {safe_model_id} | attn={safe_attn} rec={safe_rec} "
        f"moe={bool(traits.get('moe_enabled'))} mhc={bool(traits.get('residual_mhc'))} drafter={safe_drafter}",
        "# Pure architecture-driven defaults; permanent locks: INT4 KV, full FP8 weights, reasoning_effort=high.",
        "set -euo pipefail",
        'export LD_LIBRARY_PATH="/mnt/fastmodels/banz-f1/build/cmake:/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}"',
        "export SCAL_DISABLE_HOST_WAIT_LOG=1",
        'export BANZ_PREFIX_CACHE_MIB="${BANZ_PREFIX_CACHE_MIB:-4096}"',
        'export BANZ_PREFIX_L2_NVME_DIR="${BANZ_PREFIX_L2_NVME_DIR:-}"',
        'export BANZ_PREFIX_L2_NVME_GIB="${BANZ_PREFIX_L2_NVME_GIB:-0}"',
        'export BANZ_SUFFIX_LOOKUP_SPEC="${BANZ_SUFFIX_LOOKUP_SPEC:-1}"',
        'export BANZ_HORIZ_MME_FUSION="${BANZ_HORIZ_MME_FUSION:-1}"',
        'export BANZ_GROUP_EQUAL_WAITS="${BANZ_GROUP_EQUAL_WAITS:-1}"',
        'export BANZ_INLINE_FIRST_BOX="${BANZ_INLINE_FIRST_BOX:-1}"',
        'export BANZ_CHAIN_SINGLE_OP="${BANZ_CHAIN_SINGLE_OP:-1}"',
        'export BANZ_CHAIN_TURBO="${BANZ_CHAIN_TURBO:-1}"',
        'export BANZ_CHAIN_MME_B2B="${BANZ_CHAIN_MME_B2B:-1}"',
        'export BANZ_CHAIN_BATCH_CCB="${BANZ_CHAIN_BATCH_CCB:-1}"',
        'export BANZ_CHAIN_DELTA_COMPACTION="${BANZ_CHAIN_DELTA_COMPACTION:-1}"',
        'export BANZ_CHAIN_HOST_SPILL="${BANZ_CHAIN_HOST_SPILL:-1}"',
        'export BANZ_DSV41_ROCE_SINGLE_LINK_BYTES="${BANZ_DSV41_ROCE_SINGLE_LINK_BYTES:-262144}"',
        "# Auto-mount 512 MiB SCAL host_shared pool when available (0 HBM cost -> 712 MiB chain pool, 0 evictions).",
        'if [ -z "${BANZ_DSV41_SCAL_CFG:-}" ] && [ -f "/mnt/fastmodels/banz-f1/deploy/dsv41/scal-ep4-direct.json" ]; then',
        '  export BANZ_DSV41_SCAL_CFG="/mnt/fastmodels/banz-f1/deploy/dsv41/scal-ep4-direct.json"',
        "fi",
        "# NO-GO env lock: keep host 4-way striped sampler (BANZ_GLM53_DEVICE_SAMPLER=1 proven slower).",
        "unset BANZ_GLM53_DEVICE_SAMPLER || true",
        "",
    ]
    if plan.get("direct_defaults", {}).get("enabled"):
        key = _DIRECT_ENV[runner_name]
        lines.append(f'export {key}="${{{key}:-1}}"')
    if runner_name == "banz_qwen4_runner":
        lines.extend(_QWEN4_WRAPPER_ENV_LINES)
    if bool(traits.get("engram_enabled")) or safe_attn == "mla" or runner_name == "banz_dsv41_runner":
        lines.extend(_DSV41_WRAPPER_ENV_LINES)
    if (plan.get("env_locks") or {}).get("BANZ_QWEN4_HC_WDOWN_SPLIT2") == "1":
        lines.append('export BANZ_QWEN4_HC_WDOWN_SPLIT2="${BANZ_QWEN4_HC_WDOWN_SPLIT2:-1}"')
    fw_v13_eligible = (
        bool(((plan.get("wave16_lever_plan") or {}).get("wave_mme_arc_op9") or {}).get("eligible"))
        and "wave_mme_fp8_moe" in accepted
        and "wave_mme_arc_op9" in accepted
    )
    if fw_v13_eligible:
        lines.extend(_render_fw_v13_auto_mount_block(runner_name, plan, accepted))

    lines.extend(_render_module_guard_block(runner_name, upper_slug, tp, default_mods, default_kv=default_kv))
    lines.append(f'DRAFTER="${{BANZ_{upper_slug}_DRAFTER:-{safe_drafter}}}"')
    if emit_dflash2_dir:
        lines.extend([
            "# DFlash2 drafting requires --dflash2-dir <path>; set BANZ_<MODEL>_DFLASH2_DIR to activate.",
            f'DFLASH2_DIR="${{BANZ_{upper_slug}_DFLASH2_DIR:-}}"',
            "DFLASH2_ARGS=()",
            'if [ -n "${DFLASH2_DIR}" ]; then',
            '  DFLASH2_ARGS=(--dflash2-dir "${DFLASH2_DIR}")',
            "fi",
        ])
    lines.append("")

    enabled_exp = list(plan.get("enabled_experimental_levers") or [])
    if plan.get("requires_allow_experimental") and enabled_exp:
        safe_exp = ", ".join(_sanitize_comment_token(x) for x in enabled_exp)
        lines.append(
            f"# --allow-experimental required for enabled experimental lever(s): {safe_exp} (until Wave 8 promotion)."
            if runner_name == "banz_glm53_runner"
            else f"# Enabled experimental lever(s) ({safe_exp}) accepted via {runner_name} permissive registry delegation."
        )

    cmd_args: List[str] = [f"exec {runner_bin}", *_render_runner_base_cmd_args(runner_name, slug, tp, plan)]
    _append_wrapper_lever_args(cmd_args, runner_name, active, accepted, lm_head_cli=("on" if use_lm_head_fp8 else "off"))
    if emit_dflash2_dir:
        cmd_args.append('  ${DFLASH2_ARGS[@]+"${DFLASH2_ARGS[@]}"}')
    if fw_v13_eligible:
        cmd_args.append('  ${FW_V13_ARGS[@]+"${FW_V13_ARGS[@]}"}')

    lines.extend(f"{item} \\" for item in cmd_args)
    lines.append('  "$@"')
    return forge_layouts.finish_wrapper("\n".join(lines) + "\n", spec)


def print_lever_plan_report(plan: Dict[str, Any]) -> None:
    t = plan["arch_traits"]
    kg = plan["kernel_gap_summary"]
    print(f"=== BANZ FORGE LEVER-PLAN: {plan['model_id']} (TP{plan['tp']}) ===")
    _print_roofline(plan["roofline"])
    print(f"  Direct defaults : {plan['direct_defaults']['enabled']}")
    print(
        f"  Arch Traits     : attn={t['attention_kind']} (mla={t['is_mla']}, h_kv={t['num_kv_heads']}) "
        f"sparse={t['sparse_indexer_kind']} rec={t['recurrent_kind']} moe={t['moe_enabled']} "
        f"mhc={t['residual_mhc']} engram={t['engram_enabled']} decode={t['decode_loop_kind']}"
    )
    print(f"  Drafter         : {t['selected_drafter']} (native_mtp={t['native_mtp_layers']}, adaptive={plan['levers']['adaptive_spec_depth']})")
    print(f"  Runner Hint     : {plan['runner_binary_hint']} (allow_experimental={plan['requires_allow_experimental']})")
    print(f"  MME Cache Hint  : {plan['mme_plan_hint']} ({plan['mme_bucket_profile']}, {plan['mme_p7_bucket_count']} buckets)")
    print(
        f"  Kernel Map      : {kg['covered_count']}/{kg['total_required']} on-disk "
        f"(pending={kg['pending_count']}, missing={kg['missing_count']}, catalog={plan['elf_catalog_total']} ELFs)"
    )
    print(
        f"  Lever Counts    : canonical={len(plan['levers'])} (strict_production safe), "
        f"tp1_runner={len(plan['tp1_runner_levers'])}, tp4_runner={len(plan['tp4_runner_levers'])}, "
        f"nogo_locks={len(plan['nogo_locks'])}, policy_locks={len(plan['policy_locks'])}"
    )
    apl = plan["auto_profile_lookup"]
    print(f"  Lookup Snippet  : format={apl['format']} v{apl['schema_version']} (decode={apl['decode_count']}, prefill={apl['prefill_count']})")


# ---------------------------------------------------------------------------
# Pretty Printing Helpers
# ---------------------------------------------------------------------------

def print_inspect_report(spec: Dict[str, Any], arch_family: str, gap: Dict[str, Any], schema_errors: List[str]) -> None:
    arch = spec["architecture"]
    prims = spec["primitives"]
    print(f"=== BANZ FORGE INSPECT: {spec['model_id']} ===")
    _print_roofline(analyze_spec_roofline(spec))
    print(f"  Detected Family : {arch_family} -> {spec['family']}")
    print(f"  HF Reference    : model_type={spec['hf_reference'].get('model_type')} quant={spec['hf_reference'].get('quantization')}")
    print(f"  Dimensions      : L={arch['num_hidden_layers']} H={arch['hidden_size']} V={arch['vocab_size']} MaxCtx={arch['max_position_embeddings']}")
    print(f"  Primitives      : Norm={prims['norm']} | Mixers={prims['token_mixer']} | FFN={prims['ffn']}")
    print(f"                    Engram={prims['engram']} | Residual={prims['residual']} | Decode={prims['decode_loop']}")
    print(f"  Sharding        : supported_tp={spec['sharding']['supported_tp']} default_tp={spec['sharding']['default_tp']} ep={spec['sharding']['ep_mode']}")
    if "levers" in spec:
        lv = spec["levers"]
        rlv = spec.get("runner_levers", {})
        print(
            f"  Auto-Levers     : canonical={len(lv)} runner={len(rlv)} "
            f"drafter={lv.get('drafter_mode')} kv={lv.get('kv_mode')} "
            f"fp8_dense={lv.get('dense_fp8_143')} fp8_lm={lv.get('lm_head_fp8_143')} "
            f"nogo_locked={len(PROVEN_NOGO_LEVERS)}"
        )
    print(f"  Schema Check    : {'PASS (0 errors)' if not schema_errors else f'FAIL ({len(schema_errors)} errors)'}")
    for err in schema_errors:
        print(f"    [SCHEMA ERR] {err}")

    print(
        f"\n--- Kernel Gap Diff ({gap['covered_count']}/{gap['total_required']} on-disk, "
        f"pending={gap.get('pending_count', 0)}, missing={gap['missing_count']}, "
        f"catalog={gap.get('on_disk_c_count', 0)}/{gap.get('elf_catalog_total', ELF_CATALOG_TOTAL)} ELFs) ---"
    )
    for item in gap["covered"]:
        print(f"  [OK]      {item['op']:<22s} -> {item['kernel']:<32s} ({item['description']})")
    for item in gap.get("pending", []):
        print(f"  [PENDING] {item['op']:<22s} -> {item['kernel']:<32s} ({item.get('note', item['description'])})")
    for item in gap["missing"]:
        print(f"  [MISSING] {item['op']:<22s} -> {item['kernel']:<32s} ({item['description']})")
    if "card_gap" in gap:
        import banz_card_gap  # hook (B7): the kernel list above is coarse, this is the card answer

        print("\n".join(banz_card_gap.format_card_gap(gap["card_gap"])))


def print_mme_report(plan: Dict[str, Any]) -> None:
    print(f"=== BANZ FORGE MME-PLAN: {plan['model_id']} ===")
    _print_roofline(plan["roofline"])
    print(f"  TP Degrees          : {plan['tp_degrees']}")
    print(f"  M Buckets           : {plan['m_buckets']}")
    print(f"  Unique MME Shapes   : {plan['unique_shape_count']} (est CPU bake: {plan['estimated_cpu_bake_seconds']:.2f}s)")
    # Group by (K, N, dtype) to keep terminal table concise and readable
    grouped: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    for s in plan["shapes"]:
        gk = (s["k"], s["n"], s["dtype"])
        if gk not in grouped:
            grouped[gk] = {"roles": set(), "tps": set(), "ms": set()}
        grouped[gk]["roles"].update(s["roles"])
        grouped[gk]["tps"].update(s["tp_degrees"])
        grouped[gk]["ms"].add(s["m"])
    print(f"  Unique (K,N,dtype)  : {len(grouped)}")
    print(f"  {'K':>6s}  {'N':>7s}  {'DType':<8s}  {'TPs':<10s}  Roles")
    for (k, n, dt), info in sorted(grouped.items()):
        tps = ",".join(str(t) for t in sorted(info["tps"]))
        roles = ", ".join(sorted(info["roles"]))
        print(f"  {k:6d}  {n:7d}  {dt:<8s}  {tps:<10s}  {roles}")


def print_turbo_report(plan: Dict[str, Any]) -> None:
    t1 = plan["tier1_synthetic_2layer"]
    t2 = plan["tier2_real_weight_parity_l0_l1"]
    print(f"=== BANZ FORGE TURBO-PLAN: {plan['model_id']} (TP{plan['tp']}, {plan['num_hidden_layers']}L) ===")
    _print_roofline(plan["roofline"])
    print("\n[Tier 1] 2-Layer Synthetic Speed-of-Light Harness")
    print(f"  Representative Layers : {', '.join(t1['representative_labels'])}")
    print(f"  Est HBM / Rank (2L)   : ~{t1['estimated_hbm_per_rank_gib']:.2f} GiB  (Full model: ~{t1['full_model_hbm_per_rank_gib']:.2f} GiB/rank)")
    print(f"  Extrapolation Mult    : x{t1['extrapolation_multiplier']:.3f}  ({t1['extrapolation_formula']})")

    print("\n[Tier 2] 5-Second Real-Weight Parity (Embed + Layers 0..1 + Norm + LM Head)")
    if t2["index_available"]:
        print(f"  Shards Needed         : {t2['required_shard_count']} / {t2['total_shards']} ({t2['shard_reduction_ratio']}x fewer shards)")
        if t2["estimated_subset_gib"] is not None:
            print(f"  Est Subset Size       : ~{t2['estimated_subset_gib']:.2f} GiB")
        for sf in t2["required_shards"]:
            print(f"    - {sf}")
    else:
        print(f"  {t2['note']}")

    print("\n[Tier 3] Resident-Weight Hot-Reload Checklist")
    for step in plan["tier3_resident_hot_reload_checklist"]:
        print(f"  {step}")


# ---------------------------------------------------------------------------
# Item #15: OCP MXFP4 / FP4 SRAM Weight Unpack Packing & Validation (pure stdlib)
# ---------------------------------------------------------------------------

FP4_E2M1_TABLE: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
FP4_E2M1_MAX_ABS: float = 6.0
FP4_BLOCK_SIZE: int = 32
FP4_SRAM_TILE_K: int = 256
FP4_GAUDI2_SRAM_USABLE_BYTES: int = 50329600


def decode_e2m1_nibble(nibble: int) -> float:
    return FP4_E2M1_TABLE[nibble & 0x0F]


def quantize_e2m1_nibble(val: float) -> int:
    """IEEE round-to-nearest-even quantizer into 4-bit OCP E2M1 nibble (clamped at +/-6.0)."""
    if math.isnan(val):
        return 0
    sign = 0x08 if math.copysign(1.0, val) < 0.0 else 0x00
    ax = abs(val)
    if ax <= 0.25:
        mag = 0
    elif ax < 0.75:
        mag = 1
    elif ax <= 1.25:
        mag = 2
    elif ax < 1.75:
        mag = 3
    elif ax <= 2.50:
        mag = 4
    elif ax < 3.50:
        mag = 5
    elif ax <= 5.00:
        mag = 6
    else:
        mag = 7
    if mag == 0:
        return 0
    return sign | mag


def decode_ue8m0_f32(e: int) -> float:
    e = e & 0xFF
    if e == 255:
        return float("nan")
    return math.ldexp(1.0, e - 127)


def compute_ue8m0_for_amax(amax: float, has_nan: bool = False, preserve_nan: bool = True) -> int:
    """Optimal OCP MX UE8M0 exponent: 0 for all-zero blocks, 255 for NaN, smallest e with 6*2^(e-127)>=amax."""
    if has_nan:
        return 255 if preserve_nan else 254
    if not math.isfinite(amax):
        return 254
    if amax <= 0.0:
        return 0
    e = int(math.ceil(math.log2(amax / FP4_E2M1_MAX_ABS))) + 127
    e = max(0, min(254, e))
    while e < 254 and math.ldexp(FP4_E2M1_MAX_ABS, e - 127) < amax:
        e += 1
    return e


def pack_mxfp4_block32(values: Sequence[float], preserve_nan: bool = True) -> Tuple[bytes, int]:
    """Pack 32 float weights into 16 linear-interleaved bytes + 1 UE8M0 shared exponent byte."""
    if len(values) != FP4_BLOCK_SIZE:
        raise ValueError(f"pack_mxfp4_block32 expects 32 elements, got {len(values)}")
    has_nan = False
    amax = 0.0
    for v in values:
        if math.isnan(v):
            has_nan = True
        else:
            av = abs(v)
            if av > amax:
                amax = av
    ue8m0 = compute_ue8m0_for_amax(amax, has_nan=has_nan, preserve_nan=preserve_nan)
    if ue8m0 == 255:
        return bytes(16), 255
    inv_scale = math.ldexp(1.0, 127 - ue8m0)
    out = bytearray(16)
    for j in range(16):
        q0 = quantize_e2m1_nibble(values[2 * j] * inv_scale)
        q1 = quantize_e2m1_nibble(values[2 * j + 1] * inv_scale)
        out[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
    return bytes(out), ue8m0


def unpack_mxfp4_block32(packed_16b: bytes, ue8m0: int) -> List[float]:
    """Decode 16 packed E2M1 bytes + 1 UE8M0 byte into 32 FP32-equivalent Python floats."""
    if len(packed_16b) != 16:
        raise ValueError(f"unpack_mxfp4_block32 expects 16 bytes, got {len(packed_16b)}")
    ue8m0 &= 0xFF
    if ue8m0 == 255:
        return [float("nan")] * FP4_BLOCK_SIZE
    scale = math.ldexp(1.0, ue8m0 - 127)
    out: List[float] = []
    for b in packed_16b:
        out.append(decode_e2m1_nibble(b & 0x0F) * scale)
        out.append(decode_e2m1_nibble(b >> 4) * scale)
    return out


def fp8_143_to_f32(code: int) -> float:
    """Decode Gaudi 2 `fp8_143` (IEEE E4M3, bias 7, max normal 240.0) to float."""
    code &= 0xFF
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 3) & 0x0F
    mant = code & 0x07
    if exp == 15:
        return (sign * float("inf")) if mant == 0 else float("nan")
    if exp == 0:
        return sign * math.ldexp(float(mant), -9)
    return sign * math.ldexp(1.0 + mant * 0.125, exp - 7)


def mxfp4_nibble_to_fp8_143_exact(u: int, eb: int, ess: int) -> int:
    """Bit-exact Python mirror of `fp4_mxfp4_tile_to_fp8` in `kernels/src/fp4_to_fp8_unpack_sram.c`."""
    eb &= 0xFF
    ess &= 0xFF
    if eb == 255:
        return 0x7F
    sign = (u & 0x08) << 4
    mag = u & 0x07
    if mag == 0:
        return sign
    base_exp = (0, 6, 7, 7, 8, 8, 9, 9)[mag]
    m3 = (0, 0, 0, 4, 0, 4, 0, 4)[mag]
    shift = max(-20, min(5, eb - ess))
    e_raw = base_exp + shift
    if e_raw >= 1:
        mag_code = (e_raw << 3) | m3
    elif e_raw == 0:
        mag_code = 4 + (m3 >> 1)
    elif e_raw == -1:
        mag_code = 2 + (m3 >> 2)
    elif e_raw == -2:
        mag_code = 1 + (m3 >> 2)
    elif e_raw == -3:
        mag_code = m3 >> 2
    else:
        mag_code = 0
    return sign | mag_code


def pack_mxfp4_matrix_kn(
    weights_kn: Sequence[float],
    k: int,
    n: int,
    pad_k_256: bool = True,
    preserve_nan: bool = True,
) -> Dict[str, Any]:
    """Pack column-major `[K, N]` floats into MXFP4 HBM buffers for `fp4_to_fp8_unpack_sram.o` Mode 1."""
    if k <= 0 or n <= 0:
        raise ValueError(f"Invalid matrix shape K={k}, N={n}")
    if len(weights_kn) != k * n:
        raise ValueError(f"Expected {k * n} elements for [{k}, {n}], got {len(weights_kn)}")
    k_padded = ((k + FP4_SRAM_TILE_K - 1) // FP4_SRAM_TILE_K) * FP4_SRAM_TILE_K if pad_k_256 else k
    if k_padded % FP4_BLOCK_SIZE != 0:
        raise ValueError(f"K={k_padded} must be divisible by {FP4_BLOCK_SIZE}")

    k_blk32 = k_padded // FP4_BLOCK_SIZE
    packed_w = bytearray()
    scales = bytearray()
    for col in range(n):
        base = col * k
        col_vals = list(weights_kn[base : base + k])
        if k_padded > k:
            col_vals.extend([0.0] * (k_padded - k))
        for b in range(k_blk32):
            p16, ue = pack_mxfp4_block32(col_vals[b * 32 : (b + 1) * 32], preserve_nan=preserve_nan)
            packed_w.extend(p16)
            scales.append(ue)

    hbm_raw = len(packed_w) + len(scales)
    bf16_bytes = k_padded * n * 2
    fp8_bytes = k_padded * n + ((k_padded + 127) // 128) * ((n + 127) // 128) * 4
    return {
        "k_orig": k,
        "k_padded": k_padded,
        "n": n,
        "num_tiles_k": k_padded // FP4_SRAM_TILE_K,
        "packed_w": bytes(packed_w),
        "scales_ue8m0": bytes(scales),
        "hbm_packed_w_bytes": len(packed_w),
        "hbm_scales_bytes": len(scales),
        "hbm_total_bytes": hbm_raw,
        "effective_bits_per_weight": round((hbm_raw * 8.0) / float(k_padded * n), 4),
        "compression_vs_fp8": round(fp8_bytes / float(hbm_raw), 4),
        "compression_vs_bf16": round(bf16_bytes / float(hbm_raw), 4),
    }


def _unpack_mxfp4_tile(
    packed_w: bytes,
    tsc: bytes,
    pw_tile_off: int,
    out_fp8: bytearray,
    fp8_tile_off: int,
) -> float:
    fin = [e for e in tsc if e < 255]
    if not fin:
        e_ss = 1
        super_scale = float("nan")
    else:
        e_max = max(fin)
        e_ss = (e_max - 5) if e_max > 5 else 1
        super_scale = math.ldexp(1.0, e_ss - 127)
    for b in range(8):
        eb = tsc[b]
        for j in range(16):
            bv = packed_w[pw_tile_off + b * 16 + j]
            out_fp8[fp8_tile_off + b * 32 + 2 * j] = mxfp4_nibble_to_fp8_143_exact(bv & 0x0F, eb, e_ss)
            out_fp8[fp8_tile_off + b * 32 + 2 * j + 1] = mxfp4_nibble_to_fp8_143_exact(bv >> 4, eb, e_ss)
    return super_scale


def unpack_mxfp4_to_fp8_sram(
    packed_w: bytes, scales_ue8m0: bytes, k_padded: int, n: int
) -> Tuple[bytes, List[float]]:
    """Bit-exact Python reference mirror of `fp4_to_fp8_unpack_sram.o` Mode 1."""
    if k_padded <= 0 or n <= 0 or k_padded % FP4_SRAM_TILE_K != 0:
        raise ValueError(f"k_padded={k_padded} must be positive multiple of 256 and n={n} > 0")
    num_tiles = k_padded // FP4_SRAM_TILE_K
    if len(packed_w) != (k_padded // 2) * n:
        raise ValueError(f"packed_w length mismatch: got {len(packed_w)}, expected {(k_padded // 2) * n}")
    if len(scales_ue8m0) != (k_padded // 32) * n:
        raise ValueError(f"scales length mismatch: got {len(scales_ue8m0)}, expected {(k_padded // 32) * n}")

    out_fp8 = bytearray(k_padded * n)
    out_ss: List[float] = []
    k_half = k_padded // 2
    k_blk = k_padded // 32
    for col in range(n):
        pw_off = col * k_half
        sc_off = col * k_blk
        fp8_off = col * k_padded
        for t in range(num_tiles):
            tsc = scales_ue8m0[sc_off + t * 8 : sc_off + (t + 1) * 8]
            out_ss.append(_unpack_mxfp4_tile(packed_w, tsc, pw_off + t * 128, out_fp8, fp8_off + t * 256))
    return bytes(out_fp8), out_ss


def _score_mxfp4_vs_reference(
    fp8_bytes: bytes,
    ss_list: Sequence[float],
    ref_weights_kn: Sequence[float],
    k_padded: int,
    *,
    n: int,
    k_orig: int,
) -> Dict[str, float]:
    num_tiles = k_padded // FP4_SRAM_TILE_K
    dot = norm_r = norm_d = sq_err = max_abs_err = 0.0
    cnt = 0
    for col in range(n):
        for r in range(k_orig):
            ref_v = float(ref_weights_kn[col * k_orig + r])
            if not math.isfinite(ref_v):
                continue
            ss = ss_list[col * num_tiles + (r // FP4_SRAM_TILE_K)]
            dec_v = fp8_143_to_f32(fp8_bytes[col * k_padded + r]) * ss
            err = abs(dec_v - ref_v)
            if err > max_abs_err:
                max_abs_err = err
            sq_err += err * err
            dot += ref_v * dec_v
            norm_r += ref_v * ref_v
            norm_d += dec_v * dec_v
            cnt += 1
    rmse = math.sqrt(sq_err / cnt) if cnt > 0 else 0.0
    cos = (dot / math.sqrt(norm_r * norm_d)) if (norm_r > 0.0 and norm_d > 0.0) else 1.0
    return {
        "rmse": round(rmse, 6),
        "max_abs_err": round(max_abs_err, 6),
        "cosine_similarity": round(cos, 6),
    }


def validate_mxfp4_pack(
    packed_w: bytes,
    scales_ue8m0: bytes,
    k_padded: int,
    n: int,
    *,
    ref_weights_kn: Optional[Sequence[float]] = None,
    k_orig: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate MXFP4 HBM buffers against `fp4_to_fp8_unpack_sram.o` Mode 1 contract & optional reference."""
    errors: List[str] = []
    if k_padded <= 0 or n <= 0 or k_padded % FP4_SRAM_TILE_K != 0:
        errors.append(f"k_padded={k_padded} must be positive multiple of 256 and n={n} > 0")
    exp_pw = (k_padded // 2) * n
    exp_sc = (k_padded // 32) * n
    if len(packed_w) != exp_pw:
        errors.append(f"packed_w byte length {len(packed_w)} != expected {exp_pw}")
    if len(scales_ue8m0) != exp_sc:
        errors.append(f"scales_ue8m0 byte length {len(scales_ue8m0)} != expected {exp_sc}")

    metrics: Dict[str, Any] = {
        "valid": len(errors) == 0,
        "errors": errors,
        "k_padded": k_padded,
        "n": n,
        "num_tiles_k": k_padded // FP4_SRAM_TILE_K if k_padded > 0 else 0,
        "nan_scale_blocks": sum(1 for e in scales_ue8m0 if e == 255),
        "zero_scale_blocks": sum(1 for e in scales_ue8m0 if e == 0),
        "effective_bits_per_weight": round(((len(packed_w) + len(scales_ue8m0)) * 8.0) / max(1, k_padded * n), 4),
    }
    if not errors and ref_weights_kn is not None:
        ko = k_orig if k_orig is not None else k_padded
        fp8_bytes, ss_list = unpack_mxfp4_to_fp8_sram(packed_w, scales_ue8m0, k_padded, n)
        metrics.update(_score_mxfp4_vs_reference(fp8_bytes, ss_list, ref_weights_kn, k_padded, n=n, k_orig=ko))
    return metrics


def compute_fp4_weight_plan(spec: Dict[str, Any], tp: int = 4) -> Dict[str, Any]:
    """Compute HBM weight footprint & decode bandwidth savings for `--quant fp4` MXFP4 SRAM unpack."""
    arch = spec.get("architecture", {}) if isinstance(spec.get("architecture"), dict) else {}
    dims = spec.get("dimensions", {}) if isinstance(spec.get("dimensions"), dict) else {}
    ffn = dims.get("ffn", {}) if isinstance(dims.get("ffn"), dict) else {}
    ffn_moe = ffn.get("moe", {}) if isinstance(ffn.get("moe"), dict) else {}
    flat_moe = dims.get("moe", {}) if isinstance(dims.get("moe"), dict) else {}
    sched = spec.get("layer_schedule", {}) if isinstance(spec.get("layer_schedule"), dict) else {}

    def _first_int(candidates: Sequence[Any], default: int) -> int:
        for val in candidates:
            if val is not None:
                return int(val)
        return default

    # [W12-Audit P1-5] Prefer schema-v1 keys (`architecture.*`, `dimensions.ffn.moe.*`,
    # `layer_schedule.ffn_moe_layers`), falling back to legacy flat keys only when absent.
    n_layers = _first_int(
        (arch.get("num_hidden_layers"), dims.get("num_layers"), spec.get("num_hidden_layers")),
        1,
    )
    hidden = _first_int(
        (arch.get("hidden_size"), dims.get("hidden_size"), spec.get("hidden_size")),
        4096,
    )
    vocab = _first_int(
        (arch.get("vocab_size"), dims.get("vocab_size"), spec.get("vocab_size")),
        154880,
    )
    n_experts = _first_int(
        (
            ffn_moe.get("n_routed_experts"),
            ffn_moe.get("num_routed_experts"),
            flat_moe.get("num_routed_experts"),
            flat_moe.get("n_routed_experts"),
        ),
        0,
    )
    moe_inter = _first_int(
        (ffn_moe.get("moe_intermediate_size"), flat_moe.get("moe_intermediate_size")),
        0,
    )
    shared_inter = _first_int(
        (
            ffn_moe.get("shared_intermediate_size"),
            flat_moe.get("shared_intermediate_size"),
            moe_inter if moe_inter > 0 else None,
        ),
        0,
    )
    dense_inter = _first_int(
        (ffn.get("dense_intermediate_size"), dims.get("intermediate_size"), spec.get("intermediate_size")),
        hidden * 4,
    )
    n_shared = _first_int(
        (
            ffn_moe.get("n_shared_experts"),
            ffn_moe.get("num_shared_experts"),
            flat_moe.get("num_shared_experts"),
            flat_moe.get("n_shared_experts"),
        ),
        0,
    )

    if "ffn_moe_layers" in sched and isinstance(sched["ffn_moe_layers"], list):
        moe_layers = len(sched["ffn_moe_layers"])
    elif "moe_layer_indices" in dims and isinstance(dims["moe_layer_indices"], list):
        moe_layers = len(dims["moe_layer_indices"])
    else:
        moe_layers = n_layers if n_experts > 0 else 0

    if "ffn_dense_layers" in sched and isinstance(sched["ffn_dense_layers"], list):
        dense_layers = len(sched["ffn_dense_layers"])
    else:
        dense_layers = max(0, n_layers - moe_layers)

    # Estimate linear projection parameter counts (excluding embeddings/norms).
    attn_params_per_layer = 4 * hidden * hidden
    dense_ffn_params = dense_layers * 3 * hidden * dense_inter
    moe_ffn_params = moe_layers * (
        n_experts * 3 * hidden * moe_inter + n_shared * 3 * hidden * shared_inter
    )
    total_linear_params = n_layers * attn_params_per_layer + dense_ffn_params + moe_ffn_params
    embed_lm_params = 2 * vocab * hidden

    mxfp4_bytes = int(total_linear_params * 4.25 / 8.0) + embed_lm_params * 2
    fp8_bytes = int(total_linear_params * 8.0625 / 8.0) + embed_lm_params * 2
    bf16_bytes = (total_linear_params + embed_lm_params) * 2
    gib = float(1024 ** 3)
    tp_eff = max(1, int(tp))
    return {
        "roofline": analyze_spec_roofline(spec),
        "quant_mode": "mxfp4_e2m1_block32",
        "tpc_unpack_kernel_fp8_sram": "fp4_to_fp8_unpack_sram.o",
        "tpc_unpack_kernel_bf16_sram": "banz_mxfp4_weight_unpack_sram.o",
        "tpc_unpack_mode": 1,
        "effective_bits_per_weight": 4.25,
        "estimated_linear_params_b": round(total_linear_params / 1e9, 3),
        "mxfp4_total_gib": round(mxfp4_bytes / gib, 2),
        "fp8_total_gib": round(fp8_bytes / gib, 2),
        "bf16_total_gib": round(bf16_bytes / gib, 2),
        "tp": tp_eff,
        "mxfp4_per_rank_gib": round((mxfp4_bytes / tp_eff) / gib, 2),
        "fp8_per_rank_gib": round((fp8_bytes / tp_eff) / gib, 2),
        "hbm_saving_vs_fp8": round(fp8_bytes / max(1, mxfp4_bytes), 3),
        "hbm_saving_vs_bf16": round(bf16_bytes / max(1, mxfp4_bytes), 3),
        "fits_gaudi2_96gb_per_rank": (mxfp4_bytes / tp_eff) < (88.0 * gib),
    }


def _pack_one_safetensors_tensor_fp4(
    fh: Any,
    data_base: int,
    tname: str,
    meta: Dict[str, Any],
    *,
    out_dir: Path,
    validate: bool,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], int]:
    dtype = str(meta.get("dtype", "")).upper()
    shape = [int(d) for d in meta.get("shape", [])]
    offs = meta.get("data_offsets", [0, 0])
    if dtype not in ("BF16", "F16", "F32") or len(shape) != 2:
        return (None, {"name": tname, "dtype": dtype, "shape": shape, "reason": "non_2d_or_dtype"}, 0)
    if any(pat in tname.lower() for pat in _ORACLE_DENSE_NEVER):
        return (None, {"name": tname, "dtype": dtype, "shape": shape, "reason": "kept_high_precision"}, 0)

    rows_n, cols_k = shape[0], shape[1]
    fh.seek(data_base + int(offs[0]))
    raw = fh.read(int(offs[1]) - int(offs[0]))
    floats = _oracle_decode_floats(raw, dtype)
    pack_res = pack_mxfp4_matrix_kn(floats, k=cols_k, n=rows_n, pad_k_256=True)
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", tname)
    pw_file = out_dir / f"{safe_stem}.fp4"
    sc_file = out_dir / f"{safe_stem}.scales"
    pw_file.write_bytes(pack_res["packed_w"])
    sc_file.write_bytes(pack_res["scales_ue8m0"])
    entry: Dict[str, Any] = {
        "name": tname,
        "src_dtype": dtype,
        "shape_nk": [rows_n, cols_k],
        "k_padded": pack_res["k_padded"],
        "num_tiles_k": pack_res["num_tiles_k"],
        "packed_w_file": pw_file.name,
        "scales_file": sc_file.name,
        "packed_w_sha256": hashlib.sha256(pack_res["packed_w"]).hexdigest(),
        "scales_sha256": hashlib.sha256(pack_res["scales_ue8m0"]).hexdigest(),
        "hbm_total_bytes": pack_res["hbm_total_bytes"],
        "effective_bits_per_weight": pack_res["effective_bits_per_weight"],
        "compression_vs_fp8": pack_res["compression_vs_fp8"],
        "compression_vs_bf16": pack_res["compression_vs_bf16"],
    }
    if validate:
        entry["validation"] = validate_mxfp4_pack(
            pack_res["packed_w"],
            pack_res["scales_ue8m0"],
            pack_res["k_padded"],
            rows_n,
            ref_weights_kn=floats,
            k_orig=cols_k,
        )
    return (entry, None, len(raw))


def _pack_safetensors_shard_fp4(
    st_path: Path,
    out_dir: Path,
    *,
    validate: bool,
    remaining: Optional[int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int, bool]:
    packed: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    orig_bytes = fp4_bytes = 0
    all_valid = True
    hdr, data_base = _oracle_read_st_header(st_path)
    with st_path.open("rb") as fh:
        for tname in sorted(k for k in hdr if k != "__metadata__"):
            if remaining is not None and len(packed) >= remaining:
                break
            entry, skip_rec, orig_nb = _pack_one_safetensors_tensor_fp4(
                fh, data_base, tname, hdr[tname], out_dir=out_dir, validate=validate
            )
            if skip_rec is not None:
                skipped.append(skip_rec)
                continue
            if entry is not None:
                if validate and not entry["validation"]["valid"]:
                    all_valid = False
                packed.append(entry)
                orig_bytes += orig_nb
                fp4_bytes += entry["hbm_total_bytes"]
    return (packed, skipped, orig_bytes, fp4_bytes, all_valid)


def pack_safetensors_dir_fp4(
    hf_model_dir: Path,
    out_dir: Path,
    validate: bool = True,
    max_tensors: int = 0,
) -> Dict[str, Any]:
    """Pack 2D floating-point weight tensors from safetensors into MXFP4 `.fp4`/`.scales` + manifest."""
    st_files = sorted(hf_model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No *.safetensors files found in {hf_model_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    packed_entries: List[Dict[str, Any]] = []
    skipped_entries: List[Dict[str, Any]] = []
    total_orig_bytes = total_fp4_bytes = 0
    all_valid = True

    for st_path in st_files:
        rem = (max_tensors - len(packed_entries)) if max_tensors > 0 else None
        if rem is not None and rem <= 0:
            break
        pk, sk, orig_b, fp4_b, ok = _pack_safetensors_shard_fp4(st_path, out_dir, validate=validate, remaining=rem)
        packed_entries.extend(pk)
        skipped_entries.extend(sk)
        total_orig_bytes += orig_b
        total_fp4_bytes += fp4_b
        all_valid = all_valid and ok

    manifest: Dict[str, Any] = {
        "format": "banz_mxfp4_sram_pack_v1",
        "quant_mode": "mxfp4_e2m1_block32",
        "tpc_kernel": "fp4_to_fp8_unpack_sram.o",
        "tpc_mode": 1,
        "source_dir": str(hf_model_dir),
        "packed_tensor_count": len(packed_entries),
        "skipped_tensor_count": len(skipped_entries),
        "total_orig_bytes": total_orig_bytes,
        "total_fp4_bytes": total_fp4_bytes,
        "overall_compression_ratio": round(total_orig_bytes / max(1, total_fp4_bytes), 4),
        "all_valid": all_valid,
        "tensors": packed_entries,
        "skipped": skipped_entries,
    }
    manifest_path = out_dir / "fp4_manifest.json"
    _write_json_lf(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


# ---------------------------------------------------------------------------
# Built-in Comprehensive Self-Test (`--self-test`)
# ---------------------------------------------------------------------------

def _eval_and_report_selftest_spec(
    spec: Dict[str, Any],
    tp_list: Sequence[int],
    turbo_tp: int,
    *,
    kernels_dir: Path,
    schema_path: Path,
    weight_index: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    errs = validate_spec_against_schema(spec, schema_path=schema_path)
    gap = compute_kernel_gap_diff(spec, kernels_dir=kernels_dir)
    mme = build_mme_plan(spec, tp_list)
    turbo = build_turbo_plan(spec, tp=turbo_tp, weight_index=weight_index)
    return (errs, gap, mme, turbo)


def _log_selftest_spec_failure(errs: Sequence[str], gap: Dict[str, Any]) -> None:
    for e in errs:
        print(f"    schema error: {e}")
    if gap["missing"]:
        print(f"    missing kernels: {gap['missing']}")


_SELFTEST_SYNTHETIC_CASES: Tuple[Tuple[str, Dict[str, Any], Dict[str, Any], str], ...] = (
    (
        "glm5_next_synthetic",
        {
            "architectures": ["Glm5NextForConditionalGeneration"],
            "model_type": "glm5_next",
            "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]},
            "text_config": {
                "model_type": "glm5_next_text",
                "hidden_size": 4096, "num_hidden_layers": 45, "vocab_size": 154880,
                "max_position_embeddings": 1048576, "rms_norm_eps": 1e-5,
                "num_attention_heads": 64, "num_key_value_heads": 64, "head_dim": 0,
                "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 256,
                "qk_rope_head_dim": 0, "v_head_dim": 256, "mla_use_nope": True,
                "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
                "mhc": True, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
                "intermediate_size": 12288, "moe_intermediate_size": 2048,
                "n_routed_experts": 288, "n_shared_experts": 1, "num_experts_per_tok": 8,
                "first_k_dense_replace": 3, "scoring_func": "sigmoid", "topk_method": "noaux_tc",
                "routed_scaling_factor": 2.5, "swiglu_limit": 10.0, "num_nextn_predict_layers": 1,
                "linear_attn_config": {
                    "num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0,
                    "kda_layers": [i for i in range(45) if i % 4 != 3],
                    "full_attn_layers": [i for i in range(45) if i % 4 == 3],
                },
            },
        },
        {
            "metadata": {"total_size": 328_000_000_000},
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001-of-00062.safetensors",
                "lm_head.weight": "model-00001-of-00062.safetensors",
                "model.language_model.layers.0.input_layernorm.weight": "model-00002-of-00062.safetensors",
                "model.language_model.layers.1.input_layernorm.weight": "model-00003-of-00062.safetensors",
                "model.language_model.layers.20.mlp.gate.weight": "model-00030-of-00062.safetensors",
            },
        },
        "glm5_next",
    ),
    (
        "deepseek_v4_engram_synthetic",
        {
            "architectures": ["DeepseekV4ForCausalLM"],
            "model_type": "deepseek_v4_engram",
            "hidden_size": 5120, "num_hidden_layers": 40, "vocab_size": 129280,
            "max_position_embeddings": 262144, "num_attention_heads": 64, "num_key_value_heads": 64,
            "q_lora_rank": 1280, "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
            "v_head_dim": 128, "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
            "mhc": True, "hc_mult": 4, "n_routed_experts": 384, "n_shared_experts": 1,
            "num_experts_per_tok": 8, "moe_intermediate_size": 2304, "scoring_func": "sigmoid",
            "engram_config": {"enabled": True, "layers": [1, 14], "head_dim": 256},
            "quantization_config": {"quant_method": "mxfp4"},
        },
        {"metadata": {"total_size": 210_000_000_000}, "weight_map": {"model.layers.0.self_attn.q_a_proj.weight": "s1.safetensors", "engram.tables.1.weight": "s9.safetensors"}},
        "deepseek_v4",
    ),
    (
        "qwen_engram_synthetic",
        {
            "architectures": ["Qwen3NextEngramForCausalLM"],
            "model_type": "qwen3_next_engram",
            "hidden_size": 4096, "num_hidden_layers": 16, "vocab_size": 151936,
            "max_position_embeddings": 262144, "num_attention_heads": 32, "num_key_value_heads": 4,
            "head_dim": 128, "n_routed_experts": 128, "n_shared_experts": 1, "num_experts_per_tok": 8,
            "moe_intermediate_size": 1536, "scoring_func": "softmax",
            "layer_types": ["linear_attention" if i % 4 != 3 else "full_attention" for i in range(16)],
            "engram_config": {"enabled": True, "layers": [2, 10], "head_dim": 128},
        },
        {"metadata": {"total_size": 80_000_000_000}, "weight_map": {"model.layers.0.norm.weight": "q1.safetensors"}},
        "qwen",
    ),
    (
        "diffusion_gemma_synthetic",
        {
            "architectures": ["GemmaBlockDiffusionForMaskedLM"],
            "model_type": "gemma3_block_diffusion",
            "hidden_size": 3840, "num_hidden_layers": 12, "vocab_size": 262144,
            "max_position_embeddings": 131072, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 256, "intermediate_size": 15360, "hidden_act": "gelu_pytorch_tanh",
            "sliding_window": 1024, "tie_word_embeddings": True,
            "block_diffusion_config": {"block_size": 32, "mask_token_id": 262143, "confidence_threshold": 0.90},
        },
        {"metadata": {"total_size": 24_000_000_000}, "weight_map": {"model.layers.0.self_attn.q_proj.weight": "g1.safetensors"}},
        "gemma",
    ),
    (
        "minimax_m3_synthetic",
        {
            "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
            "model_type": "minimax_m3_vl",
            "quantization_config": {"quant_method": "compressed-tensors", "provider": "auto-round", "fp8_dtype_flavor": "float8_e4m3fnuz"},
            "text_config": {
                "hidden_size": 6144, "num_hidden_layers": 60, "vocab_size": 200064,
                "max_position_embeddings": 1048576, "num_attention_heads": 64, "num_key_value_heads": 4,
                "head_dim": 128, "use_gemma_norm": True, "use_qk_norm": True, "qk_norm_type": "per_head",
                "hidden_act": "swigluoai", "swiglu_alpha": 1.702, "swiglu_limit": 7.0,
                "dense_intermediate_size": 12288, "intermediate_size": 3072, "shared_intermediate_size": 3072,
                "num_local_experts": 128, "num_experts_per_tok": 4, "n_shared_experts": 1,
                "scoring_func": "sigmoid", "use_routing_bias": True, "routed_scaling_factor": 2.0,
                "moe_layer_freq": [0, 0, 0] + [1] * 57, "num_mtp_modules": 7,
                "sparse_attention_config": {
                    "use_sparse_attention": True, "sparse_index_dim": 128, "sparse_num_index_heads": 4,
                    "sparse_topk_blocks": 16, "sparse_block_size": 128,
                    "sparse_attention_freq": [0, 0, 0] + [1] * 57,
                },
            },
        },
        {"metadata": {"total_size": 441_000_000_000}, "weight_map": {"language_model.lm_head.weight": "m1.safetensors", "language_model.model.layers.0.mlp.up_proj.weight": "m1.safetensors", "language_model.model.layers.1.mlp.up_proj.weight": "m2.safetensors"}},
        "minimax",
    ),
    (
        "llama3_synthetic",
        {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 4096, "num_hidden_layers": 32, "vocab_size": 128256,
            "max_position_embeddings": 131072, "num_attention_heads": 32, "num_key_value_heads": 8,
            "intermediate_size": 14336, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
        },
        {"metadata": {"total_size": 16_000_000_000}, "weight_map": {"model.layers.0.self_attn.q_proj.weight": "l1.safetensors"}},
        "llama",
    ),
    (
        "ernie55_flash_synthetic",
        {
            "architectures": ["Ernie55FlashForCausalLM"],
            "model_type": "ernie5_5_flash",
            "hidden_size": 4096, "num_hidden_layers": 43, "vocab_size": 201216,
            "max_position_embeddings": 1048576, "num_attention_heads": 64, "num_key_value_heads": 64,
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
            "v_head_dim": 128, "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
            "mhc": True, "hc_mult": 4, "n_routed_experts": 512, "n_shared_experts": 1,
            "num_experts_per_tok": 10, "moe_intermediate_size": 1024, "first_k_dense_replace": 1,
            "quantization_config": {"quant_method": "mxfp4"},
        },
        {"metadata": {"total_size": 220_000_000_000}, "weight_map": {"model.layers.0.self_attn.q_a_proj.weight": "e1.safetensors"}},
        "ernie5_5_flash",
    ),
    (
        "mimo_v26_flash_synthetic",
        {
            "architectures": ["MiMoV2FlashForCausalLM"],
            "model_type": "mimo_v2_flash",
            "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 151936,
            "max_position_embeddings": 1048576, "num_attention_heads": 64, "num_key_value_heads": 8,
            "head_dim": 128, "sliding_window": 128, "n_routed_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048, "dense_intermediate_size": 16384, "first_k_dense_replace": 1,
            "num_mtp_modules": 5, "quantization_config": {"quant_method": "mxfp4"},
        },
        {"metadata": {"total_size": 170_000_000_000}, "weight_map": {"model.layers.0.self_attn.q_proj.weight": "mi1.safetensors"}},
        "mimo_v2_flash",
    ),
)

_SELFTEST_QWEN4_CFG: Dict[str, Any] = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "quantization_config": {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["model.language_model.layers.0.linear_attn.in_proj_qkv"],
        "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
    },
    "text_config": {
        "model_type": "qwen4_moe_text",
        "hidden_size": 2048, "num_hidden_layers": 40, "vocab_size": 248320,
        "max_position_embeddings": 1048576, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 256, "attention_output_gate": True,
        "linear_num_value_heads": 32, "linear_num_key_heads": 16,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "hc_count": 4, "hc_lowrank": 256,
        "indexer_budget": 2048, "indexer_n_heads": 4, "indexer_n_kv_heads": 1, "indexer_head_dim": 128,
        "mtp_num_hidden_layers": 1, "ple_layer_ids": [2],
        "rope_parameters": {
            "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
            "mrope_interleaved": True, "mrope_section": [11, 11, 10],
        },
        "layer_types": ["linear_attention" if i % 4 != 3 else "full_attention" for i in range(40)],
        "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512, "n_shared_experts": 1,
    },
}

_SELFTEST_QWEN4_WIDX: Dict[str, Any] = {
    "metadata": {"total_size": 60_156_564_986},
    "weight_map": {
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": "s1.safetensors",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "s2.safetensors",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": "s2.safetensors",
    },
}


def _selftest_synthetic_cases(kernels_dir: Path, schema_path: Path) -> int:
    failures = 0
    for name, cfg, widx, expected_fam in _SELFTEST_SYNTHETIC_CASES:
        spec, fam = build_model_spec(f"/synthetic/{name}", cfg, widx)
        errs, gap, mme, turbo = _eval_and_report_selftest_spec(
            spec, [1, 2, 4, 8], 4, kernels_dir=kernels_dir, schema_path=schema_path, weight_index=widx
        )
        t1, t2 = turbo["tier1_synthetic_2layer"], turbo["tier2_real_weight_parity_l0_l1"]
        ok = (
            fam == expected_fam
            and not errs
            and gap["missing_count"] == 0
            and mme["unique_shape_count"] > 0
            and any("lm_head_shortlist_32k" in s["roles"] for s in mme["shapes"])
            and all(s["trans_a"] == 0 and s["trans_b"] == 1 for s in mme["shapes"])
            and t1["extrapolation_multiplier"] == round(spec["architecture"]["num_hidden_layers"] / 2.0, 3)
            and t2["required_shard_count"] >= 1
        )
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:<30s} fam={fam:<11s} schema_err={len(errs)} "
            f"kernels={gap['covered_count']}/{gap['total_required']} "
            f"mme_shapes={mme['unique_shape_count']:3d} "
            f"t1_hbm={t1['estimated_hbm_per_rank_gib']:.2f}GiB t2_shards={t2['required_shard_count']}"
        )
        if not ok:
            failures += 1
            _log_selftest_spec_failure(errs, gap)
    return failures


def _verify_shipped_spec_extra(spec_name: str, spec: Dict[str, Any], mme: Dict[str, Any]) -> bool:
    if spec_name == "deepseek_v4_engram.json":
        w13_ns = {s["n"] for s in mme["shapes"] if "moe_expert_w13_gate_up" in s["roles"]}
        w2_ks = {s["k"] for s in mme["shapes"] if "moe_expert_w2_down" in s["roles"]}
        req_ops = required_ops_for_spec(spec)
        return (w13_ns == {4608}) and (w2_ks == {2304}) and {"mxfp4_weight_unpack", "dsa_kpool_topk", "int4_kv_quant"}.issubset(req_ops)
    if spec_name == "diffusion_gemma.json":
        return {s["dtype"] for s in mme["shapes"] if "dense_ffn_gate_up" in s["roles"]} == {"BF16", "FP8_143"}
    if spec_name == "qwen_engram.json":
        q_dts = {s["dtype"] for s in mme["shapes"] if "attn_q_proj" in s["roles"]}
        return (q_dts == {"BF16"}) and ("causal_conv1d" in required_ops_for_spec(spec))
    if spec_name == "glm53_flash.json":
        all_roles = {r for s in mme["shapes"] for r in s["roles"]}
        kvb_dts = {s["dtype"] for s in mme["shapes"] if "mla_kv_b_proj" in s["roles"]}
        rtr_dts = {s["dtype"] for s in mme["shapes"] if "moe_router_gate" in s["roles"]}
        return (
            "recurrent_gate_proj" not in all_roles
            and {"recurrent_b_proj", "recurrent_f_a_g_a_proj", "recurrent_f_b_g_b_proj"}.issubset(all_roles)
            and kvb_dts == {"BF16"}
            and rtr_dts == {"FP32"}
        )
    if spec_name == "qwen4_35b_a3b.json":
        mme18 = build_mme_plan(spec, [1], exact_18_buckets=True)
        return (
            len(mme18["m_buckets"]) == 18
            and {s["n"] for s in mme18["shapes"] if "recurrent_in_proj_qkv" in s["roles"]} == {8192}
            and {s["n"] for s in mme18["shapes"] if "recurrent_in_proj_a_b" in s["roles"]} == {32}
            and {s["n"] for s in mme18["shapes"] if "qsa_indexer_qk_proj" in s["roles"]} == {640}
            and {s["dtype"] for s in mme18["shapes"] if "moe_router_gate" in s["roles"]} == {"FP32"}
            and "attn_output_gate" in required_ops_for_spec(spec)
        )
    return True


def _selftest_shipped_specs(kernels_dir: Path, schema_path: Path) -> int:
    models_dir = REPO_ROOT / "models"
    if not models_dir.is_dir():
        return 0
    failures = 0
    for sp in sorted(models_dir.glob("*.json")):
        if sp.name == "schema.json":
            continue
        spec = json.loads(sp.read_text(encoding="utf-8"))
        errs, gap, mme, turbo = _eval_and_report_selftest_spec(
            spec, spec["sharding"]["supported_tp"], spec["sharding"]["default_tp"],
            kernels_dir=kernels_dir, schema_path=schema_path,
        )
        ok = (not errs) and gap["missing_count"] == 0 and mme["unique_shape_count"] > 0
        ok = ok and _verify_shipped_spec_extra(sp.name, spec, mme)
        pend_tag = f"+{gap['pending_count']}pend" if gap.get("pending_count") else ""
        rep_l = turbo["tier1_synthetic_2layer"]["representative_layers"]
        print(
            f"  [{'PASS' if ok else 'FAIL'}] shipped:{sp.name:<23s} "
            f"schema_err={len(errs)} kernels={gap['covered_count']}/{gap['total_required']}{pend_tag} "
            f"mme_shapes={mme['unique_shape_count']:3d} rep_layers={rep_l}"
        )
        if not ok:
            failures += 1
            _log_selftest_spec_failure(errs, gap)
    return failures


def _pack_bf16_vals(vals: Sequence[float]) -> bytes:
    u32 = struct.unpack(f"<{len(vals)}I", struct.pack(f"<{len(vals)}f", *vals))
    return struct.pack(f"<{len(vals)}H", *(((v + 0x7FFF + ((v >> 16) & 1)) >> 16) for v in u32))


def _selftest_qwen4_and_oracle(schema_path: Path) -> Tuple[int, Dict[str, Any]]:
    failures = 0
    q4_spec, q4_fam = build_model_spec("/synthetic/qwen4_inspect", _SELFTEST_QWEN4_CFG, _SELFTEST_QWEN4_WIDX)
    q4_errs = validate_spec_against_schema(q4_spec, schema_path=schema_path)
    q4_ok = (
        q4_fam == "qwen"
        and not q4_errs
        and q4_spec["dimensions"]["engram_host_prefetch"]["enabled"] is True
        and q4_spec["dimensions"]["engram_host_prefetch"]["layers"] == [1]
        and q4_spec["dimensions"]["engram_host_prefetch"]["storage_dtype"] == "F8_E4M3"
        and q4_spec["dimensions"]["residual"]["kind"] == "mHC"
        and q4_spec["dimensions"]["residual"]["hc_mult"] == 4
        and q4_spec["dimensions"]["residual"]["hc_lowrank"] == 256
        and q4_spec["dimensions"]["attention"]["sparse_indexer"]["topk_tokens"] == 2048
        and q4_spec["dimensions"]["attention"]["rope"]["rotary_dim"] == 64
        and q4_spec["dimensions"]["attention"]["rope"]["interleaved"] is True
        and q4_spec["dimensions"]["attention"]["rope"]["mrope_section"] == [11, 11, 10]
        and q4_spec["dimensions"]["recurrent"]["num_key_heads"] == 16
        and q4_spec["decode_loop"]["speculation"]["native_mtp_layers"] == 1
        and "bf16_dense" in q4_spec["hf_reference"]["quantization"]
    )
    if not q4_ok:
        failures += 1
        print(f"  [FAIL] qwen4_inspect_heuristics errs={q4_errs}")

    if os.name == "nt":
        oracle_tmp = Path("C:/AI Test/Gemini Test/Temporary/worker_b1/forge_oracle_st")
    elif Path("/mnt/data2/Deletable Test").exists():
        oracle_tmp = Path("/mnt/data2/Deletable Test/gemini/worker_b1/forge_oracle_st")
    else:
        import tempfile as _tf
        oracle_tmp = Path(_tf.gettempdir()) / "banz_forge_oracle_st"
    oracle_tmp.mkdir(parents=True, exist_ok=True)

    fp8_exp_gate = bytearray([0x38] * (128 * 128))
    fp8_exp_gate[0], fp8_exp_gate[1], fp8_exp_gate[2], fp8_exp_gate[3] = 0x7E, 0xFE, 0x78, 0xFF
    st_items = {
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": ("BF16", [16], _pack_bf16_vals([0.02, -0.01] * 8)),
        "model.language_model.layers.0.linear_attn.norm.weight": ("BF16", [16], _pack_bf16_vals([0.98, 1.03] * 8)),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", [128, 64], b"\x00" * (128 * 64 * 2)),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": ("BF16", [64, 64], b"\x00" * (64 * 64 * 2)),
        "model.language_model.layers.0.linear_attn.conv1d.weight": ("BF16", [128, 1, 4], b"\x00" * (128 * 4 * 2)),
        "model.language_model.layers.0.linear_attn.A_log": ("F32", [8], b"\x00" * 32),
        "model.language_model.layers.0.linear_attn.dt_bias": ("BF16", [8], b"\x00" * 16),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": ("F8_E4M3", [128, 128], bytes(fp8_exp_gate)),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": ("F32", [1, 1], struct.pack("<f", 0.5)),
        "model.language_model.layers.0.mlp.experts.0.up_proj.weight": ("F8_E4M3", [128, 128], bytes([0x38] * (128 * 128))),
        "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale_inv": ("F32", [1, 1], struct.pack("<f", 0.5)),
        "lm_head.weight": ("BF16", [128, 64], b"\x00" * (128 * 64 * 2)),
    }
    st_hdr: Dict[str, Any] = {}
    st_pay = bytearray()
    for kn, (kdt, ksh, kraw) in st_items.items():
        st_hdr[kn] = {"dtype": kdt, "shape": ksh, "data_offsets": [len(st_pay), len(st_pay) + len(kraw)]}
        st_pay.extend(kraw)
    st_hb = json.dumps(st_hdr, separators=(",", ":")).encode("utf-8")
    (oracle_tmp / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(st_hb)) + st_hb + bytes(st_pay))
    (oracle_tmp / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe_text", "num_experts": 8, "num_experts_per_tok": 2}),
        encoding="utf-8",
    )
    orep = run_oracle(oracle_tmp, sample_fp8_blocks=16)
    o_norms = {e["name"]: e["detected"] for e in orep["norms"]["tensors"]}
    o_f8 = orep["fp8_ocp_exp15_scan"]["hbm"]
    o_pair_kinds = {g["kind"] for g in orep["fusable_gap0_pairs"]["groups"]}
    oracle_ok = (
        o_norms.get("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight") == "gemma_1p"
        and o_norms.get("model.language_model.layers.0.linear_attn.norm.weight") == "plain_rmsnorm"
        and o_f8["blocks_scanned"] == 2
        and o_f8["blocks_with_exp15"] == 1
        and o_f8["finite_exp15_bytes"] == 3
        and o_f8["nan_bytes"] == 1
        and orep["bf16_dense_gemm"]["bytes"] == (128 * 64 + 64 * 64) * 2
        and {"gate_up", "gdn_qkvz"}.issubset(o_pair_kinds)
        and len(orep["conv1d_layouts"]) == 1
        and {"--ocp-to-g2-fp8", "--pretranspose-moe-n-fast", "--quant-dense-fp8", "--upcast-gdn-params"}.issubset(
            orep["recommended_pack_flags"]
        )
    )
    print(
        f"  [{'PASS' if oracle_ok else 'FAIL'}] oracle_diagnostics             "
        f"norms=1gemma+1plain exp15={o_f8['finite_exp15_bytes']}B "
        f"pairs={orep['fusable_gap0_pairs']['total_pairs']} flags={len(orep['recommended_pack_flags'])}"
    )
    if not oracle_ok:
        failures += 1
        print(f"    oracle_report={json.dumps(orep, indent=2)}")
    return (failures, q4_spec)


def _selftest_auto_levers_and_wave20(
    q4_spec: Dict[str, Any],
    kernels_dir: Path,
) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
    failures = 0
    inv = get_75_elf_inventory(kernels_dir=kernels_dir)
    q4_plan = recommend_lever_profile(q4_spec, tp=1, kernels_dir=kernels_dir)
    q4_renamed = json.loads(json.dumps(q4_spec))
    q4_renamed["model_id"] = "totally-unknown-xyz-42b"
    q4_renamed["family"] = "renamed_arch_tag"
    q4_renamed["hf_reference"]["model_type"] = "mystery_lm_v9"
    q4_renamed_plan = recommend_lever_profile(q4_renamed, tp=1, kernels_dir=kernels_dir)
    mme_p7 = build_mme_plan(q4_spec, [1], p7_buckets=True)
    apl = q4_plan["auto_profile_lookup"]
    has_lightning_src = (kernels_dir / "banz_lightning_attn_bf16.c").is_file()
    missing_opt_vars = max(0, len(RUNNER_VARIANT_KERNELS) - int(inv["runner_variant_on_disk_count"]))
    expected_c_src = ELF_CATALOG_TOTAL - int(not has_lightning_src) - missing_opt_vars
    expected_mapped = expected_c_src - len(NOGO_COMPANION_KERNELS) - int(inv["runner_variant_on_disk_count"])
    mm_lit_spec, mm_lit_fam = build_model_spec(
        "/synth/minimax-m3-1-flash",
        {
            "model_type": "minimax_m3", "architectures": ["MiniMaxForCausalLM"],
            "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512,
            "max_position_embeddings": 1048576, "layer_types": ["lightning_attention", "full_attention"],
        },
    )
    asym_spec, asym_fam = build_model_spec(
        "/synth/deepseek-v4-1-flash",
        {
            "model_type": "deepseek_v4", "architectures": ["DeepseekV4ForCausalLM"],
            "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
            "kv_lora_rank": 64, "q_lora_rank": 128, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32,
            "v_head_dim": 32, "vocab_size": 512, "n_routed_experts": 8, "num_experts_per_tok": 2,
            "prefill_num_experts_per_tok": 4, "decode_num_experts_per_tok": 2,
            "moe_intermediate_size": 128, "kv_cache_dtype": "pure3bit",
        },
        weight_index={"metadata": {"total_size": 480_000_000_000}, "weight_map": {}},
    )
    asym_mme = build_mme_plan(asym_spec, [8], p7_buckets=True)
    fam_checks_ok = (
        mm_lit_fam == "minimax"
        and mm_lit_spec["dimensions"]["recurrent"]["kind"] == "Lightning"
        and "recurrent_lightning" in required_ops_for_spec(mm_lit_spec)
        and asym_fam == "deepseek_v4"
        and get_phase_moe_topk(asym_spec["dimensions"]["ffn"]["moe"]) == (4, 2)
        and "moe_phase_m_buckets" in asym_mme
        and asym_spec["sharding"]["default_tp"] == 8
        and asym_spec["sharding"]["topology"]["hbm_total_gib"] == 768
        and len(asym_spec["sharding"]["topology"]["roce_pairs"]) == 28
        and detect_arch_family({"model_type": "ling_3_2_flash"}, {}) == "ling"
        and detect_arch_family({"model_type": "step3p5"}, {}) == "step3"
        and detect_arch_family({"model_type": "kimi_linear"}, {}) == "kimi_linear"
        and detect_arch_family({"model_type": "mistral_large_4"}, {}) == "mistral_large"
        and detect_arch_family({"model_type": "ministral"}, {}) == "ministral"
        and detect_arch_family({"model_type": "llama4"}, {}) == "llama4"
        and detect_arch_family({"model_type": "gemma4"}, {}) == "gemma4"
        and detect_arch_family({"model_type": "custom_modeling"}, {}) == "llama"
    )
    lever_plan_ok = (
        len(PENDING_KERNEL_PREREQS) == 0
        and inv["unaccounted_c_files"] == []
        and (inv["mapped_on_disk_count"] == expected_mapped if kernels_dir.is_dir() else True)
        and inv["nogo_companion_on_disk_count"] == 4
        and (inv["c_source_count"] == expected_c_src if kernels_dir.is_dir() else True)
        and fam_checks_ok
        and len(mme_p7["m_buckets"]) == 34 and mme_p7["m_buckets"][0] == 1 and mme_p7["m_buckets"][-1] == 4096
        and mme_p7["bucket_profile"] == "p7"
        and "levers" in q4_spec and "runner_levers" in q4_spec
        and q4_plan["levers"] == q4_renamed_plan["levers"]
        and q4_plan["tp1_runner_levers"] == q4_renamed_plan["tp1_runner_levers"]
        and q4_plan["tp4_runner_levers"] == q4_renamed_plan["tp4_runner_levers"]
        and q4_plan["levers"]["enforce_4bit_kv_policy"] is True
        and q4_plan["levers"]["dense_fp8_143"] is True and q4_plan["levers"]["lm_head_fp8_143"] is True
        and q4_plan["levers"]["reasoning_effort"] == "high" and q4_plan["levers"]["dynamic_edma_wd_ctxt"] is False
        and q4_plan["tp1_runner_levers"]["df2_draft_fused_kernel"] is True
        and q4_plan["tp1_runner_levers"]["df2_early_ov_fused"] is True
        and q4_plan["tp1_runner_levers"]["df2_draft_fused_norm"] is False
        and q4_plan["tp1_runner_levers"]["df2_topk_merge_oncard"] is False
        and q4_plan["tp1_runner_levers"]["hc_pre_mix_t8"] is False
        and q4_plan["tp1_runner_levers"]["prefill_fused_ops"] is False
        and q4_plan["tp1_runner_levers"]["prefill_pool_trim"] is False
        and q4_plan["tp1_runner_levers"]["system_prefix_checkpoint"] is True
        and q4_plan["tp1_runner_levers"]["prmoe_gu_swiglu_fp8"] is True
        and q4_plan["tp1_runner_levers"]["prmoe_f8mac_grp"] is False
        and apl["schema_version"] == 1 and apl["format"] == "banz_auto_profile_lookup"
        and all(0 <= e["k"] <= 16 and 256 <= e["chunk"] <= 8192 for e in apl["decode"].values())
        and q4_plan["deploy_wrapper_sh"].startswith("#!/usr/bin/env bash\n")
        and "\r" not in q4_plan["deploy_wrapper_sh"]
    )
    print(
        f"  [{'PASS' if lever_plan_ok else 'FAIL'}] auto_lever_plan_and_75_elf     "
        f"elfs={inv['mapped_on_disk_count']}+{inv['nogo_companion_on_disk_count']}/{inv['c_source_count']} "
        f"p7_m={len(mme_p7['m_buckets'])} nogo={len(q4_plan['nogo_locks'])} "
        f"rename_inv={q4_plan['levers'] == q4_renamed_plan['levers']}"
    )
    if not lever_plan_ok:
        failures += 1
        print(f"    inv={inv}")

    inv85 = get_85_elf_inventory(kernels_dir=kernels_dir)
    glm_spec = json.loads((REPO_ROOT / "models" / "glm53_flash.json").read_text(encoding="utf-8"))
    glm_plan = recommend_lever_profile(glm_spec, tp=4, kernels_dir=kernels_dir)
    w16_q4 = q4_plan.get("wave16_lever_plan") or {}
    w16_glm = glm_plan.get("wave16_lever_plan") or {}
    w16_mm = recommend_lever_profile(mm_lit_spec, tp=1, kernels_dir=kernels_dir).get("wave16_lever_plan") or {}
    expected_w23_here = ELF_CATALOG_TOTAL_W23 - max(
        0, len(RUNNER_VARIANT_KERNELS) - int(inv85["runner_variant_on_disk_count"])
    )
    glm_w_str = render_deploy_wrapper_sh(glm_spec, glm_plan)
    w16_ok = (
        inv85["wave16_missing"] == [] and inv85["wave16_unaccounted"] == []
        and inv85["wave16_mapped_on_disk_count"] == len(WAVE16_TPC_KERNELS)
        and inv85["total_c_source_count"] == expected_w23_here
        and inv85["catalog_85_complete"] is True
        and w16_q4.get("device_topk_sample", {}).get("recommended") is True
        and w16_q4.get("device_penalty_mask", {}).get("recommended") is True
        and w16_q4.get("device_penalty_mask", {}).get("default") is True
        and w16_q4.get("wave_mme_fp8_moe", {}).get("eligible") is True
        and w16_q4.get("wave_mme_fp8_moe", {}).get("dispatch_mode") == "single_ccb_sched_fence"
        and w16_q4.get("wave_mme_fp8_moe", {}).get("default") is False
        and w16_q4.get("wave_mme_arc_op9", {}).get("eligible") is True
        and w16_q4.get("wave_mme_arc_op9", {}).get("arc_fw") == "fw_v1.7"
        and w16_q4.get("wave_mme_arc_op9", {}).get("arc_abi_version") == 5
        and w16_q4.get("wave_mme_arc_op9", {}).get("default") is False
        and w16_q4.get("edma_sram_prefetch", {}).get("eligible") is True
        and w16_q4.get("edma_sram_prefetch", {}).get("default") is False
        and w16_glm.get("device_topk_sample", {}).get("recommended") is True
        and w16_glm.get("device_penalty_mask", {}).get("recommended") is True
        and w16_glm.get("device_penalty_mask", {}).get("default") is True
        and w16_glm.get("wave_mme_fp8_moe", {}).get("eligible") is True
        and w16_glm.get("wave_mme_arc_op9", {}).get("eligible") is True
        and w16_glm.get("wave_mme_arc_op9", {}).get("arc_fw") == "fw_v1.7"
        and w16_glm.get("wave_mme_arc_op9", {}).get("default") is False
        and w16_glm.get("dsa_ecb_ptr_swap", {}).get("eligible") is True
        and w16_glm.get("dsa_ecb_ptr_swap", {}).get("default") is True
        and w16_mm.get("device_topk_sample", {}).get("recommended") is True
        and w16_mm.get("device_penalty_mask", {}).get("recommended") is True
        and q4_plan["levers"].get("b2b_no_fence") is False
        and q4_plan["tp1_runner_levers"].get("b2b_no_fence") is False
        and q4_plan["tp1_runner_levers"].get("device_topk_sample") is True
        and q4_plan["tp1_runner_levers"].get("device_penalty_mask") is True
        and q4_plan["tp1_runner_levers"].get("wave_mme_fp8_moe") is False
        and q4_plan["tp1_runner_levers"].get("wave_mme_arc_op9") is False
        and q4_plan["tp1_runner_levers"].get("edma_sram_prefetch") is False
        and glm_plan["tp4_runner_levers"].get("device_topk_sample") is True
        and glm_plan["tp4_runner_levers"].get("device_penalty_mask") is False
        and glm_plan["tp4_runner_levers"].get("wave_mme_fp8_moe") is False
        and glm_plan["tp4_runner_levers"].get("wave_mme_arc_op9") is False
        and glm_plan["tp4_runner_levers"].get("dsa_ecb_ptr_swap") is True
        and WAVE16_EXPERIMENTAL_LEVERS.issubset(CANONICAL_EXPERIMENTAL_LEVERS)
        and "BANZ_ALLOW_MODULE_6" in render_deploy_wrapper_sh(q4_spec, q4_plan)
        and "BANZ_ALLOW_MODULE_6" in glm_w_str
        and 'MODULES="${BANZ_' in glm_w_str and ':-}"' in glm_w_str
        and ':-0,1,2,3}' not in glm_w_str
        and ':-0,1,2,3,4,5,7}' not in render_deploy_wrapper_sh(
            glm_spec, recommend_lever_profile(glm_spec, tp=8, kernels_dir=kernels_dir)
        )
    )
    print(
        f"  [{'PASS' if w16_ok else 'FAIL'}] wave20_85_elf_and_lever_plan  "
        f"elfs={inv85['total_c_source_count']}/{ELF_CATALOG_TOTAL_W23} "
        f"q4_wave_mme={w16_q4.get('wave_mme_fp8_moe', {}).get('dispatch_mode')} "
        f"arc_fw={w16_q4.get('wave_mme_arc_op9', {}).get('arc_fw')} "
        f"glm_dsa_swap={w16_glm.get('dsa_ecb_ptr_swap', {}).get('eligible')}"
    )
    if not w16_ok:
        failures += 1
    return (failures, q4_plan, glm_plan)


def _selftest_mxfp4_and_day1(
    q4_plan: Dict[str, Any],
    glm_plan: Dict[str, Any],
    kernels_dir: Path,
) -> int:
    failures = 0
    fp4_ref = [float((i % 15) - 7) * 0.25 for i in range(256 * 2)]
    fp4_pk = pack_mxfp4_matrix_kn(fp4_ref, k=256, n=2, pad_k_256=True)
    fp4_val = validate_mxfp4_pack(
        fp4_pk["packed_w"], fp4_pk["scales_ue8m0"], fp4_pk["k_padded"], 2, ref_weights_kn=fp4_ref, k_orig=256
    )
    fp4_ok = (
        fp4_val["valid"]
        and fp4_pk["effective_bits_per_weight"] == 4.25
        and fp4_val.get("cosine_similarity", 0.0) > 0.99
    )
    print(
        f"  [{'PASS' if fp4_ok else 'FAIL'}] mxfp4_sram_pack_validate        "
        f"bpw={fp4_pk['effective_bits_per_weight']} cos={fp4_val.get('cosine_similarity', 0.0):.6f} "
        f"vs_fp8={fp4_pk['compression_vs_fp8']}x"
    )
    if not fp4_ok:
        failures += 1

    dsv41_spec = json.loads((REPO_ROOT / "models" / "deepseek_v4_1_flash_1214.json").read_text(encoding="utf-8"))
    dsv41_wrap = recommend_lever_profile(dsv41_spec, tp=4, kernels_dir=kernels_dir)["deploy_wrapper_sh"]
    q4_wrap = q4_plan["deploy_wrapper_sh"]
    glm_wrap = glm_plan["deploy_wrapper_sh"]
    q4_tokens = (
        'BANZ_QWEN4_PREFILL_SLICE="${BANZ_QWEN4_PREFILL_SLICE:-4096}"',
        'BANZ_SUFFIX_DRAFT="${BANZ_SUFFIX_DRAFT:-1}"',
        'BANZ_BDF2_ADAPT_ENABLE="${BANZ_BDF2_ADAPT_ENABLE:-1}"',
        'BANZ_BDF2_MAX_KV="${BANZ_BDF2_MAX_KV:-4096}"',
        'BANZ_BATCHED_DFLASH2_MAX_B="${BANZ_BATCHED_DFLASH2_MAX_B:-2}"',
        'BANZ_PREFIX_L2_NVME_DIR="${BANZ_PREFIX_L2_NVME_DIR:-}"',
        'BANZ_PREFIX_L2_NVME_GIB="${BANZ_PREFIX_L2_NVME_GIB:-0}"',
        'BANZ_SUFFIX_LOOKUP_SPEC="${BANZ_SUFFIX_LOOKUP_SPEC:-1}"',
    )
    dsv41_tokens = (
        'BANZ_DSV41_CONC_PREFILL_BUDGET="${BANZ_DSV41_CONC_PREFILL_BUDGET:-512}"',
        'BANZ_DSV41_SUFFIX_DRAFT="${BANZ_DSV41_SUFFIX_DRAFT:-1}"',
        'BANZ_DSV41_GOODPUT_K="${BANZ_DSV41_GOODPUT_K:-1}"',
        'BANZ_DSV41_NEXTN="${BANZ_DSV41_NEXTN:-auto}"',
        'BANZ_DSV41_MTP_MAX_SLOTS="${BANZ_DSV41_MTP_MAX_SLOTS:-24}"',
        ",96,",
        'BANZ_DSV41_MME_IDX="${BANZ_DSV41_MME_IDX:-0}"',
        'BANZ_DSV41_FP8_MME="${BANZ_DSV41_FP8_MME:-0}"',
        'BANZ_DSV41_VMOE="${BANZ_DSV41_VMOE:-0}"',
        'BANZ_DSV41_DENSE_FP8="${BANZ_DSV41_DENSE_FP8:-0}"',
        'BANZ_DSV41_DENSE_FP8_INPLACE="${BANZ_DSV41_DENSE_FP8_INPLACE:-0}"',
        'BANZ_DSV41_ROCE_KSOB="${BANZ_DSV41_ROCE_KSOB:-0}"',
    )
    day1_ok = (
        len(CANONICAL_LEVERS_76) == 78
        and (CANONICAL_LEVERS_76 | CANONICAL_EXPERIMENTAL_LEVERS).issubset(ACCEPTED_LEVERS_UNIFIED)
        and glm_plan["tp4_runner_levers"].get("prefill_interleave_slice") == 512
        and "--lever prefill_interleave_slice=512" in glm_wrap
        and all(tok in q4_wrap for tok in q4_tokens)
        and all(tok in dsv41_wrap for tok in dsv41_tokens)
    )
    print(
        f"  [{'PASS' if day1_ok else 'FAIL'}] day1_levers_and_wrapper_caps    "
        f"slice={glm_plan['tp4_runner_levers'].get('prefill_interleave_slice')} "
        f"q4_slice=4096 df2_max_b=2 dsv41_levers={len(DAY1_DSV41_ENV_LEVERS)} "
        f"unified_acc={len(ACCEPTED_LEVERS_UNIFIED)}"
    )
    if not day1_ok:
        failures += 1
    return failures


def run_self_test(kernels_dir: Path = DEFAULT_KERNELS_DIR, schema_path: Path = DEFAULT_SCHEMA_PATH) -> int:
    """Verify inspect, schema conformance, Kernel Gap Diff, mme-plan, and turbo-plan."""
    print("=== BANZ FORGE SELF-TEST ===")
    failures = _selftest_synthetic_cases(kernels_dir, schema_path)
    failures += _selftest_shipped_specs(kernels_dir, schema_path)
    f_q4, q4_spec = _selftest_qwen4_and_oracle(schema_path)
    failures += f_q4
    f_w20, q4_plan, glm_plan = _selftest_auto_levers_and_wave20(q4_spec, kernels_dir)
    failures += f_w20
    failures += _selftest_mxfp4_and_day1(q4_plan, glm_plan, kernels_dir)
    print(f"=== SELF-TEST COMPLETE: {'ALL PASSED' if failures == 0 else f'{failures} FAILED'} ===")
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------

def _add_b7_subcommands(sub: Any) -> Dict[str, Any]:
    """Hook (B7): `card-gap` (tools/banz_card_gap.py) and `run` (tools/banz_forge_run.py).
    Returns command name -> handler(args, forge)."""
    import banz_card_gap
    import banz_forge_run

    banz_card_gap.add_card_gap_parser(sub)
    banz_forge_run.add_run_parser(sub)
    return {"card-gap": banz_card_gap.run_card_gap_cli, "run": banz_forge_run.run_cli}


def _build_cli_parser() -> Tuple[argparse.ArgumentParser, Dict[str, Any]]:
    parser = argparse.ArgumentParser(
        prog="banz_forge.py",
        description="Banz F1 Same-Day New-Model Forge CLI (inspect, mme-plan, lever-plan, turbo-plan, oracle)",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit tests across all model families")
    parser.add_argument("--kernels-dir", type=Path, default=DEFAULT_KERNELS_DIR, help="Path to kernels/src directory")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH, help="Path to models/schema.json")
    sub = parser.add_subparsers(dest="command")

    p_ins = sub.add_parser("inspect", help="Inspect HF checkpoint -> emit ModelSpec JSON + Kernel Gap Diff")
    p_ins.add_argument("hf_model_dir", help="Local path or user@host:/path or ssh://user@host/path")
    p_ins.add_argument("--ssh", default=None, help="Optional SSH host (e.g. user@gaudi-host)")
    p_ins.add_argument(
        "--quant", choices=("auto", "bf16", "fp8", "fp4", "mxfp4"), default="auto",
        help="Optional target quantization overlay (pass fp4/mxfp4 for MXFP4 SRAM weight plan)",
    )
    p_ins.add_argument("--out", type=Path, default=None, help="Optional output path for emitted ModelSpec JSON")
    p_ins.add_argument("--json", action="store_true", help="Print machine-readable JSON summary to stdout")

    p_mme = sub.add_parser("mme-plan", help="Enumerate unique Gaudi 2 MME GEMM shapes across TP1/2/4/8")
    p_mme.add_argument("spec_json", nargs="?", type=Path, default=None, help="Path to Banz F1 ModelSpec JSON")
    p_mme.add_argument(
        "--from-bnzw-manifest", type=Path, default=None,
        help="Derive exact post-sharding (K, N, dtype) MME shapes directly from a packed manifest.json + rank0.bnzw TOC",
    )
    p_mme.add_argument("--tp", default="1,2,4,8", help="Comma-separated TP degrees (default: 1,2,4,8)")
    p_mme.add_argument("--exact-18-buckets", action="store_true", help="Use exact 18 zero-padding M buckets (1..2048)")
    p_mme.add_argument("--p7", action="store_true", help="Use Pass-7 34 zero-padding M buckets (1..4096)")
    p_mme.add_argument("--m-buckets", default=None, help="Optional comma-separated custom M bucket list")
    p_mme.add_argument("--out", type=Path, default=None, help="Optional output path for mme_shapes.json")

    p_bake = sub.add_parser(
        "bake-mme",
        help="Pipeline inspect -> mme-plan --p7 -> shapes JSON -> banz_dump_mme --tp N --out {slug}_mme_tp{N}_p7.bzf1",
    )
    p_bake.add_argument("source", type=Path, help="HF model directory, config.json, or Banz F1 ModelSpec JSON")
    p_bake.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=None, help="TP degree (defaults to spec.sharding.default_tp)")
    p_bake.add_argument("--out-dir", type=Path, default=Path("."), help="Output directory for shapes JSON and default .bzf1")
    p_bake.add_argument(
        "--dump-mme-bin", type=Path, default=REPO_ROOT / "build" / "bin" / "banz_dump_mme",
        help="Path to banz_dump_mme executable",
    )
    p_bake.add_argument("--out", type=Path, default=None, help="Optional explicit output path for baked .bzf1 file")
    p_bake.add_argument("--dry-run", action="store_true", help="Write shapes JSON and print command without launching banz_dump_mme")
    p_bake.add_argument("--json", action="store_true", help="Print machine-readable JSON bake plan to stdout")

    p_lev = sub.add_parser(
        "lever-plan",
        help="Auto-select Wave-8 lever profile, 78-source ELF map, p7 MME hint, lookup snippet & deploy wrapper",
    )
    p_lev.add_argument("spec_json", type=Path, help="Path to Banz F1 ModelSpec JSON")
    p_lev.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=None, help="TP degree (defaults to spec.sharding.default_tp)")
    p_lev.add_argument(
        "--quant", choices=("auto", "bf16", "fp8", "fp4", "mxfp4"), default="auto",
        help="Optional target quantization overlay (pass fp4/mxfp4 to include MXFP4 SRAM unpack plan)",
    )
    p_lev.add_argument("--direct-defaults", action="store_true",
                       help="Enable direct decode only after a matching --parity-receipt passes")
    p_lev.add_argument("--parity-receipt", type=Path,
                       help="JSON with runner, tp, spec_sha256, passed, compared_tokens, mismatches and launch_count")
    p_lev.add_argument("--launch-count", type=int, help="Reject a measured per-step op count over budget")
    p_lev.add_argument("--emit-wrapper", type=Path, default=None, help="Write executable-ready bash wrapper script (pure LF)")
    p_lev.add_argument("--out", type=Path, default=None, help="Optional output path for lever_plan.json")
    p_lev.add_argument("--json", action="store_true", help="Print machine-readable JSON lever plan to stdout")

    p_turbo = sub.add_parser("turbo-plan", help="Generate 3-Tier Turbo Test Plan (2L synth, L0..1 parity, hot-reload)")
    p_turbo.add_argument("spec_json", type=Path, help="Path to Banz F1 ModelSpec JSON")
    p_turbo.add_argument("--tp", type=int, default=None, help="TP degree (defaults to spec.sharding.default_tp)")
    p_turbo.add_argument("--hf-dir", default=None, help="Optional HF model dir for Tier 2 safetensors shard lookup")
    p_turbo.add_argument("--ssh", default=None, help="Optional SSH host for reading remote model.safetensors.index.json")
    p_turbo.add_argument("--out", type=Path, default=None, help="Optional output path for turbo_plan.json")

    p_ora = sub.add_parser(
        "oracle",
        help="Fast Day-1 auto-diagnostics (Gemma +1 vs plain norms, OCP FP8 exp==15 scan, BF16 dense bytes, gap=0 pairs, conv1d)",
    )
    p_ora.add_argument("hf_model_dir", type=Path, help="Local path to HuggingFace safetensors directory")
    p_ora.add_argument("--sample-fp8-blocks", type=int, default=512, help="Number of [128,128] HBM F8_E4M3 blocks to scan (default: 512)")
    p_ora.add_argument("--max-norm-tensors", type=int, default=512, help="Max *norm*.weight tensors to inspect (0=all, default: 512)")
    p_ora.add_argument("--norm-sample-elems", type=int, default=512, help="Max elements read per norm tensor (0=all, default: 512)")
    p_ora.add_argument("--include-vision", action="store_true", help="Include multimodal vision tensors in norm/FP8/pair scans")
    p_ora.add_argument("--json", action="store_true", help="Print machine-readable JSON report to stdout")
    p_ora.add_argument("--out", type=Path, default=None, help="Optional output path for oracle JSON report")

    p_fp4 = sub.add_parser(
        "pack-fp4",
        help="Pack & validate 2D safetensors weights into OCP MXFP4 E2M1 block-32 format for fp4_to_fp8_unpack_sram.o",
    )
    p_fp4.add_argument("hf_model_dir", type=Path, help="Local path to HuggingFace safetensors directory")
    p_fp4.add_argument("--out-dir", type=Path, required=True, help="Output directory for .fp4, .scales & fp4_manifest.json")
    p_fp4.add_argument("--quant", choices=("fp4", "mxfp4"), default="fp4", help="FP4 quantization format (default: fp4)")
    p_fp4.add_argument("--no-validate", action="store_true", help="Skip round-trip SRAM FP8 validation during packing")
    p_fp4.add_argument("--max-tensors", type=int, default=0, help="Optional cap on number of packed 2D tensors (0=all)")
    p_fp4.add_argument("--json", action="store_true", help="Print machine-readable JSON manifest to stdout")
    b7_commands = _add_b7_subcommands(sub)
    return (parser, b7_commands)


def _cmd_inspect(args: argparse.Namespace) -> int:
    ssh_host, model_dir = parse_remote_spec(args.hf_model_dir, args.ssh)
    root_cfg = read_json_file(model_dir, "config.json", ssh_host=ssh_host)
    if root_cfg is None:
        print(f"ERROR: Could not read config.json from {args.hf_model_dir}", file=sys.stderr)
        return 2
    widx = read_json_file(model_dir, "model.safetensors.index.json", ssh_host=ssh_host)
    spec, arch_family = build_model_spec(model_dir, root_cfg, widx)
    errs = validate_spec_against_schema(spec, schema_path=args.schema)
    gap = compute_kernel_gap_diff(spec, kernels_dir=args.kernels_dir)
    fp4_plan = (
        compute_fp4_weight_plan(spec, tp=int(spec.get("sharding", {}).get("default_tp", 4)))
        if args.quant in ("fp4", "mxfp4") else None
    )
    if args.out is not None:
        _write_json_lf(args.out, forge_layouts.split_to_layouts_file(spec, args.out))
    if args.json:
        payload: Dict[str, Any] = {"spec": spec, "arch_family": arch_family, "schema_errors": errs, "kernel_gap": gap,
                                   "roofline": analyze_spec_roofline(spec)}
        if fp4_plan is not None:
            payload["fp4_weight_plan"] = fp4_plan
        print(json.dumps(payload, indent=2))
    else:
        print_inspect_report(spec, arch_family, gap, errs)
        if fp4_plan is not None:
            print(
                f"\n[FP4/MXFP4 SRAM Weight Plan] {fp4_plan['mxfp4_total_gib']:.2f} GiB total "
                f"({fp4_plan['mxfp4_per_rank_gib']:.2f} GiB/rank @ TP{fp4_plan['tp']}, "
                f"{fp4_plan['hbm_saving_vs_fp8']:.2f}x vs FP8, {fp4_plan['hbm_saving_vs_bf16']:.2f}x vs BF16, "
                f"kernel={fp4_plan['tpc_unpack_kernel_fp8_sram']})"
            )
        if args.out is not None:
            print(f"\nWrote ModelSpec JSON -> {args.out}")
    return 0 if not errs else 1


def _cmd_mme_plan(args: argparse.Namespace) -> int:
    custom_m = [int(x.strip()) for x in args.m_buckets.split(",") if x.strip()] if args.m_buckets else None
    if args.from_bnzw_manifest is not None:
        plan = build_mme_plan_from_bnzw_manifest(
            args.from_bnzw_manifest, m_buckets=custom_m, exact_18_buckets=args.exact_18_buckets, p7_buckets=args.p7,
        )
    else:
        if args.spec_json is None:
            print("ERROR: mme-plan requires <spec_json> or --from-bnzw-manifest <manifest.json>", file=sys.stderr)
            return 2
        spec = json.loads(args.spec_json.read_text(encoding="utf-8"))
        tp_list = [int(x.strip()) for x in args.tp.split(",") if x.strip()]
        plan = build_mme_plan(
            spec, tp_list, m_buckets=custom_m, exact_18_buckets=args.exact_18_buckets, p7_buckets=args.p7,
        )
    if args.out is not None:
        _write_json_lf(args.out, plan)
    print_mme_report(plan)
    if args.out is not None:
        print(f"\nWrote MME plan JSON -> {args.out}")
    return 0


def _cmd_bake_mme(args: argparse.Namespace) -> int:
    rc, payload = run_bake_mme(
        source=args.source, tp=args.tp, out_dir=args.out_dir, dump_mme_bin=args.dump_mme_bin,
        out_bzf1=args.out, dry_run=args.dry_run, schema_path=args.schema,
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    elif rc == 0:
        tag = "DRY-RUN" if payload["dry_run"] else "BAKED"
        print(f"[bake-mme {tag}] slug={payload['slug']} tp={payload['tp']} shapes={payload['unique_shape_count']}")
        _print_roofline(payload["roofline"])
        print(f"  shapes_json : {payload['shapes_json']}")
        print(f"  out_bzf1    : {payload['out_bzf1']}")
        print(f"  command     : {' '.join(payload['command'])}")
    else:
        print(f"ERROR: bake-mme failed (rc={rc}): {payload.get('error', 'unknown error')}", file=sys.stderr)
    return rc


def _write_executable_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    try:
        path.chmod(0o755)
    except OSError:
        pass


def _cmd_lever_plan(args: argparse.Namespace) -> int:
    spec = forge_layouts.load_spec(args.spec_json)
    errs = validate_spec_against_schema(spec, schema_path=args.schema)
    if errs:
        print(f"ERROR: {args.spec_json} failed schema validation ({len(errs)} error(s)):", file=sys.stderr)
        for err_msg in errs:
            print(f"  [SCHEMA ERR] {err_msg}", file=sys.stderr)
        return 1
    try:
        plan = recommend_lever_profile(spec, tp=args.tp, kernels_dir=args.kernels_dir)
        if args.launch_count is not None:
            check_launch_budget(plan["roofline"], args.launch_count)
            plan["roofline"]["measured_launch_count"] = args.launch_count
        if args.direct_defaults:
            if not args.parity_receipt:
                raise ValueError("--direct-defaults requires --parity-receipt")
            receipt = json.loads(args.parity_receipt.read_text(encoding="utf-8"))
            apply_direct_defaults(spec, plan, receipt)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.quant in ("fp4", "mxfp4"):
        plan["fp4_weight_plan"] = compute_fp4_weight_plan(
            spec, tp=args.tp if args.tp is not None else int(spec.get("sharding", {}).get("default_tp", 4))
        )
    if args.emit_wrapper is not None:
        _write_executable_lf(args.emit_wrapper, plan["deploy_wrapper_sh"])
    if args.out is not None:
        _write_json_lf(args.out, plan)
    if args.json:
        print(json.dumps(plan, indent=2))
        return 0
    print_lever_plan_report(plan)
    if args.emit_wrapper is not None:
        print(f"\nWrote deploy wrapper -> {args.emit_wrapper}")
    if args.out is not None:
        print(f"Wrote lever plan JSON -> {args.out}")
    return 0


def _cmd_turbo_plan(args: argparse.Namespace) -> int:
    spec = forge_layouts.load_spec(args.spec_json)
    tp = args.tp if args.tp is not None else int(spec.get("sharding", {}).get("default_tp", 4))
    hf_hint = args.hf_dir or spec.get("hf_reference", {}).get("checkpoint_hint")
    widx = None
    if hf_hint:
        ssh_host, model_dir = parse_remote_spec(hf_hint, args.ssh)
        widx = read_json_file(model_dir, "model.safetensors.index.json", ssh_host=ssh_host)
    plan = build_turbo_plan(spec, tp=tp, weight_index=widx)
    if args.out is not None:
        _write_json_lf(args.out, plan)
    print_turbo_report(plan)
    if args.out is not None:
        print(f"\nWrote Turbo plan JSON -> {args.out}")
    return 0


def _cmd_oracle(args: argparse.Namespace) -> int:
    rep = run_oracle(
        args.hf_model_dir.resolve(),
        sample_fp8_blocks=args.sample_fp8_blocks,
        max_norm_tensors=args.max_norm_tensors,
        norm_sample_elems=args.norm_sample_elems,
        include_vision=args.include_vision,
    )
    if args.out is not None:
        _write_json_lf(args.out, rep)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print_oracle_report(rep)
        if args.out is not None:
            print(f"\nWrote oracle JSON -> {args.out}")
    return 0


def _cmd_pack_fp4(args: argparse.Namespace) -> int:
    manifest = pack_safetensors_dir_fp4(
        args.hf_model_dir.resolve(),
        args.out_dir.resolve(),
        validate=not args.no_validate,
        max_tensors=args.max_tensors,
    )
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(
            f"[pack-fp4] quant={args.quant} packed={manifest['packed_tensor_count']} "
            f"skipped={manifest['skipped_tensor_count']} "
            f"ratio={manifest['overall_compression_ratio']}x valid={manifest['all_valid']}"
        )
        print(f"  manifest : {manifest['manifest_path']}")
    return 0 if manifest["all_valid"] else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser, b7_commands = _build_cli_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test(kernels_dir=args.kernels_dir, schema_path=args.schema)
    if args.command in b7_commands:
        return b7_commands[args.command](args, sys.modules[__name__])
    handlers: Dict[str, Any] = {
        "inspect": _cmd_inspect,
        "mme-plan": _cmd_mme_plan,
        "bake-mme": _cmd_bake_mme,
        "lever-plan": _cmd_lever_plan,
        "turbo-plan": _cmd_turbo_plan,
        "oracle": _cmd_oracle,
        "pack-fp4": _cmd_pack_fp4,
    }
    handler = handlers.get(args.command)
    if handler is not None:
        return handler(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

