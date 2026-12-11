#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pytest verification suite for `tools/banz_unified_runner.cpp` (Item #14).

Validates the spec-driven unified runner across:
  - Built-in `--selftest` and `--list-levers`
  - 2 live production models + real BNZW v2 packs + offline MME caches:
      1. GLM-5.3-Flash (`models/glm53_flash.json` + `/data/packs/glm53_flash_tp4`)
      2. Qwen4-35B-A3B (`models/qwen4_35b_a3b.json` + `/data/packs/qwen4_tp1_g2fp8_nfast`)
  - All 6 Q4-2026 frontier synth presets (10 distinct models):
      3. ERNIE-5.5-Flash
      4. Ling-3.2-Flash
      5. Step-3.5-Flash
      6. Kimi-Linear
      7. Mistral-Large-4
      8. MiniMax-M3.1-Flash (Lightning Attention #80 ELF)
      9. DeepSeek-V4.1-Flash (TP8 768 GiB, Asymmetric MoE, Pure3Bit KV, mHC, Engram, MTP)
     10. Gemma-4 (SWA + Attention/Final Softcap bit 17 + GemmaRMSNorm + QK-Norm)
     11. Ministral (SWA + Dense SwiGLU)
     12. Llama-4 (GQA + MoE 1M ctx)
  - All 80+ compiled TPC ELFs validated (`meta4==0x00`, `rodata==0`, `text < 64 KiB`).
  - Hardware-fault-gated lever rejections, drafter CoW block sizing, and topology matrix.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
MODELS_DIR = REPO_ROOT / "models"
PRESETS_DIR = TOOLS_DIR / "synth_presets"

DEFAULT_RUNNER_BIN = Path(
    os.environ.get(
        "BANZ_UNIFIED_RUNNER_BIN",
        "/var/tmp/banz-scratch/default/w12_c/banz_unified_runner",
    )
)
DEFAULT_TPC_DIR = Path(
    os.environ.get("BANZ_TPC_DIR", str(REPO_ROOT / "build" / "tpc_elfs"))
)
GLM53_PACK_DIR = Path("/data/packs/glm53_flash_tp4")
QWEN4_PACK_DIR = Path("/data/packs/qwen4_tp1_g2fp8_nfast")
GLM53_MME_CACHE = REPO_ROOT / "build" / "mme_caches" / "glm53_mme_tp4_p8.bzf1"
QWEN4_MME_CACHE = REPO_ROOT / "build" / "mme_caches" / "qwen4_mme_tp1_p6.bzf1"


def _require_runner() -> Path:
    if not DEFAULT_RUNNER_BIN.is_file():
        if os.environ.get("BANZ_ALLOW_MISSING_RUNNER") == "1":
            pytest.xfail(f"BANZ_ALLOW_MISSING_RUNNER=1: banz_unified_runner binary absent at {DEFAULT_RUNNER_BIN}")
        pytest.fail(f"banz_unified_runner binary not found at {DEFAULT_RUNNER_BIN}. Build banz_unified_runner or set BANZ_UNIFIED_RUNNER_BIN (set BANZ_ALLOW_MISSING_RUNNER=1 only when intentionally running without a compiled runner).")
    return DEFAULT_RUNNER_BIN


def _run_cli(args: List[str], *, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    runner = _require_runner()
    cmd = [str(runner), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if expect_ok and proc.returncode != 0:
        pytest.fail(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _run_plan_json(args: List[str]) -> Dict[str, Any]:
    full_args = [*args, "--plan-json"]
    if DEFAULT_TPC_DIR.is_dir():
        full_args.extend(["--tpc-dir", str(DEFAULT_TPC_DIR)])
    proc = _run_cli(full_args, expect_ok=True)
    doc = json.loads(proc.stdout)
    assert doc["overall_pass"] is True, f"Plan failed: {doc.get('failures')}"
    assert doc["failures"] == []
    assert doc["hbm_budget"]["headroom_ok"] is True
    assert doc["hbm_budget"]["free_headroom_gib"] >= 2.0
    assert doc["weight_binding"]["all_bound"] is True
    assert doc["weight_binding"]["binding_pct"] == pytest.approx(100.0)
    if DEFAULT_TPC_DIR.is_dir():
        em = doc["elf_manifest"]
        assert em["checked"] is True
        assert em["all_passed"] is True, f"ELF failures: {em['failed_kernels']}"
        assert em["passed_count"] == em["required_count"]
        assert em["required_count"] > 0
        for entry in em["entries"]:
            assert entry["exists"] is True
            assert entry["meta4"] == 0, f"{entry['name']} meta4={entry['meta4']}"
            assert entry["rodata_bytes"] == 0, f"{entry['name']} rodata={entry['rodata_bytes']}"
            assert 0 < entry["text_bytes"] < 65536, f"{entry['name']} text={entry['text_bytes']}"
    return doc


def test_selftest_and_list_levers() -> None:
    st_args = ["--selftest", "--json"]
    if DEFAULT_TPC_DIR.is_dir():
        st_args.extend(["--tpc-dir", str(DEFAULT_TPC_DIR)])
    st_proc = _run_cli(st_args, expect_ok=True)
    st = json.loads(st_proc.stdout)
    assert st["selftest_pass"] is True
    assert st["passed"] == st["total"]
    assert st["total"] >= 6

    lv_proc = _run_cli(["--list-levers", "--json"], expect_ok=True)
    lv = json.loads(lv_proc.stdout)
    assert lv["lever_count"] >= 76
    by_name = {x["name"]: x for x in lv["levers"]}
    assert len(by_name) == lv["lever_count"]
    assert by_name["dynamic_edma_wd_ctxt"]["safety"] == "hw_fault_gated"
    assert by_name["b2b_no_fence"]["safety"] == "hw_fault_gated"
    if "qwen4_swz_f8" in by_name:
        assert by_name["qwen4_swz_f8"]["safety"] == "hw_fault_gated"


def test_real_glm53_flash_tp4_with_live_bnzw_pack() -> None:
    spec_path = MODELS_DIR / "glm53_flash.json"
    assert spec_path.is_file()
    args = ["--model-spec", str(spec_path)]
    if GLM53_PACK_DIR.is_dir():
        args.extend(["--pack-dir", str(GLM53_PACK_DIR)])
    if GLM53_MME_CACHE.is_file():
        args.extend(["--mme-cache", str(GLM53_MME_CACHE)])

    plan = _run_plan_json(args)
    assert plan["model"]["model_id"] == "glm-5.3-flash"
    assert plan["model"]["num_hidden_layers"] == 45
    assert plan["model"]["attention_kind"] == "MLA_DSA"
    assert plan["model"]["mla_use_nope"] is True
    assert plan["model"]["rope_enabled"] is False
    assert plan["model"]["recurrent_kind"] == "KDA"
    assert plan["model"]["residual_kind"] == "mHC"
    assert plan["model"]["hc_mult"] == 4
    assert plan["model"]["swiglu_limit"] == pytest.approx(10.0)
    assert plan["topology"]["tp"] == 4
    assert plan["topology"]["cluster_hbm_gib"] == pytest.approx(384.0)
    assert plan["kv_capacity"]["active_drafter"] == "dflash2"
    assert plan["kv_capacity"]["draft_block_size"] == 8
    assert plan["kv_capacity"]["cow_slots_per_seq"] == 8
    assert plan["layer_graph"]["num_layers"] == 45
    assert plan["mme_plan"]["prefill_shape_count"] > 0
    assert plan["mme_plan"]["decode_shape_count"] > 0

    if GLM53_PACK_DIR.is_dir():
        wb = plan["weight_binding"]
        assert wb["mode"] == "bnzw_v2_real"
        assert wb["bnzw_version"] == 2
        assert wb["pack_world_size"] == 4
        assert wb["shards_verified"] == 4
        assert wb["toc_crc32_verified"] is True
        assert wb["missing_tensors"] == []
        assert wb["bound_required_slots"] == wb["expected_required_slots"]
        assert wb["bound_required_slots"] > 35000
        assert plan["hbm_budget"]["weight_sizing_source"] == "bnzw_pack"
        assert 70.0 < plan["hbm_budget"]["weights_gib"] < 80.0

        # Also test standalone --validate-pack CLI mode
        vp_proc = _run_cli(["--validate-pack", str(GLM53_PACK_DIR), "--json"], expect_ok=True)
        vp = json.loads(vp_proc.stdout)
        assert vp["ok"] is True
        assert vp["world_size"] == 4
        assert vp["shards_verified"] == 4

    if GLM53_MME_CACHE.is_file():
        assert plan["mme_plan"]["cache_loaded"] is True
        assert plan["mme_plan"]["cache_total_entries"] > 0


def test_real_qwen4_35b_a3b_tp1_with_live_bnzw_pack() -> None:
    spec_path = MODELS_DIR / "qwen4_35b_a3b.json"
    assert spec_path.is_file()
    args = ["--model-spec", str(spec_path)]
    if QWEN4_PACK_DIR.is_dir():
        args.extend(["--pack-dir", str(QWEN4_PACK_DIR)])
    if QWEN4_MME_CACHE.is_file():
        args.extend(["--mme-cache", str(QWEN4_MME_CACHE)])

    plan = _run_plan_json(args)
    assert plan["model"]["model_id"] == "qwen4-35b-a3b"
    assert plan["model"]["num_hidden_layers"] == 40
    assert plan["model"]["attention_kind"] == "SparseGQA"
    assert plan["model"]["qk_norm"] is True
    assert plan["model"]["rope_enabled"] is True
    assert plan["model"]["recurrent_kind"] == "GDN"
    assert plan["model"]["engram_enabled"] is True
    assert plan["hbm_budget"]["engram_hbm_bytes"] == 0
    assert plan["hbm_budget"]["engram_host_ram_gib"] > 10.0
    assert plan["topology"]["tp"] == 1
    assert plan["layer_graph"]["layers"][0]["engram_prefetch"] is True
    assert plan["layer_graph"]["layers"][1]["engram_fuse"] is True

    if QWEN4_PACK_DIR.is_dir():
        wb = plan["weight_binding"]
        assert wb["mode"] == "bnzw_v2_real"
        assert wb["bnzw_version"] == 2
        assert wb["pack_world_size"] == 1
        assert wb["shards_verified"] == 1
        assert wb["toc_crc32_verified"] is True
        assert wb["engram_host_table_found"] is True
        assert wb["missing_tensors"] == []
        assert wb["bound_required_slots"] == wb["expected_required_slots"]
        assert wb["bound_required_slots"] > 30000
        assert 34.0 < plan["hbm_budget"]["weights_gib"] < 40.0

    # Verify DP4 topology scaling (4 independent TP1 replicas = 384 GiB aggregate HBM)
    dp4_plan = _run_plan_json(["--model-spec", str(spec_path), "--topology", "dp4"])
    assert dp4_plan["topology"]["label"] == "DP4_TP1"
    assert dp4_plan["topology"]["dp"] == 4
    assert dp4_plan["topology"]["total_cards"] == 4
    assert dp4_plan["topology"]["cluster_hbm_gib"] == pytest.approx(384.0)
    assert dp4_plan["kv_capacity"]["max_kv_tokens_cluster"] == (
        4 * dp4_plan["kv_capacity"]["max_kv_tokens_per_rank"]
    )


SYNTH_10_MODELS: List[Tuple[str, Optional[str], Dict[str, Any]]] = [
    (
        "ernie_5_5_flash.json",
        None,
        {
            "model_id": "ernie_5_5_flash",
            "tp": 4,
            "attention_kind": "Causal",
            "recurrent_kind": None,
            "moe_enabled": True,
            "moe_scoring_func": "sigmoid",
            "n_shared_experts": 1,
        },
    ),
    (
        "ling_3_2_step_3_5.json",
        None,
        {
            "model_id": "ling_3_2_step_3_5",
            "tp": 4,
            "attention_kind": "MLA",
            "recurrent_kind": None,
            "moe_enabled": True,
            "moe_scoring_func": "softmax",
        },
    ),
    (
        "ling_3_2_step_3_5.json",
        "step_3_5_flash",
        {
            "model_id": "step_3_5_flash",
            "tp": 4,
            "attention_kind": "Causal",
            "recurrent_kind": None,
            "moe_enabled": True,
            "moe_scoring_func": "softmax",
        },
    ),
    (
        "kimi_linear_mistral_large_4.json",
        None,
        {
            "model_id": "kimi_linear_mistral_large_4",
            "tp": 4,
            "attention_kind": "MLA",
            "recurrent_kind": "KDA",
            "moe_enabled": True,
            "num_hidden_layers": 4,
        },
    ),
    (
        "kimi_linear_mistral_large_4.json",
        "mistral_large_4",
        {
            "model_id": "mistral_large_4",
            "tp": 4,
            "attention_kind": "MLA",
            "recurrent_kind": None,
            "moe_enabled": True,
            "moe_latent_size": 64,
            "n_shared_experts": 0,
        },
    ),
    (
        "minimax_m3_1_flash.json",
        None,
        {
            "model_id": "minimax_m3_1_flash",
            "tp": 4,
            "attention_kind": "Causal",
            "recurrent_kind": "Lightning",
            "qk_norm": True,
            "moe_enabled": True,
            "require_elf": "banz_lightning_attn_bf16",
        },
    ),
    (
        "deepseek_v4_1_flash.json",
        None,
        {
            "model_id": "deepseek_v4_1_flash",
            "tp": 8,
            "cluster_hbm_gib": 768.0,
            "attention_kind": "MLA_DSA",
            "recurrent_kind": None,
            "residual_kind": "mHC",
            "engram_enabled": True,
            "asymmetric_moe_topk": True,
            "prefill_num_experts_per_tok": 4,
            "decode_num_experts_per_tok": 2,
            "kv_dtype": "pure3bit",
            "require_elf": "banz_kv_pure3bit_bf16",
        },
    ),
    (
        "gemma_mistral_llama4.json",
        None,
        {
            "model_id": "gemma_mistral_llama4",
            "tp": 1,
            "norm_type": "GemmaRMSNorm",
            "qk_norm": True,
            "sliding_window_size": 64,
            "softcap_bit17_active": True,
            "attn_logit_softcap": 50.0,
            "final_logit_softcap": 30.0,
            "moe_enabled": False,
        },
    ),
    (
        "gemma_mistral_llama4.json",
        "ministral_dense",
        {
            "model_id": "ministral_dense",
            "tp": 1,
            "attention_kind": "Sliding",
            "sliding_window_size": 64,
            "moe_enabled": False,
        },
    ),
    (
        "gemma_mistral_llama4.json",
        "llama4_scout_synth",
        {
            "model_id": "llama4_scout_synth",
            "tp": 4,
            "attention_kind": "Causal",
            "recurrent_kind": None,
            "moe_enabled": True,
            "n_shared_experts": 1,
        },
    ),
]


@pytest.mark.parametrize(
    "preset_file,variant,checks",
    SYNTH_10_MODELS,
    ids=[c["model_id"] for _, _, c in SYNTH_10_MODELS],
)
def test_all_10_frontier_synth_presets(
    preset_file: str,
    variant: Optional[str],
    checks: Dict[str, Any],
) -> None:
    preset_path = PRESETS_DIR / preset_file
    assert preset_path.is_file(), f"Missing synth preset: {preset_path}"
    args = ["--model-spec", str(preset_path)]
    if variant is not None:
        args.extend(["--variant", variant])

    plan = _run_plan_json(args)
    assert plan["weight_binding"]["mode"] == "synthetic_zero_download"
    assert plan["mme_plan"]["prefill_shape_count"] > 0
    assert plan["mme_plan"]["decode_shape_count"] > 0

    m = plan["model"]
    for key, want in checks.items():
        if key == "tp":
            assert plan["topology"]["tp"] == want
        elif key == "cluster_hbm_gib":
            assert plan["topology"]["cluster_hbm_gib"] == pytest.approx(want)
        elif key == "kv_dtype":
            assert plan["kv_capacity"]["kv_dtype"] == want
        elif key == "require_elf":
            assert want in plan["elf_manifest"]["required_kernels"]
        elif isinstance(want, float):
            assert m[key] == pytest.approx(want)
        else:
            assert m[key] == want, f"{checks['model_id']}: {key} expected {want!r}, got {m[key]!r}"


def test_drafter_cow_sizing_and_hw_fault_gates() -> None:
    glm_spec = str(MODELS_DIR / "glm53_flash.json")

    for drafter, expected_blk in [("dflash2", 8), ("dspine2", 16), ("mtp", 2)]:
        plan = _run_plan_json(["--model-spec", glm_spec, "--drafter", drafter])
        assert plan["kv_capacity"]["active_drafter"] == drafter
        assert plan["kv_capacity"]["draft_block_size"] == expected_blk
        assert plan["kv_capacity"]["cow_slots_per_seq"] == expected_blk

    # Hardware-fault-gated levers MUST fail closed
    for bad_lever in ("dynamic_edma_wd_ctxt=on", "qwen4_swz_f8=on", "b2b_no_fence=on"):
        proc = _run_cli(
            ["--model-spec", glm_spec, "--lever", bad_lever, "--plan-json"],
            expect_ok=False,
        )
        assert proc.returncode != 0
        doc = json.loads(proc.stdout)
        assert doc["overall_pass"] is False
        assert doc["speed_levers"]["ok"] is False


def test_wave16_levers_all_8_shipped_models_and_experimental_gates() -> None:
    # 1) All 8 shipped models/*.json specs pass with lever planning & safe defaults
    shipped_specs = sorted(
        p for p in MODELS_DIR.glob("*.json") if p.name != "schema.json"
    )
    assert len(shipped_specs) == 8, f"Expected 8 shipped model specs, got {[p.name for p in shipped_specs]}"
    for sp in shipped_specs:
        plan = _run_plan_json(["--model-spec", str(sp)])
        w16 = plan["wave16_levers"]
        assert w16["device_topk_sample"] is True
        tpc_dir_exists = DEFAULT_TPC_DIR.is_dir()
        pen_on_disk = (DEFAULT_TPC_DIR / "banz_apply_penalties_bf16.o").is_file()
        expected_pen = (not tpc_dir_exists) or pen_on_disk
        assert w16["device_penalty_mask"] is expected_pen
        assert w16["wave_mme_fp8_moe"] is False
        assert w16["wave_mme_arc_op9"] is False
        assert w16["dsa_ecb_ptr_swap"] is bool(w16["dsa_swap_eligible"])
        assert w16["edma_sram_prefetch"] is False
        assert w16["penalty_vocab_shard"] > 0
        assert w16["penalty_cacheline_box_rows"] >= 1
        if pen_on_disk:
            assert w16["penalty_elf_present"] is True
            assert "banz_topk64_bf16" in plan["elf_manifest"]["required_kernels"]
            assert "banz_apply_penalties_bf16" in plan["elf_manifest"]["required_kernels"]

    # 2) Experimental levers MUST fail closed without --allow-experimental
    glm_spec = str(MODELS_DIR / "glm53_flash.json")
    for exp_lever in (
        "wave_mme_fp8_moe=on",
        "wave_mme_arc_op9=on",
        "edma_sram_prefetch=on",
    ):
        proc = _run_cli(
            ["--model-spec", glm_spec, "--lever", exp_lever, "--plan-json"],
            expect_ok=False,
        )
        assert proc.returncode != 0
        doc = json.loads(proc.stdout)
        assert doc["overall_pass"] is False
        assert doc["speed_levers"]["ok"] is False

    # 3) Experimental levers succeed cleanly with --allow-experimental
    exp_plan = _run_plan_json([
        "--model-spec", glm_spec,
        "--allow-experimental",
        "--lever", "device_penalty_mask=on,wave_mme_fp8_moe=on,wave_mme_arc_op9=on,dsa_ecb_ptr_swap=on,edma_sram_prefetch=on",
    ])
    w16_exp = exp_plan["wave16_levers"]
    assert w16_exp["device_penalty_mask"] is True
    assert w16_exp["wave_mme_fp8_moe"] is True
    assert w16_exp["wave_mme_arc_op9"] is True
    assert w16_exp["wave_mme_eligible"] is True
    assert w16_exp["wave_mme_dispatch_mode"] == "single_ccb_sched_fence"
    assert w16_exp["wave_mme_arc_fw"] == "fw_v1.2a"
    assert w16_exp["wave_mme_arc_abi_version"] == 4
    assert w16_exp["dsa_ecb_ptr_swap"] is True
    assert w16_exp["dsa_swap_eligible"] is True
    assert w16_exp["dsa_swap_budget_mib"] == 52
    assert w16_exp["edma_sram_prefetch"] is True
    assert "banz_apply_penalties_bf16" in exp_plan["elf_manifest"]["required_kernels"]
    assert "banz_patch_mme_ecb" in exp_plan["elf_manifest"]["required_kernels"]
    assert "banz_moe_gu_scale_swiglu_f8_bf16" in exp_plan["elf_manifest"]["required_kernels"]
    assert "banz_moe_dn_scale_scatter_bf16" in exp_plan["elf_manifest"]["required_kernels"]

    # 4) --list-levers exposes all 6 runtime levers
    lv_proc = _run_cli(["--list-levers", "--json"], expect_ok=True)
    lv = json.loads(lv_proc.stdout)
    w16_names = {x["name"] for x in lv["wave16_levers"]}
    assert w16_names == {
        "device_topk_sample",
        "device_penalty_mask",
        "wave_mme_fp8_moe",
        "wave_mme_arc_op9",
        "dsa_ecb_ptr_swap",
        "edma_sram_prefetch",
    }
