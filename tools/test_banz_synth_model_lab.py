#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for Wave-11 Forge upgrades (G3/G7/G8/G9/G10) and Synthetic Model Lab."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
import uuid

import numpy as np
import pytest

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge as bf  # noqa: E402
import banz_synth_model_lab as lab  # noqa: E402

FORBIDDEN_NET_MODULES = frozenset({
    "urllib",
    "urllib3",
    "http",
    "httpx",
    "socket",
    "ssl",
    "requests",
    "aiohttp",
    "ftplib",
    "huggingface_hub",
})
WAVE11_OWNED_FILES: tuple[Path, ...] = (
    REPO_ROOT / "models" / "schema.json",
    TOOLS_DIR / "banz_forge.py",
    TOOLS_DIR / "test_banz_forge_auto_levers.py",
    TOOLS_DIR / "banz_synth_model_lab.py",
    TOOLS_DIR / "test_banz_synth_model_lab.py",
    *(TOOLS_DIR / "synth_presets" / f"{pid}.json" for pid in lab.PRESET_ORDER),
)


def _r47_case_dir(tag: str) -> Path:
    base = (
        Path("C:/AI Test/Gemini Test/Temporary/w11_lab_unit")
        if os.name == "nt"
        else Path("/mnt/data2/Deletable Test/gemini/w11_lab_unit")
    )
    return base / f"{tag}_{uuid.uuid4().hex[:8]}"


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = int(lab.main(argv))
    return rc, out_buf.getvalue(), err_buf.getvalue()


def test_g3_lightning_classification_and_kernel_map() -> None:
    assert bf.OP_TO_KERNEL["recurrent_lightning"][0] == "banz_lightning_attn_bf16.c"
    for model_type, ltypes in (
        ("minimax_m3", ["linear_attention", "full_attention"]),
        ("renamed_custom_model", ["lightning_attention", "full_attention"]),
    ):
        spec, _ = bf.build_model_spec(
            f"/synth/{model_type}",
            {
                "model_type": model_type,
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 512,
                "max_position_embeddings": 1048576,
                "layer_types": ltypes,
            },
        )
        assert spec["dimensions"]["recurrent"]["kind"] == "Lightning"
        assert "Recurrent(Lightning)" in spec["primitives"]["token_mixer"]
        assert "short_conv_kernel_size" not in spec["dimensions"]["recurrent"]
        assert "slope_rate" in spec["sharding"]["rules"]["replicated"]
        assert "recurrent_lightning" in bf.required_ops_for_spec(spec)
        assert bf.validate_spec_against_schema(spec) == []


def test_g7_asymmetric_moe_topk_and_phase_mme_buckets() -> None:
    sym_moe = {"enabled": True, "num_experts_per_tok": 8}
    assert bf.get_phase_moe_topk(sym_moe) == (8, 8)
    spec, _ = bf.build_model_spec(
        "/synth/asym-moe",
        {
            "model_type": "deepseek_v4",
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "q_lora_rank": 128,
            "kv_lora_rank": 64,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 32,
            "v_head_dim": 32,
            "vocab_size": 512,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "prefill_num_experts_per_tok": 4,
            "decode_num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
        },
    )
    assert bf.validate_spec_against_schema(spec) == []
    assert bf.get_phase_moe_topk(spec["dimensions"]["ffn"]["moe"]) == (4, 2)
    mme = bf.build_mme_plan(spec, [4], p7_buckets=True)
    phase_info = mme["moe_phase_m_buckets"]
    assert phase_info["prefill_num_experts_per_tok"] == 4
    assert phase_info["decode_num_experts_per_tok"] == 2
    assert phase_info["prefill_m_buckets"] != phase_info["decode_m_buckets"]
    roles = {r for s in mme["shapes"] for r in s["roles"]}
    for role in (
        "moe_expert_w13_gate_up_prefill",
        "moe_expert_w2_down_prefill",
        "moe_expert_w13_gate_up_decode",
        "moe_expert_w2_down_decode",
    ):
        assert role in roles


def test_g8_tp8_topology_in_spec_and_lever_plan() -> None:
    spec, _ = bf.build_model_spec(
        "/synth/tp8-model",
        {
            "model_type": "deepseek_v4",
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "q_lora_rank": 128,
            "kv_lora_rank": 64,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 32,
            "v_head_dim": 32,
            "vocab_size": 512,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
        },
        weight_index={"metadata": {"total_size": 480_000_000_000}, "weight_map": {}},
    )
    assert spec["sharding"]["default_tp"] == 8
    topo = spec["sharding"]["topology"]
    assert topo["ranks"] == 8
    assert topo["hbm_total_gib"] == 768
    assert topo["ring_order"] == [0, 1, 2, 3, 7, 6, 5, 4]
    assert set(topo["ep_a2a_groups"].keys()) == {"world", "ep2", "ep4", "ep8"}
    assert len(topo["roce_pairs"]) == 28
    assert bf.validate_spec_against_schema(spec) == []
    lp = bf.recommend_lever_profile(spec, tp=8)
    assert lp["topology"] == topo


def test_g9_bake_mme_dry_run_and_missing_binary() -> None:
    work = _r47_case_dir("bake")
    try:
        cfg_dir = work / "hf"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = cfg_dir / "config.json"
        cfg_path.write_text(
            json.dumps({
                "model_type": "gemma4_text",
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 512,
                "intermediate_size": 128,
            }),
            encoding="utf-8",
        )
        missing_bin = work / "no_such_banz_dump_mme"
        rc_dry, payload = bf.run_bake_mme(cfg_dir, 4, work / "out", missing_bin, dry_run=True)
        assert rc_dry == 0
        assert payload["dry_run"] is True
        assert payload["executed"] is False
        assert payload["bucket_profile"] == "p7"
        assert payload["mme_plan_hint_filename"] == "hf_mme_tp4_p7.bzf1"
        assert Path(payload["shapes_json"]).is_file()
        assert "--shapes-json" in payload["command"]
        assert "--tp" in payload["command"]
        rc_run, fail_payload = bf.run_bake_mme(cfg_dir, 4, work / "out", missing_bin, dry_run=False)
        assert rc_run == 2
        assert "not found" in fail_payload["error"]
    finally:
        if work.exists():
            lab.clean_lab_root(work)


def test_g10_family_detection_before_llama_fallback() -> None:
    cases = [
        ({"model_type": "ernie_5_5_moe"}, "ernie5_5_flash"),
        ({"model_type": "ling_3_2_flash"}, "ling"),
        ({"architectures": ["BailingMoeV2ForCausalLM"]}, "ling"),
        ({"model_type": "step3p5_flash"}, "step3"),
        ({"model_type": "kimi_linear"}, "kimi_linear"),
        ({"model_type": "mistral_large_4"}, "mistral_large"),
        ({"model_type": "ministral"}, "ministral"),
        ({"model_type": "llama4"}, "llama4"),
        ({"model_type": "gemma4_text"}, "gemma4"),
        ({"model_type": "gemma3_text"}, "gemma"),
        ({"model_type": "minimax_m3"}, "minimax"),
        ({"model_type": "deepseek_v4"}, "deepseek_v4"),
        ({"model_type": "deepseek_v3"}, "deepseek_v3"),
        ({"model_type": "custom_modeling"}, "llama"),
    ]
    for cfg, want in cases:
        assert bf.detect_arch_family(cfg, cfg) == want, f"cfg={cfg}"


def test_r47_root_enforcement() -> None:
    bad_win = [
        Path("C:/Windows/Temp/synth"),
        Path("C:/Gaudi/banz-f1/synth"),
        Path("C:/AI Test/Gemini Test/Temporary"),
        Path("C:/AI Test/Gemini Test/Temporary/../escape"),
        Path("C:/Users/Public/synth"),
    ]
    for p in bad_win:
        with pytest.raises(ValueError):
            lab.assert_r47_root(p, posix_override=False)
    bad_posix = [
        Path("/tmp/w11_synth_lab"),
        Path("/mnt/fastmodels/banz-f1/synth"),
        Path("/mnt/data2/Deletable Test"),
        Path("/mnt/data2/Deletable Test/gemini/../../etc"),
        Path("relative/path"),
    ]
    for p in bad_posix:
        with pytest.raises(ValueError):
            lab.assert_r47_root(p, posix_override=True)
    lab.assert_r47_root(PurePosixPath("/mnt/data2/Deletable Test/gemini/ok_case"), posix_override=True)
    if os.name == "nt":
        lab.assert_r47_root(Path("C:/AI Test/Gemini Test/Temporary/ok_case"), posix_override=False)
    rc_bad, _, err_bad = _run_cli(["run", "--families", "all", "--root", str(REPO_ROOT / "bad_out")])
    assert rc_bad == 2
    assert "R47" in err_bad or "Refusing" in err_bad
    rc_clean_bad, _, _ = _run_cli(["clean", "--root", str(REPO_ROOT)])
    assert rc_clean_bad == 2


def test_gdn_delta_recurrent_matches_chunked_fp64() -> None:
    rng = np.random.default_rng(42)
    t, h, d = 8, 2, 16
    q = rng.normal(0.0, 0.5, size=(t, h, d))
    k = rng.normal(0.0, 0.5, size=(t, h, d))
    k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = rng.normal(0.0, 0.5, size=(t, h, d))
    alpha_scalar = np.broadcast_to(0.6 + 0.3 * rng.random((t, h, 1)), (t, h, d))
    beta = 0.4 * rng.random((t, h))
    y_rec = lab._delta_recurrent(q, k, v, alpha_scalar, beta)
    y_chk = lab._delta_chunked(q, k, v, alpha_scalar, beta, chunk=4)
    assert float(np.max(np.abs(y_rec - y_chk))) < 1e-13


def test_list_run_determinism_and_clean() -> None:
    rc_list, out_list, _ = _run_cli(["list", "--json"])
    assert rc_list == 0
    catalog = json.loads(out_list)
    assert [c["preset_id"] for c in catalog] == list(lab.PRESET_ORDER)

    root_a = _r47_case_dir("run_a")
    root_b = _r47_case_dir("run_b")
    try:
        rep_a = lab.run_lab(["all"], root_a, seed=1234)
        assert rep_a["status"] == "PASS", rep_a
        assert rep_a["families_passed"] == 6
        assert rep_a["families_total"] == 6
        assert rep_a["models_passed"] == 10
        assert rep_a["models_total"] == 10
        assert rep_a["elapsed_seconds"] < 5.0
        assert (root_a / "lab_report.json").is_file()
        for fam in rep_a["families"]:
            assert fam["abi"]["schema_error_count"] == 0
            assert fam["abi"]["unknown_op_count"] == 0
            assert fam["parity"]["rec_vs_chunk_max_abs"] < 1e-10
            assert fam["parity"]["bf16_cosine"] >= 0.9999

        rep_b = lab.run_lab(["ernie_5_5_flash", "minimax_m3_1_flash", "deepseek_v4_1_flash"], root_b, seed=1234)
        assert rep_b["status"] == "PASS"
        sha_a = {f["preset_id"]: f["artifact_sha256"] for f in rep_a["families"]}
        for fam_b in rep_b["families"]:
            assert fam_b["artifact_sha256"] == sha_a[fam_b["preset_id"]], f"SHA mismatch for {fam_b['preset_id']}"

        rc_clean, _, _ = _run_cli(["clean", "--root", str(root_a)])
        assert rc_clean == 0
        assert not root_a.exists()
    finally:
        for d in (root_a, root_b):
            if d.exists():
                lab.clean_lab_root(d)


def test_zero_network_imports_and_file_hygiene() -> None:
    src = (TOOLS_DIR / "banz_synth_model_lab.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(FORBIDDEN_NET_MODULES), f"Forbidden network import: {imported & FORBIDDEN_NET_MODULES}"

    for path in WAVE11_OWNED_FILES:
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path}"
        text = raw.decode("utf-8")
        assert "\u2014" not in text and "\u2013" not in text, f"Em/en dash found in {path}"


def test_wave16_83_elf_catalog_and_all_10_preset_lever_plans() -> None:
    inv85 = bf.get_85_elf_inventory()
    assert inv85["expected_elf_total_w20"] == 98
    assert inv85["wave16_missing"] == []
    assert inv85["wave16_unaccounted"] == []
    assert inv85["wave16_mapped_on_disk_count"] == 7
    assert inv85["total_c_source_count"] >= 139
    assert inv85["catalog_85_complete"] is True
    assert inv85["catalog_83_complete"] is True

    # Verify model-agnostic Wave 16 lever-plan across all 10 synthetic frontier models (6 presets + variants)
    checked = 0
    for pid in lab.PRESET_ORDER:
        p = TOOLS_DIR / "synth_presets" / f"{pid}.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        specs = [doc]
        for v in (doc.get("variants") or []):
            merged = json.loads(json.dumps(doc))
            merged.pop("variants", None)
            merged.update(v)
            specs.append(merged)
        for sp in specs:
            tp = int((sp.get("sharding") or {}).get("default_tp") or 1)
            plan = bf.recommend_lever_profile(sp, tp=tp)
            w16 = plan["wave16_lever_plan"]
            assert w16["device_topk_sample"]["recommended"] is True
            assert w16["device_penalty_mask"]["recommended"] is True
            assert w16["device_penalty_mask"]["default"] is True
            assert w16["wave_mme_fp8_moe"]["default"] is False
            assert w16["dsa_ecb_ptr_swap"]["default"] is bool(w16["dsa_ecb_ptr_swap"]["eligible"])
            assert w16["edma_sram_prefetch"]["default"] is False
            moe_on = bool(((sp.get("dimensions") or {}).get("ffn") or {}).get("moe", {}).get("enabled", False))
            if moe_on:
                assert w16["wave_mme_fp8_moe"]["eligible"] is True
                assert w16["wave_mme_fp8_moe"]["dispatch_mode"] == "single_ccb_sched_fence"
            checked += 1
    assert checked >= 10

