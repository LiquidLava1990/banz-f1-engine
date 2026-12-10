#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for Pass-6 Wave 0 anti-blind-spot gate tooling.

Run with R47 scratch basetemp, e.g.:
  pytest tools/test_p6_gates.py --basetemp="C:/banz-scratch/default/Temporary/p6_gates_test"
"""
from __future__ import annotations

import ast
import json
import struct
import sys
import zlib
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_default_profile as cdp
import check_matrix_ledger as cml
import check_model_parity as cmp_gate


def _write_bnzw_v2(path: Path, tensor_names: list[str], corrupt_crc: bool = False) -> None:
    toc_obj = {
        "tensors": [
            {"name": nm, "dtype": "BF16", "shape": [16], "offset": 0, "nbytes": 32}
            for nm in tensor_names
        ]
    }
    toc_bytes = json.dumps(toc_obj).encode("utf-8")
    crc = zlib.crc32(toc_bytes) & 0xFFFFFFFF
    if corrupt_crc:
        crc ^= 0xDEADBEEF
    toc_offset = cmp_gate.BNZW_HEADER_SIZE + cmp_gate.BNZW_V2_EXT_SIZE
    data_offset = ((toc_offset + len(toc_bytes) + 255) // 256) * 256
    hdr = struct.pack(
        cmp_gate.BNZW_HEADER_FMT,
        cmp_gate.BNZW_MAGIC,
        2,
        0,
        0,
        1,
        256,
        len(tensor_names),
        toc_offset,
        len(toc_bytes),
        data_offset,
        32,
    )
    ext = struct.pack(cmp_gate.BNZW_V2_EXT_FMT, crc, 0)
    pad = b"\x00" * (data_offset - (toc_offset + len(toc_bytes)))
    path.write_bytes(hdr + ext + toc_bytes + pad + b"\x00" * 32)


def _write_safetensors_stub(path: Path, tensor_names: list[str]) -> None:
    hdr_obj = {
        "__metadata__": {"format": "pt"},
        **{nm: {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]} for nm in tensor_names},
    }
    hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00" * 8)


def _make_clean_synthetic_repo(root: Path) -> None:
    (root / "models").mkdir(parents=True)
    (root / "tools").mkdir(parents=True)
    (root / "engine" / "src").mkdir(parents=True)

    (root / "engine" / "src" / "speed_levers.cpp").write_text(
        """
        {LeverId::Sub4WeightUnpack, "sub4_weight_unpack", "BANZ_LEVER_SUB4_WEIGHT_UNPACK",
         LeverCategory::Mme, LeverType::Enum, LeverSafety::Experimental, "off", "off,int4,mxfp4,nvfp4", "d", "g"},
        {LeverId::Fp6WeightUnpack, "fp6_weight_unpack", "BANZ_LEVER_FP6_WEIGHT_UNPACK",
         LeverCategory::Mme, LeverType::Enum, LeverSafety::Experimental, "off", "off,fp6_e3m2,int6", "d", "g"},
        {LeverId::Enforce4bitKvPolicy, "enforce_4bit_kv_policy", "BANZ_LEVER_ENFORCE_4BIT_KV_POLICY",
         LeverCategory::Kv, LeverType::Bool, LeverSafety::Safe, "true", "on,off", "d", ""},
        {LeverId::DynamicEdmaWdCtxt, "dynamic_edma_wd_ctxt", "BANZ_LEVER_DYNAMIC_EDMA_WD_CTXT",
         LeverCategory::Memory, LeverType::Bool, LeverSafety::HwFaultGated, "false", "off", "d", "g"},
        {LeverId::BatchedDsaIndexerMme, "batched_dsa_indexer_mme", "BANZ_LEVER_BATCHED_DSA_INDEXER_MME",
         LeverCategory::Mme, LeverType::Bool, LeverSafety::Safe, "true", "on,off", "d", ""},
        {LeverId::KdaPrefillCausal, "kda_prefill_causal", "BANZ_LEVER_KDA_PREFILL_CAUSAL",
         LeverCategory::Kernels, LeverType::Bool, LeverSafety::Safe, "true", "on,off", "d", ""},
        {LeverId::MmePrefillFlashAttn, "mme_prefill_flash_attn", "BANZ_LEVER_MME_PREFILL_FLASH_ATTN",
         LeverCategory::Mme, LeverType::Bool, LeverSafety::Experimental, "false", "on,off", "d", "g"},
        """,
        encoding="utf-8",
    )

    glm_levers = {k: exp for k, _rf, exp, _grp, _chk in cdp.GLM53_EXPECTED_LEVERS}
    glm_levers.update(
        {
            "sub4_weight_unpack": "off",
            "fp6_weight_unpack": "off",
            "enforce_4bit_kv_policy": True,
            "dynamic_edma_wd_ctxt": False,
            "kv_mode": "int4",
            "preserve_thinking": True,
            "reasoning_effort": "high",
            "batched_dsa_indexer_mme": True,
        }
    )
    (root / "models" / "glm53_flash.json").write_text(
        json.dumps(
            {
                "model_id": "glm-5.3-flash",
                "hf_reference": {"multimodal_vision": True},
                "architecture": {
                    "hidden_size": 4096,
                    "num_hidden_layers": 45,
                    "vocab_size": 154880,
                    "max_position_embeddings": 1048576,
                },
                "dimensions": {
                    "attention": {
                        "sparse_indexer": {
                            "enabled": True,
                            "kind": "dsa_lightning",
                            "num_heads": 32,
                            "kpool_mode": "learned_softmax",
                            "k_norm_type": "layernorm",
                            "hadamard_dim": 128,
                            "index_share_for_mtp_iteration": True,
                        }
                    }
                },
                "sharding": {
                    "supported_tp": [4, 8],
                    "rules": {"optional_text_only_excludes": ["model.visual.*"]},
                },
                "kv_cache": {"dtype": "int4_symmetric_group32", "block_tokens": 128},
                "decode_loop": {"speculation": {"native_mtp_layers": 1}},
                "levers": glm_levers,
            }
        ),
        encoding="utf-8",
    )
    def _fmt_cpp_field(rf: str, exp: object) -> str:
        if isinstance(exp, bool):
            return f"    bool {rf} = {'true' if exp else 'false'};"
        if isinstance(exp, int):
            return f"    uint32_t {rf} = {exp}u;"
        return f'    std::string {rf} = "{exp}";'

    glm_fields = "\n".join(
        _fmt_cpp_field(rf, exp)
        for _k, rf, exp, _g, _c in cdp.GLM53_EXPECTED_LEVERS
        if rf
    )
    (root / "tools" / "banz_glm53_runner.cpp").write_text(
        f"""
        constexpr uint32_t kMaxTp = 8u;
        constexpr uint32_t kMaxSkvBlks = 8192u;
        struct EngineLevers {{
        {glm_fields}
            bool clear_thinking = false;
            bool batched_dsa_indexer_mme = true;
            banz::Sub4WeightUnpack sub4_weight_unpack = banz::Sub4WeightUnpack::Off;
            banz::Fp6WeightUnpack fp6_weight_unpack = banz::Fp6WeightUnpack::Off;
        }};
        void run(const EngineLevers& l) {{
            bool c5_dsa_can = l.batched_dsa_indexer_mme && l.mme_prefill_flash_attn;
            if (c5_dsa_can) run_live_dsa_sparse_mla_layer();
            if (l.kda_prefill_causal) run_kda_wy();
            if (index_share_for_mtp_iteration) load_mtp_layer45();
            if (l.enforce_4bit_kv_policy) {{}}
            if (l.sub4_weight_unpack != banz::Sub4WeightUnpack::Off) return;
            if (l.fp6_weight_unpack != banz::Fp6WeightUnpack::Off) return;
        }}
        """,
        encoding="utf-8",
    )

    qwen_levers = {k: exp for k, _rf, exp, _grp, _chk in cdp.QWEN4_EXPECTED_LEVERS}
    qwen_levers.update(
        {
            "sub4_weight_unpack": "off",
            "fp6_weight_unpack": "off",
            "enforce_4bit_kv_policy": True,
            "dynamic_edma_wd_ctxt": False,
            "kv_mode": "fwht_int4",
            "preserve_thinking": True,
            "reasoning_effort": "high",
            "batched_dsa_indexer_mme": True,
        }
    )
    (root / "models" / "qwen4_35b_a3b.json").write_text(
        json.dumps(
            {
                "model_id": "qwen4-35b-a3b",
                "hf_reference": {"multimodal_vision": True},
                "architecture": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "vocab_size": 248320,
                    "max_position_embeddings": 1048576,
                },
                "dimensions": {
                    "attention": {
                        "sparse_indexer": {
                            "enabled": True,
                            "kind": "qsa_3tensor_qk",
                            "num_heads": 4,
                            "num_kv_heads": 1,
                        }
                    }
                },
                "sharding": {
                    "supported_tp": [1, 2, 4],
                    "rules": {"optional_text_only_excludes": ["model.visual.*"]},
                },
                "kv_cache": {"dtype": "int4_symmetric_group32", "block_tokens": 128},
                "decode_loop": {"speculation": {"native_mtp_layers": 1}},
                "levers": qwen_levers,
            }
        ),
        encoding="utf-8",
    )
    qwen_fields = "\n".join(
        _fmt_cpp_field(rf, exp)
        for _k, rf, exp, _g, _c in cdp.QWEN4_EXPECTED_LEVERS
        if rf
    )
    qwen_cpp = f"""
    constexpr uint32_t kMaxTp = 4u;
    struct EngineLevers {{
    {qwen_fields}
        bool preserve_thinking = true;
        bool batched_dsa_indexer_mme = true;
        banz::Sub4WeightUnpack sub4_weight_unpack = banz::Sub4WeightUnpack::Off;
        banz::Fp6WeightUnpack fp6_weight_unpack = banz::Fp6WeightUnpack::Off;
    }};
    void run(const EngineLevers& l) {{
        if (l.batched_dsa_indexer_mme) run_qsa_indexer();
        if (l.mme_prefill_flash_attn) run_flash();
        if (l.enforce_4bit_kv_policy) load_native_mtp();
        if (l.sub4_weight_unpack != banz::Sub4WeightUnpack::Off) return;
        if (l.fp6_weight_unpack != banz::Fp6WeightUnpack::Off) return;
    }}
    """
    (root / "tools" / "banz_qwen4_runner.cpp").write_text(qwen_cpp, encoding="utf-8")
    (root / "tools" / "banz_qwen4_tp_runner.cpp").write_text(qwen_cpp, encoding="utf-8")


# ---------------------------------------------------------------------------
# Gate E: check_model_parity.py
# ---------------------------------------------------------------------------


def test_parity_real_repo_and_synthetic_bug_detectors(tmp_path: Path):
    # 1) Real repo post-Wave-0 CONFIG + Wave-1 Q-RUN state
    report = cmp_gate.run_parity_audit(REPO_ROOT, ["glm53_flash", "qwen4_35b_a3b"])
    assert report["registry_lever_count"] == 78
    assert report["summary"]["schema_mismatches"] == 0, report["schema_mismatches"]
    assert report["summary"]["skip_markers"] == 0, report["skip_markers"]

    by_feat = {(f["model"], f["feature"]): f["status"] for f in report["features"]}
    assert by_feat[("qwen4_35b_a3b", "sparse_indexer")] == cmp_gate.STATUS_WIRED
    assert by_feat[("qwen4_35b_a3b", "mtp (mtp.layers.0)")] == cmp_gate.STATUS_WIRED
    assert by_feat[("qwen4_35b_a3b", "index_share_for_mtp_iteration")] == cmp_gate.STATUS_WIRED
    assert by_feat[("qwen4_35b_a3b", "model.visual.*")] == cmp_gate.STATUS_EXCLUDED_OPT_OUT
    assert by_feat[("glm53_flash", "model.visual.*")] == cmp_gate.STATUS_EXCLUDED_OPT_OUT

    # Verify static_qman_5edma (NO-GO -22%) is no longer DEAD_ENABLED_IN_SPEC in either model.
    dead_spec = {
        (d["model"], d["lever"])
        for d in report["dead_levers"]
        if d["classification"] == "DEAD_ENABLED_IN_SPEC"
    }
    assert ("glm53_flash", "static_qman_5edma") not in dead_spec
    assert ("qwen4_35b_a3b", "static_qman_5edma") not in dead_spec
    assert ("glm53_flash", "ple_conv_spec_rollback") not in dead_spec

    # 2) Synthetic buggy repo proves Gate E catches every regression class.
    bug = tmp_path / "buggy_repo"
    _make_clean_synthetic_repo(bug)
    qspec_p = bug / "models" / "qwen4_35b_a3b.json"
    qspec = json.loads(qspec_p.read_text(encoding="utf-8"))
    qspec["dimensions"]["attention"]["sparse_indexer"]["kind"] = "dsa_lightning"
    qspec_p.write_text(json.dumps(qspec), encoding="utf-8")
    (bug / "tools" / "banz_qwen4_runner.cpp").write_text(
        'struct EngineLevers { bool batched_dsa_indexer_mme = true; };\n'
        'void load(const std::string& e) {\n'
        '    if (e.rfind("mtp.", 0) == 0) continue;\n'
        '    // Also skip unused indexer weights for short ctx\n'
        '}\n',
        encoding="utf-8",
    )
    (bug / "tools" / "banz_qwen4_tp_runner.cpp").write_text(
        'struct EngineLevers { bool batched_dsa_indexer_mme = true; };\n'
        'void load() {}\n',
        encoding="utf-8",
    )
    (bug / "tools" / "banz_glm53_runner.cpp").write_text(
        'constexpr uint32_t kMaxTp = 4u;\n'
        'constexpr uint32_t kMaxSkvBlks = 4200u;\n'
        'struct EngineLevers { bool batched_dsa_indexer_mme = true; };\n'
        'void run_live_dsa_sparse_mla_layer() { d2h_bytes(); }\n'
        'void run() { bool c5_dsa_can = true; if (c5_dsa_can) run_live_dsa_sparse_mla_layer(); }\n',
        encoding="utf-8",
    )
    brep = cmp_gate.run_parity_audit(bug, ["glm53_flash", "qwen4_35b_a3b"])
    assert brep["summary"]["strict_pass"] is False
    bf = {(f["model"], f["feature"]): f["status"] for f in brep["features"]}
    assert bf[("qwen4_35b_a3b", "sparse_indexer")] == cmp_gate.STATUS_UNWIRED
    assert bf[("qwen4_35b_a3b", "mtp (mtp.layers.0)")] == cmp_gate.STATUS_UNWIRED
    assert bf[("glm53_flash", "sparse_indexer")] == cmp_gate.STATUS_PARTIAL
    assert bf[("glm53_flash", "index_share_for_mtp_iteration")] == cmp_gate.STATUS_UNWIRED
    assert bf[("glm53_flash", "mtp (layers.45)")] == cmp_gate.STATUS_UNWIRED
    mm_fields = {(m["model"], m["field"]) for m in brep["schema_mismatches"]}
    assert ("qwen4_35b_a3b", "dimensions.attention.sparse_indexer.kind") in mm_fields
    assert ("glm53_flash", "sharding.supported_tp") in mm_fields
    assert ("glm53_flash", "architecture.max_position_embeddings") in mm_fields
    skip_kinds = {(s["model"], s["kind"]) for s in brep["skip_markers"]}
    assert ("qwen4_35b_a3b", "unused_indexer_comment") in skip_kinds
    assert ("qwen4_35b_a3b", "skip_mtp_code") in skip_kinds
    dead_q = {
        d["lever"]
        for d in brep["dead_levers"]
        if d["model"] == "qwen4_35b_a3b" and d["classification"] == "DEAD_ENABLED_IN_SPEC"
    }
    assert "batched_dsa_indexer_mme" in dead_q


def test_parity_cli_report_only_vs_strict_on_real_repo(tmp_path: Path):
    out_j = tmp_path / "parity.json"
    out_m = tmp_path / "parity.md"
    rc_rep = cmp_gate.main(
        ["--report-only", "--format", "markdown", "--out-json", str(out_j), "--out-md", str(out_m)]
    )
    assert rc_rep == 0
    assert out_j.is_file() and out_m.is_file()
    rc_strict = cmp_gate.main(["--strict", "--format", "json"])
    assert rc_strict == 1


def test_parity_clean_synthetic_repo_passes_strict(tmp_path: Path):
    _make_clean_synthetic_repo(tmp_path)
    rc = cmp_gate.main(["--repo-root", str(tmp_path), "--strict", "--format", "json"])
    assert rc == 0
    # Requiring vision fails strict when vision tower is not wired.
    rc_vis = cmp_gate.main(
        ["--repo-root", str(tmp_path), "--strict", "--require-vision", "--format", "json"]
    )
    assert rc_vis == 1


def test_parity_bnzw_v2_and_hf_indexer_schema_detection(tmp_path: Path):
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    qwen_tensors = [
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
        "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
    ]
    _write_bnzw_v2(pack_dir / "rank0.bnzw", qwen_tensors)
    (pack_dir / "manifest.json").write_text(
        json.dumps({"excluded_tensors": 333, "exclude_patterns": ["model.visual.*"]}),
        encoding="utf-8",
    )

    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "vision_config": {"depth": 12},
                "text_config": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "vocab_size": 248320,
                    "mtp_num_hidden_layers": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors_stub(hf_dir / "model.safetensors", qwen_tensors + ["model.visual.patch.weight"])

    # Real updated qwen4_35b_a3b.json uses qsa_3tensor_index_qk_proj -> 0 schema mismatches.
    report_ok = cmp_gate.run_parity_audit(
        REPO_ROOT,
        ["qwen4_35b_a3b"],
        hf_dirs={"qwen4_35b_a3b": hf_dir},
        pack_dirs={"qwen4_35b_a3b": pack_dir},
    )
    mm_ok = [
        m
        for m in report_ok["schema_mismatches"]
        if m["field"] == "dimensions.attention.sparse_indexer.kind"
    ]
    assert mm_ok == []
    feat_idx = next(f for f in report_ok["features"] if f["feature"] == "sparse_indexer")
    assert feat_idx["hf_tensors"] == 3 and feat_idx["pack_tensors"] == 3

    # Stale dsa_lightning tag against 3-tensor .bnzw v2 pack is caught with verified_from='pack'.
    stale = tmp_path / "stale_repo"
    _make_clean_synthetic_repo(stale)
    sp = stale / "models" / "qwen4_35b_a3b.json"
    so = json.loads(sp.read_text(encoding="utf-8"))
    so["dimensions"]["attention"]["sparse_indexer"]["kind"] = "dsa_lightning"
    sp.write_text(json.dumps(so), encoding="utf-8")
    report_bad = cmp_gate.run_parity_audit(
        stale,
        ["qwen4_35b_a3b"],
        hf_dirs={"qwen4_35b_a3b": hf_dir},
        pack_dirs={"qwen4_35b_a3b": pack_dir},
    )
    mm = [
        m
        for m in report_bad["schema_mismatches"]
        if m["field"] == "dimensions.attention.sparse_indexer.kind"
    ]
    assert len(mm) == 1
    assert mm[0]["observed_value"] == "qsa_3tensor_index_qk_proj"
    assert mm[0]["verified_from"] == "pack"

    # Corrupted v2 TOC CRC32 is caught cleanly.
    bad_pack = tmp_path / "bad_pack"
    bad_pack.mkdir()
    _write_bnzw_v2(bad_pack / "rank0.bnzw", qwen_tensors, corrupt_crc=True)
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        cmp_gate.read_bnzw_toc_tensors(bad_pack / "rank0.bnzw")


# ---------------------------------------------------------------------------
# Gate A: check_default_profile.py
# ---------------------------------------------------------------------------


def test_default_profile_real_repo_locks_pass_and_spec_strict_production():
    # 1) Gate A immutable policy locks stay 25/25 PASS, Qwen4 passes --strict 13/13,
    #    and ALL 40 model-spec JSON entries match canonical expectations.
    report = cdp.run_default_profile_check(REPO_ROOT, ["glm53_flash", "qwen4_35b_a3b"])
    assert report["summary"]["policy_locks_total"] == 25
    assert report["summary"]["policy_locks_failed"] == 0, report["policy_locks"]
    assert report["summary"]["wrapper_checks_failed"] == 0, report["wrapper_checks"]
    for chk in report["profile_checks"]:
        assert type(chk["spec_value"]) is type(chk["expected"]) and chk["spec_value"] == chk["expected"], (
            f"spec mismatch for {chk['model']}.{chk['lever']}: {chk}"
        )
    assert cdp.main(["--repo-root", str(REPO_ROOT), "--model", "qwen4_35b_a3b", "--strict", "--format", "json"]) == 0

    # 2) Strict 78-lever SpeedLevers::merge_model_spec_json(..., strict_production()) contract check.
    catalog = {
        c["name"]: c
        for c in cmp_gate.parse_speed_lever_catalog(REPO_ROOT / "engine" / "src" / "speed_levers.cpp")
    }
    assert len(catalog) == 78

    def _no_dup_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in pairs:
            assert k not in out, f"duplicate JSON key {k!r}"
            out[k] = v
        return out

    for fname in ("glm53_flash.json", "qwen4_35b_a3b.json"):
        raw = (REPO_ROOT / "models" / fname).read_text(encoding="utf-8")
        doc = json.loads(raw, object_pairs_hook=_no_dup_pairs)
        assert doc["schema_version"] == 1
        levers = doc["levers"]
        rlevers = doc["runner_levers"]
        for k, v in levers.items():
            assert k in catalog, f"{fname}: unknown canonical lever {k!r}"
            meta = catalog[k]
            if meta["type"] == "bool":
                assert isinstance(v, bool), f"{fname}: {k} must be bool, got {type(v).__name__}"
                assert not (meta["safety"] == "hw_fault_gated" and v is True), f"{fname}: {k}=true"
                assert not (meta["safety"] == "experimental" and v is True), (
                    f"{fname}: experimental lever {k}=true breaks strict_production()"
                )
            else:
                assert isinstance(v, str), f"{fname}: {k} must be str, got {type(v).__name__}"
                allowed = set(meta["allowed_values"].split(","))
                assert v in allowed, f"{fname}: {k}={v!r} not in {allowed}"
                assert not (meta["safety"] == "experimental" and v != "off"), (
                    f"{fname}: experimental enum {k}={v!r} breaks strict_production()"
                )
        # Merged defaults preserve all C++/Rust unit-test invariants.
        merged = {
            name: (meta["default"] == "true" if meta["type"] == "bool" else meta["default"])
            for name, meta in catalog.items()
        }
        merged.update(levers)
        assert merged["tpc_two_boxes"] is False
        assert merged["prmoe_fp8_act"] is True
        assert merged["resident_hot_swap"] is True
        assert merged["ocp_fp8_div2"] is True
        assert merged["adaptive_curve_k"] is True
        assert merged["mme_grouped_moe_prefill"] is True
        assert merged["qo_side_fwht"] is True
        assert merged["drafter_mode"] == "dflash2"
        assert merged["kv_mode"] == "int4"
        assert merged["static_qman_5edma"] is False
        assert merged["dynamic_edma_wd_ctxt"] is False
        assert merged["sub4_weight_unpack"] == "off"
        assert merged["fp6_weight_unpack"] == "off"
        assert merged["enforce_4bit_kv_policy"] is True
        assert merged["preserve_thinking"] is True
        assert merged["reasoning_effort"] == "high"
        assert rlevers["mme_prefill_flash_attn"] is True
        assert rlevers["mme_moe_scale_mode"] == "sram_bf16"
        if fname == "glm53_flash.json":
            assert merged["splitkv_int4_inline"] is False
            assert merged["hugepages_dma"] is True
            assert merged["kda_prefill_causal"] is False
            assert merged["ple_conv_spec_rollback"] is False
            assert merged["adaptive_spec_depth"] is False
            assert rlevers["prmoe_f8mac_grp"] is False
            assert rlevers["direct_scaleup_nic"] is True
            assert rlevers["device_route_sort"] is False
            assert rlevers["wy_chunk_size"] == 16
            assert rlevers["clear_thinking"] is False
        else:
            assert merged["splitkv_int4_inline"] is True
            assert merged["cascade_prefix_attn"] is False
            assert merged["hugepages_dma"] is False
            assert rlevers["fp8_hw"] is True
            si = doc["dimensions"]["attention"]["sparse_indexer"]
            assert si["kind"] == "qsa_3tensor_index_qk_proj"
            assert "model.visual.*" in doc["sharding"]["rules"]["optional_text_only_excludes"]


def test_default_profile_clean_repo_and_poisoned_policy_locks(tmp_path: Path):
    _make_clean_synthetic_repo(tmp_path)
    assert cdp.main(["--repo-root", str(tmp_path), "--strict", "--format", "json"]) == 0

    # Poison immutable locks one by one and confirm failure.
    qwen_spec_p = tmp_path / "models" / "qwen4_35b_a3b.json"
    orig = json.loads(qwen_spec_p.read_text(encoding="utf-8"))
    for bad_key, bad_val in (
        ("sub4_weight_unpack", "int4"),
        ("fp6_weight_unpack", "fp6_e3m2"),
        ("enforce_4bit_kv_policy", False),
        ("dynamic_edma_wd_ctxt", True),
        ("preserve_thinking", False),
        ("reasoning_effort", "off"),
    ):
        mut = json.loads(json.dumps(orig))
        mut["levers"][bad_key] = bad_val
        qwen_spec_p.write_text(json.dumps(mut), encoding="utf-8")
        rep = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
        assert rep["summary"]["policy_locks_failed"] >= 1, f"{bad_key}={bad_val} must fail lock"
    qwen_spec_p.write_text(json.dumps(orig), encoding="utf-8")

    # Poison immutable locks inside runner_levers and confirm fail-closed detection.
    for bad_key, bad_val in (
        ("sub4_weight_unpack", "nvfp4"),
        ("fp6_weight_unpack", "int6"),
        ("enforce_4bit_kv_policy", False),
        ("dynamic_edma_wd_ctxt", True),
        ("preserve_thinking", False),
        ("clear_thinking", True),
    ):
        mut = json.loads(json.dumps(orig))
        mut["runner_levers"] = {bad_key: bad_val}
        qwen_spec_p.write_text(json.dumps(mut), encoding="utf-8")
        rep = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
        assert rep["summary"]["policy_locks_failed"] >= 1, f"runner_levers.{bad_key}={bad_val} must fail"
    qwen_spec_p.write_text(json.dumps(orig), encoding="utf-8")

    # Confirm missing turbo levers and wrong wy_chunk_size are caught cleanly.
    glm_spec_p = tmp_path / "models" / "glm53_flash.json"
    glm_orig = json.loads(glm_spec_p.read_text(encoding="utf-8"))
    glm_bad = json.loads(json.dumps(glm_orig))
    glm_bad["levers"].pop("prepared_chain", None)
    glm_bad["levers"]["wy_chunk_size"] = 64
    glm_spec_p.write_text(json.dumps(glm_bad), encoding="utf-8")
    rep_gb = cdp.run_default_profile_check(tmp_path, ["glm53_flash"])
    failed_keys = {c["lever"] for c in rep_gb["profile_checks"] if not c["ok"]}
    assert "prepared_chain" in failed_keys and "wy_chunk_size" in failed_keys
    glm_spec_p.write_text(json.dumps(glm_orig), encoding="utf-8")

    # Poison GLM clear_thinking=true in runner struct.
    glm_cpp = tmp_path / "tools" / "banz_glm53_runner.cpp"
    glm_cpp.write_text(
        glm_cpp.read_text(encoding="utf-8").replace("clear_thinking = false", "clear_thinking = true"),
        encoding="utf-8",
    )
    rep_g = cdp.run_default_profile_check(tmp_path, ["glm53_flash"])
    assert rep_g["summary"]["policy_locks_failed"] >= 1


def test_default_profile_abab_tolerance_and_fail_closed(tmp_path: Path):
    _make_clean_synthetic_repo(tmp_path)
    ok_abab = tmp_path / "abab_ok.json"
    ok_abab.write_text(
        json.dumps(
            {
                "results": [
                    {"label": "glm_b1", "default_runs": [49.0, 49.2, 49.1], "stacked_runs": [49.8, 49.6, 49.7]},
                    {"label": "q4_b1", "default_tok_s": 106.5, "stacked_tok_s": 107.8},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert (
        cdp.main(
            ["--repo-root", str(tmp_path), "--abab-json", str(ok_abab), "--strict", "--format", "json"]
        )
        == 0
    )

    bad_abab = tmp_path / "abab_bad.json"
    bad_abab.write_text(
        json.dumps({"label": "glm_lag", "default_tok_s": 48.0, "stacked_tok_s": 50.0}),
        encoding="utf-8",
    )
    assert (
        cdp.main(
            ["--repo-root", str(tmp_path), "--abab-json", str(bad_abab), "--strict", "--format", "json"]
        )
        == 1
    )

    zero_abab = tmp_path / "abab_zero.json"
    zero_abab.write_text(
        json.dumps({"label": "bad_zero", "default_tok_s": 0.0, "stacked_tok_s": 50.0}),
        encoding="utf-8",
    )
    checks = cdp.evaluate_abab_json(zero_abab)
    assert checks[0].ok is False and checks[0].reason == "invalid_or_missing_tok_s"


# ---------------------------------------------------------------------------
# Gates B, C, D: check_matrix_ledger.py
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, objs: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(o) for o in objs) + "\n", encoding="utf-8", newline="\n")


def test_matrix_ledger_complete_decode_grid_passes_strict(tmp_path: Path):
    rows = []
    for u in cml.DECODE_USERS:
        for ctx in cml.DECODE_CTXS:
            st = "H" if (u >= 24 and ctx in ("512K", "1M")) else "M"
            rows.append(
                {
                    "model": "qwen4-35b-a3b",
                    "topology": "TP4",
                    "cards": [4, 5, 6, 7],
                    "batch": u,
                    "context_len": 4096 if ctx == "4K" else ctx,
                    "kind": "decode",
                    "draft_mode": "dflash2" if u <= 4 else "off",
                    "k": 7 if u <= 4 else 0,
                    "tok_s_total": 100.0 * u if st == "M" else None,
                    "step_ms": 10.0,
                    "hbm_free_gib": 20.0,
                    "pct_roof": 55.0,
                    "status": st,
                    "ecc_uncorr": 0,
                    "ecc_corr": 0,
                    "levers": {"prepared_chain": True, "kv_mode": "fwht_int4"},
                }
            )
    ledger = tmp_path / "pass6_matrix_ledger.jsonl"
    _write_jsonl(ledger, rows)
    lookup_p = tmp_path / "auto_profile_lookup.json"

    rc = cml.main(
        [
            str(ledger),
            "--check-grid",
            "decode",
            "--emit-lookup",
            str(lookup_p),
            "--strict",
        ]
    )
    assert rc == 0
    lk = json.loads(lookup_p.read_text(encoding="utf-8"))
    assert lk["decode_count"] == 90 - 4  # 4 HBM-OOM cells excluded from winners
    assert lk["levers"]["enforce_4bit_kv_policy"] is True
    assert lk["decode"]["qwen4_35b_a3b|TP4|4|C=1|4K"]["draft_mode"] == "dflash2"

    # Full grid ('all') fails strict because prefill cells are still U.
    assert cml.main([str(ledger), "--check-grid", "all", "--strict"]) == 1


def test_matrix_ledger_diff_regression_ecc_lookup_and_sub_ops(tmp_path: Path):
    prev = tmp_path / "prev.jsonl"
    cur = tmp_path / "cur.jsonl"
    diff_out = tmp_path / "diff.json"
    lookup_out = tmp_path / "lookup.json"

    _write_jsonl(
        prev,
        [
            {
                "model": "glm-5.3-flash",
                "topology": "TP4",
                "c": 1,
                "ctx": "short",
                "kind": "decode",
                "draft_mode": "off",
                "k": 0,
                "tok_s_total": 50.0,
                "step_ms": 20.0,
                "status": "M",
            },
            {
                "model": "glm-5.3-flash",
                "topology": "TP4",
                "c": 8,
                "ctx": 262144,
                "kind": "decode",
                "draft_mode": "off",
                "k": 0,
                "tok_s_total": 120.0,
                "step_ms": 66.6,
                "status": "M",
            },
        ],
    )
    _write_jsonl(
        cur,
        [
            # Small -1.2% dip (within 1.5% threshold -> OK)
            {
                "model": "glm53_flash",
                "topology": "TP4",
                "users": 1,
                "ctx": "short",
                "kind": "decode",
                "draft_mode": "off",
                "k": 0,
                "tok_s_total": 49.4,
                "step_ms": 20.24,
                "status": "M",
                "levers": {"prepared_chain": True, "dynamic_edma_wd_ctxt": True},
                "sub_ops": [
                    {"name": "fast_op", "measured_ms": 5.0, "pct_roof": 82.0},
                    {"name": "slow_attn", "measured_ms": 27.28, "floor_ms": 2.42, "pct_roof": 8.9},
                    {"name": "slow_ar", "measured_ms": 5.69, "pct_roof": 5.4},
                ],
            },
            # Higher-speed DFlash2 winner for C=1 short (must win lookup!)
            {
                "model": "glm53_flash",
                "topology": "TP4",
                "users": 1,
                "ctx": "short",
                "kind": "decode",
                "draft_mode": "dflash2",
                "k": 7,
                "tok_s_total": 117.4,
                "step_ms": 24.0,
                "status": "M",
                "levers": {"drafter_mode": "dflash2"},
            },
            # -2.5% regression at C=8 256K (> 1.5% -> FAIL strict!)
            {
                "model": "glm53_flash",
                "topology": "TP4",
                "users": 8,
                "ctx": "256K",
                "kind": "decode",
                "draft_mode": "off",
                "k": 0,
                "tok_s_total": 117.0,
                "step_ms": 68.3,
                "status": "M",
            },
            # Odd prefill row auto-detected
            {
                "model": "glm53_flash",
                "topology": "TP4",
                "users": 1,
                "kind": "prefill",
                "prefill_len": 517,
                "chunk": 1024,
                "warm": True,
                "tok_s_total": 1100.0,
                "ttft_ms": 470.0,
                "status": "M",
                "levers": {"mme_prefill_flash_attn": True},
            },
        ],
    )

    rc_strict = cml.main(
        [
            str(cur),
            "--check-grid",
            "recorded",
            "--diff",
            str(prev),
            "--out-diff",
            str(diff_out),
            "--emit-lookup",
            str(lookup_out),
            "--strict",
        ]
    )
    assert rc_strict == 1

    diff_data = json.loads(diff_out.read_text(encoding="utf-8"))
    assert diff_data["shared_cells"] == 2
    assert diff_data["regression_count"] == 1
    assert diff_data["regressions"][0]["users"] == 8
    assert diff_data["regressions"][0]["tok_s_delta_pct"] == pytest.approx(-2.5, abs=1e-4)

    lk = json.loads(lookup_out.read_text(encoding="utf-8"))
    assert lk["decode"]["glm53_flash|TP4|4|C=1|short"]["draft_mode"] == "dflash2"
    assert lk["decode"]["glm53_flash|TP4|4|C=1|short"]["tok_s_total"] == 117.4
    assert "glm53_flash|TP4|4|C=1|T=517|warm" in lk["prefill"]
    # dynamic_edma_wd_ctxt stripped even when present in source row
    assert "dynamic_edma_wd_ctxt" not in lk["decode"]["glm53_flash|TP4|4|C=1|short"]["levers"]

    rep = cml.analyze_ledgers([cur], check_grid="recorded")
    ops = rep["low_roof_sub_ops"]
    assert [o["name"] for o in ops] == ["slow_attn", "slow_ar"]
    assert ops[0]["ms_wasted"] > ops[1]["ms_wasted"]

    # ECC > 0 fails strict and excludes row from lookup winners.
    ecc_file = tmp_path / "ecc.jsonl"
    _write_jsonl(
        ecc_file,
        [
            {
                "model": "qwen4_35b_a3b",
                "topology": "TP1",
                "users": 1,
                "ctx": "short",
                "kind": "decode",
                "tok_s_total": 999.0,
                "status": "M",
                "ecc_uncorr": 0,
                "ecc_corr": 1,
            }
        ],
    )
    assert cml.main([str(ecc_file), "--check-grid", "recorded", "--strict"]) == 1
    rep_ecc = cml.analyze_ledgers([ecc_file], check_grid="recorded")
    assert rep_ecc["summary"]["lookup_decode_winners"] == 0

    # Blocked cell (B) fails strict under recorded scope.
    blk_file = tmp_path / "blk.jsonl"
    _write_jsonl(
        blk_file,
        [{"model": "glm53_flash", "topology": "TP4", "users": 24, "ctx": "short", "status": "B"}],
    )
    assert cml.main([str(blk_file), "--check-grid", "recorded", "--strict"]) == 1

    # Malformed JSONL fails strict cleanly.
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("{not valid json\n", encoding="utf-8")
    assert cml.main([str(bad_jsonl), "--check-grid", "recorded", "--strict"]) == 1


def test_matrix_ledger_pass5_aliases_aux_kinds_and_real_lookup(tmp_path: Path):
    # 1) Synthetic alias & auxiliary row check (no status -> M when tok_s_total > 0, U otherwise).
    syn = tmp_path / "pass5_syn.jsonl"
    _write_jsonl(
        syn,
        [
            {
                "model": "qwen4-35b-a3b",
                "topology": "tp1",
                "cards": 1,
                "kind": "long_ctx",
                "batch": 1,
                "ctx_len": 32832,
                "chunk": 0,
                "warm": True,
                "draft_mode": "dflash2",
                "draft_b": 8,
                "tok_s_total": 42.5,
                "accept_len": 5.2,
                "pct_hbm_roof": 18.4,
                "pct_mme_roof": 0.2,
                "free_hbm_gib": 51.0,
                "exact": True,
            },
            {
                "model": "qwen4-35b-a3b",
                "topology": "tp1",
                "cards": 1,
                "kind": "long_ctx",
                "batch": 1,
                "ctx_len": 32768,
                "chunk": 0,
                "warm": True,
                "draft_mode": "dflash2",
                "draft_b": 8,
                "tok_s_total": 99.9,
                "exact": False,
            },
            {
                "model": "glm-5.3-flash",
                "topology": "tp4",
                "cards": 4,
                "kind": "prefill",
                "batch": 1,
                "prompt_len": 77,
                "ctx_len": 77,
                "chunk": 4096,
                "warm": False,
                "draft_mode": "k0",
                "draft_b": 0,
                "wall_ms": 310.4,
                "tok_s_total": 248.1,
                "pct_hbm_roof": 8.0,
                "pct_mme_roof": 14.5,
            },
            {"model": "glm-5.3-flash", "topology": "tp4", "cards": 4, "kind": "http_sse", "tok_s_total": 0.0},
            {"model": "glm-5.3-flash", "topology": "tp4", "cards": 4, "kind": "needle", "tok_s_total": 13.4},
            {"model": "glm-5.3-flash", "topology": "tp4", "cards": 4, "kind": "prefix_cache", "tok_s_total": 1200.0},
            {"model": "glm-5.3-flash", "topology": "tp4", "cards": 4, "kind": "quality", "tok_s_total": 0.0},
        ],
    )
    rep = cml.analyze_ledgers([syn], check_grid="recorded")
    assert rep["summary"]["parse_errors"] == 0, rep["errors"]
    assert rep["summary"]["rows_loaded"] == 4
    assert rep["summary"]["auxiliary_rows_skipped"] == 3
    assert rep["summary"]["auxiliary_kind_counts"] == {"needle": 1, "prefix_cache": 1, "quality": 1}

    lk = rep["_lookup"]
    assert lk["schema_version"] == 1
    assert lk["format"] == "banz_auto_profile_lookup"
    # Exact row (42.5) beats non-exact row (99.9) for the same 32K cell; chunk=0 clamped to default 2048.
    dw = lk["decode"]["qwen4_35b_a3b|tp1|1|C=1|32K"]
    assert dw["draft_mode"] == "dflash2" and dw["k"] == 7 and dw["chunk"] == 2048
    assert dw["tok_s_total"] == 42.5 and dw["hbm_free_gib"] == 51.0 and dw["pct_roof"] == 18.4
    pw = lk["prefill"]["glm53_flash|tp4|4|C=1|T=77|cold"]
    assert pw["draft_mode"] == "off" and pw["k"] == 0 and pw["chunk"] == 4096
    assert pw["ttft_ms"] == 310.4 and pw["pct_roof"] == 14.5

    # 2) Real merged Pass-5 matrix ledger (920 rows) parses with 0 errors and emits valid Rust lookup.
    real_ledger = REPO_ROOT / "bench_results" / "pass5_matrix_ledger.jsonl"
    if real_ledger.is_file():
        out_lk = tmp_path / "real_auto_profile_lookup.json"
        rc = cml.main([str(real_ledger), "--report-only", "--emit-lookup", str(out_lk), "--format", "json"])
        assert rc == 0
        rlk = json.loads(out_lk.read_text(encoding="utf-8"))
        assert rlk["schema_version"] == 1
        assert rlk["format"] == "banz_auto_profile_lookup"
        assert rlk["decode_count"] > 0 and rlk["prefill_count"] > 0
        valid_buckets = set(cml.DECODE_CTXS)
        for section in ("decode", "prefill"):
            for entry in rlk[section].values():
                assert entry["cards"] > 0 and entry["users"] > 0
                assert entry["ctx"] in valid_buckets
                assert 0 <= entry["k"] <= 16
                assert 256 <= entry["chunk"] <= 8192
                assert entry["tok_s_total"] > 0.0
                if section == "prefill":
                    assert entry["prefill_len"] > 0
                assert "dynamic_edma_wd_ctxt" not in entry["levers"]


def test_matrix_ledger_waived_regression_passes_strict(tmp_path: Path):
    prev = tmp_path / "prev.jsonl"
    cur = tmp_path / "cur.jsonl"
    _write_jsonl(
        prev,
        [{"model": "qwen4", "topology": "TP4", "users": 1, "ctx": "short", "tok_s_total": 100.0, "status": "M"}],
    )
    _write_jsonl(
        cur,
        [
            {
                "model": "qwen4",
                "topology": "TP4",
                "users": 1,
                "ctx": "short",
                "tok_s_total": 95.0,
                "status": "M",
                "regression_gated": True,
            }
        ],
    )
    assert cml.main([str(cur), "--check-grid", "recorded", "--diff", str(prev), "--strict"]) == 0


def test_hygiene_spdx_lf_no_em_en_dash_and_stdlib_only():
    gate_files = (
        TOOLS_DIR / "check_model_parity.py",
        TOOLS_DIR / "check_default_profile.py",
        TOOLS_DIR / "check_matrix_ledger.py",
        TOOLS_DIR / "test_p6_gates.py",
    )
    stdlib = sys.stdlib_module_names
    local_mods = {"check_model_parity", "check_default_profile", "check_matrix_ledger"}
    for path in gate_files:
        raw = path.read_bytes()
        assert b"\r" not in raw, f"{path.name}: contains CR bytes (must be pure LF)"
        text = raw.decode("utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in text
        assert "\u2014" not in text, f"{path.name}: contains Unicode em dash"
        assert "\u2013" not in text, f"{path.name}: contains Unicode en dash"
        tree = ast.parse(text, filename=str(path))
        allowed = stdlib | local_mods | ({"pytest"} if path.name.startswith("test_") else set())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in allowed, f"{path.name}: non-stdlib {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] in allowed, f"{path.name}: non-stdlib {node.module}"
